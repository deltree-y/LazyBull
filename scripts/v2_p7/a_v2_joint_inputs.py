"""组合筛选的独立列清册、共用公告源和实际矩阵核验。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from loguru import logger
from pyarrow.parquet import read_schema

from scripts.v2_p7.a_v2_baseline_fit import PARENT, SEEDS, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import open_days, trade_calendar
from scripts.v2_p7.a_v2_baseline_scores import score_days_for_fold
from scripts.v2_p7.a_v2_joint_disclosure import FUND, HOLDER, DisclosureInputs, assert_available
from scripts.v2_p7.a_v2_joint_financial import CASH_SUPPORT, PROFIT_AGE, FinancialInputs
from scripts.v2_p7.a_v2_step0_r3_events import Events, timestamp_index
from scripts.v2_p7.a_v2_step0_r3_finance import (
    CASHFLOW,
    FUNDAMENTAL,
    FinancialSources,
    mother_inputs,
)
from scripts.v2_p7.a_v2_step0_r3_fit import GROUPS, MODEL_PATH
from scripts.v2_p7.a_v2_step0_r3_inputs import RUN as R3
from scripts.v2_p7.a_v2_step0_r3_inputs import frame_path, parquet_atomic
from src.lazybull.factors.hierarchical_industry_neutralization import hierarchical_zscore
from src.lazybull.features.neutralization import apply_size_neutralization

RUN = PARENT / "p7_a_v2_joint_screen_20261207_r1"
FIRST_GROUPS = ("split09", "split10", "split11")
EXT_GROUPS = ("split12", "split13", "tail")
DEDT = "zscore_profit_dedt_sz"
NEW = [CASH_SUPPORT, PROFIT_AGE]
KEYS = ["trade_date", "ts_code"]
AGES = ["fundamental_freshness_days", "cashflow_freshness_days"]
EVENT_AGES = ["forecast_freshness_days", "express_freshness_days", "consensus_freshness_days"]


def inventory() -> tuple[dict, list[str]]:
    """注册模型列是验收出发点，派发器不参与预期列枚举。"""
    registry = {}
    for group in GROUPS:
        parent = R3 / "groups" / group
        complete = read_json(parent / "completed.json")
        feature_file = R3 / MODEL_PATH / f"v{complete['model_version']}_features.json"
        if file_sha(feature_file) != complete["files"][feature_file.relative_to(R3).as_posix()]:
            raise ValueError(f"{group} 注册模型列证据漂移")
        columns = read_json(feature_file)
        for seed in SEEDS:
            if columns != read_json(parent / f"seed{seed}.json")["input"]["columns"]:
                raise ValueError(f"{group} {seed} 注册列与实际使用的列不一致")
        registry[group] = columns
    finance = [
        f"zscore_{field}{suffix}" for field in FUNDAMENTAL + CASHFLOW for suffix in ("", "_sz")
    ]
    used = set().union(*map(set, registry.values()))
    wanted = sorted(
        used.intersection(finance + AGES + HOLDER + FUND)
        | set(EVENT_AGES)
        | {c for c in used if c.startswith(("forecast_", "express_", "cons_"))}
    )
    if DEDT not in wanted:
        raise ValueError("15 组注册列未核到实际消费的扣非市值分组列")
    return registry, wanted


def compare_columns(actual: pd.DataFrame, expected: pd.DataFrame, columns: list[str]) -> dict:
    """给出缺列和首个真实差异，缺失原件单独计数。"""
    for name in columns:
        if name not in actual:
            raise ValueError(f"{name} 实收矩阵漏列，首键 {expected.index[0]}")
        if name not in expected:
            raise ValueError(f"{name} 预期原件未接入，首键 {actual.index[0]}")
    x, y = actual[columns].to_numpy(dtype=float), expected[columns].to_numpy(dtype=float)
    bad = ~np.isclose(x, y, rtol=2e-7, atol=1e-10, equal_nan=True)
    if bad.any():
        i, j = np.argwhere(bad)[0]
        raise ValueError(f"{actual.index[i]} {columns[j]} 实收 {x[i, j]} 与原件预期 {y[i, j]} 不符")
    return {
        "rows": len(actual),
        "cells": int(x.size),
        "missing_by_column": dict(zip(columns, np.isnan(y).sum(axis=0).tolist())),
    }


def verify_profit(
    day: str, parent: pd.DataFrame, finance: FinancialSources, quote: pd.DataFrame, size: pd.Series
) -> None:
    """从原始扣非和完整当日母表重新计算两道标准化。"""
    raw = finance.fundamental.at(pd.Timestamp(day), quote.index)
    section = finance._mother(day, quote, size)
    section["profit_dedt"] = raw["profit_dedt"]
    derived = hierarchical_zscore(
        section, ["profit_dedt"], "sw_industry_code", "sw_l1_code", "__missing_l1__"
    )
    derived = apply_size_neutralization(derived)
    compare_columns(parent.reindex(quote.index), derived, ["zscore_profit_dedt", DEDT])


def read_source(run: Path, day: str) -> pd.DataFrame:
    path = frame_path(run, day)
    if file_sha(path) != read_json(path.with_suffix(".json"))["file_sha256"]:
        raise ValueError(f"{day} 组合公告源身份漂移")
    frame = pd.read_parquet(path).set_index("ts_code", verify_integrity=True)
    missing = [column for column in EVENT_AGES if column not in frame]
    if missing:
        parent = frame_path(R3, day)
        if file_sha(parent) != read_json(path.with_suffix(".json"))["r3_sha256"]:
            raise ValueError(f"{day} R3 事件时钟散列变化")
        ages = pd.read_parquet(parent, columns=["ts_code", *missing]).set_index("ts_code")
        pd.testing.assert_index_equal(frame.index, ages.index)
        frame[missing] = ages
    return frame


def build_sources(run: Path, groups: tuple[str, ...]) -> None:
    started = perf_counter()
    cal = open_days(trade_calendar())
    clock = timestamp_index(cal)
    limits = [read_json(R3 / "groups" / group / "completed.json")["boundary"] for group in groups]
    start = min(row["dates"][0] for row in limits)
    stop = max(score_days_for_fold(group)[-1] for group in groups)
    dates = sorted(
        set(day for day in cal if start <= day <= stop)
        | {"20190401", "20190430", "20190506", "20210421", "20210422"}
    )
    registry, columns = inventory()
    root = run / "inputs"
    root.mkdir(parents=True, exist_ok=True)
    write_json(
        root / "registered_columns.json", {"groups": registry, "disclosure_columns": columns}
    )
    sibling = [c for c in columns if c not in HOLDER + FUND]
    finance = FinancialSources(clock)
    events = Events(clock)
    event_fields = {
        age: [c for c in sibling if c.startswith(prefix) and c != age]
        for age, prefix in zip(EVENT_AGES, ("forecast_", "express_", "cons_"), strict=True)
    }
    disclosure = DisclosureInputs(clock, stop)
    new = FinancialInputs(clock, finance)
    identity = {**finance.hashes, **events.hashes, **disclosure.hashes, **new.hashes}
    write_json(root / f"raw_{stop}.json", identity)
    counts = {}
    for day in dates:
        path = frame_path(run, day)
        receipt = path.with_suffix(".json")
        old = frame_path(R3, day)
        parent_proof = read_json(old.with_suffix(".json"))
        if receipt.is_file():
            record = read_json(receipt)
            if (
                file_sha(path) != record["file_sha256"]
                or record["r3_sha256"] != parent_proof["file_sha256"]
            ):
                raise ValueError(f"{day} 已重建源与父收据的身份变化")
            counts[day] = record["rows"]
            continue
        if file_sha(old) != parent_proof["file_sha256"]:
            raise ValueError(f"{day} 父公告源摘要变化")
        first = [c for c in read_schema(old).names if c.endswith(("_first", "_available"))]
        parent = pd.read_parquet(old, columns=["ts_code", *sibling, *first]).set_index(
            "ts_code", verify_integrity=True
        )
        quote, size, market = mother_inputs(day)
        if market != parent_proof["sources"] or not quote.index.equals(parent.index):
            raise ValueError(f"{day} 完整母截面或行情已变化")
        verify_profit(day, parent, finance, quote, size)
        date = pd.Timestamp(day)
        raw = pd.concat(
            [finance.at(day, quote, size), events.at(day, quote["close"], event_fields)], axis=1
        )
        compare_columns(parent, raw, sibling)
        if any(
            pd.api.types.is_datetime64_any_dtype(parent[c]) and parent[c].gt(date).any()
            for c in first
        ):
            raise ValueError(f"{day} R3 公告证据出现未来日期")
        additions = disclosure.at(date, parent.index)
        assert_available(additions, date, clock)
        derived = new.at(date, parent.index, size)
        result = (
            pd.concat([parent, additions, derived], axis=1).reset_index().assign(trade_date=day)
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        parquet_atomic(result, path)
        counts[day] = len(result)
        write_json(
            receipt,
            {
                "file_sha256": file_sha(path),
                "r3_sha256": parent_proof["file_sha256"],
                "rows": len(result),
                "market": market,
            },
        )
        if len(counts) % 50 == 0 or len(counts) == len(dates):
            logger.info(
                "组合公告源 {}/{} 末日 {}，累计 {:.1f} 分钟",
                len(counts),
                len(dates),
                day,
                (perf_counter() - started) / 60,
            )
    write_json(
        root / f"complete_{stop}.json", {"rows_by_day": counts, "seconds": perf_counter() - started}
    )
