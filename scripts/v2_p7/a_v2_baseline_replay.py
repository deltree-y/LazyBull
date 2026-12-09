"""A 袖第 0 步账户回放，复用原 v2 撮合和现有独立现金账。"""

from __future__ import annotations

from copy import copy
from functools import lru_cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
from loguru import logger

from scripts.v2_p3 import t5_arm_assembly
from scripts.v2_p3.t5_arm_executors import ArmRunContext, _real_v2_replay
from scripts.v2_p7.a_v2_baseline_fit import (
    DATA,
    FINAL,
    MONTHS,
    N_FOLDS,
    ROOT,
    SOURCE,
    file_sha,
    read_json,
    write_json,
)
from scripts.v2_p7.a_v2_baseline_inputs import (
    ANCHOR,
    END,
    START,
    dated_warning,
    open_days,
    trade_calendar,
)
from scripts.v2_p7.a_v2_baseline_scores import load_rankings
from scripts.v2_p7.buffer_native_replay import FrozenRankSignal
from scripts.v2_p7.cashflow_sleeve_split.accounts import (
    build_baseline_inputs,
    build_corporate_book,
    verify_corporate_input,
)
from scripts.v2_p7.operating_monthly_baseline import (
    load_baseline_prices,
    run_baseline_account,
)
from src.lazybull.common.config import get_logs_dir
from src.lazybull.universe import BasicUniverse
from src.lazybull.v2.core.execution.price_index import prepare_price_index

HISTORICAL_FOLDS = tuple(f"split{i:02d}" for i in range(N_FOLDS))
ALL_SEGMENTS = (*HISTORICAL_FOLDS, "seam", "tail")


class DatedST:
    """保留归档实验的其他股票池行为，仅替换时点 ST，用于逐条归因。"""

    def __init__(self) -> None:
        self.native = BasicUniverse.get_stocks
        self.calls: dict[str, int] = {}

    @lru_cache(maxsize=512)
    def members(self, day: str) -> frozenset[str]:
        frame, _ = dated_warning(day)
        return frozenset(frame.loc[frame["type"].eq("ST"), "ts_code"])

    def get_stocks(
        self, universe: BasicUniverse, date: pd.Timestamp, quote_data: pd.DataFrame | None
    ) -> list[str]:
        day = date.strftime("%Y%m%d")
        self.calls[day] = self.calls.get(day, 0) + 1
        current = copy(universe)

        def filter_st(frame: pd.DataFrame) -> pd.DataFrame:
            return frame.loc[
                ~frame["ts_code"].isin(self.members(day))
                & ~frame["name"].str.contains("退", na=False)
            ]

        current.filter_st = filter_st
        return self.native(current, date, quote_data)


def ranked_factory(ranked: dict[str, list[tuple[str, float]]]) -> Any:
    native = t5_arm_assembly.build_signal_factory
    cache = FrozenRankSignal(ranked)

    def build(spec: Any, models_dir: Path) -> Any:
        factory = native(spec, models_dir)

        def create(top_n: int) -> Any:
            signal = factory(top_n)
            signal.generate_ranked = cache.generate_ranked
            return signal

        return create

    return build


def replay_folds(run: Path, mode: str, selected: tuple[int, ...]) -> None:
    group = "replays" if selected == tuple(range(N_FOLDS)) else "pilot_replays"
    stage = run / group / mode
    stage.mkdir(parents=True, exist_ok=True)
    manifest = stage / "receipt.json"
    if manifest.exists():
        old = read_json(manifest)
        if old["selected"] != list(selected):
            raise ValueError("历史回放折集合变化")
        return
    logs = Path(get_logs_dir())
    ctx = ArmRunContext(
        arm=SOURCE,
        run_name=f"{run.name}_{mode}",
        arm_dir=stage,
        root=run / "root",
        production_data_root=DATA,
        split_count=N_FOLDS,
        final_date=FINAL,
        test_window_months=MONTHS,
        selected_split_indices=selected,
        log_path=logs / f"{run.name}_{mode}_train.log",
        replay_log_path=logs / f"{run.name}_{mode}.log",
    )
    if mode == "dated_st":
        st = DatedST()

        def get_stocks(
            universe: BasicUniverse,
            date: pd.Timestamp,
            quote_data: pd.DataFrame | None = None,
        ) -> list[str]:
            return st.get_stocks(universe, date, quote_data)

        with patch.object(BasicUniverse, "get_stocks", get_stocks):
            result = _real_v2_replay(ctx)
        result["universe_calls"] = st.calls
    else:
        ranked = load_rankings(run, [HISTORICAL_FOLDS[i] for i in selected])
        with patch.object(t5_arm_assembly, "build_signal_factory", ranked_factory(ranked)):
            result = _real_v2_replay(ctx)
    batch = stage / "runs" / result["wf_run_id"]
    actual = pd.read_parquet(batch / "summary.parquet")["split_index"].astype(int).tolist()
    if actual != list(selected):
        raise RuntimeError(f"历史资格账本折集合不全：{mode}，实际 {actual}，期望 {selected}")
    write_json(manifest, {**result, "selected": list(selected)})


def continuous_inputs(run: Path) -> Any:
    ranked = load_rankings(run, ALL_SEGMENTS)
    for name in ALL_SEGMENTS:
        days = read_json(run / "folds" / name / "scores.json")["identity"]["days"]
        if not any(ranked[day] for day in days):
            raise ValueError(f"连续账户整个 {name} 区段缺有效评分")
    full = open_days(trade_calendar())
    calendar = [day for day in full if START <= day <= END]
    if len(calendar) != 1838 or full[full.index(START) - 1] != ANCHOR:
        raise ValueError("连续账户的 1,838 个收益区间或现金锚不符")
    if set(calendar) - set(ranked):
        raise ValueError("连续账户存在无模型排名的交易日")
    valid = {day: ranked[day] for day in calendar if ranked[day]}
    empty = [day for day in calendar if not ranked[day]]
    identity = {
        "anchor": ANCHOR,
        "first_session": START,
        "last_session": END,
        "score_sources": {
            name: file_sha(run / "folds" / name / "scores.json") for name in ALL_SEGMENTS
        },
        "empty_ranking_days": empty,
        "historical_evidence_grade": "H",
    }
    return build_baseline_inputs(
        valid, calendar, ANCHOR, identity, allowed_empty=empty, full_calendar=full
    )


def account_output(base: Path, capital: int) -> Path:
    """失败的原始账户证据留存，恢复批从相同现金锚重放。"""
    out = base / f"cash_{capital}"
    if out.exists():
        suffix = 1
        while out.with_name(f"{out.name}_attempt{suffix}").exists():
            suffix += 1
        out = out.with_name(f"{out.name}_attempt{suffix}")
    return out


def continuous_replay(run: Path) -> None:
    base = run / "accounts"
    base.mkdir(parents=True, exist_ok=True)
    inputs = continuous_inputs(run)
    corp = verify_corporate_input(ROOT)
    prices, price_identity = load_baseline_prices(ROOT, inputs)
    binding = {"ranking": inputs.identity, "corporate": corp, "prices": price_identity}
    pin = base / "inputs.json"
    if pin.exists() and read_json(pin) != binding:
        raise ValueError("连续账户恢复的行情、公司行为或排名指纹变化")
    write_json(pin, binding)
    indexes = prepare_price_index(prices)
    book = None
    for capital in (1000000, 2000000):
        receipt = base / f"cash_{capital}.json"
        if receipt.exists():
            saved = read_json(receipt)
            for name, sha in saved["files"].items():
                if file_sha(base / saved["directory"] / name) != sha:
                    raise ValueError(f"连续账户 {capital} 的 {name} 摘要变化")
            continue
        output = account_output(base, capital)
        if book is None:
            work = output.with_name(f"corporate_{output.name}")
            book = build_corporate_book(ROOT, [ANCHOR, *inputs.calendar], work=work)
        result = run_baseline_account(
            ROOT,
            inputs=inputs,
            prices=prices,
            indexes=indexes,
            capital=capital,
            corporate_book=book,
            output=output,
            progress=lambda n, total: logger.info("连续账户 {} 元 {}/{}", capital, n, total),
        )
        if len(result["daily"]) != 1839 or not result["validation"]["valid"]:
            raise ValueError(f"连续账户 {capital} 的净值覆盖或守恒失败")
        write_json(
            receipt,
            {
                "directory": output.name,
                "files": {p.name: file_sha(p) for p in sorted(output.glob("*.json"))},
            },
        )
