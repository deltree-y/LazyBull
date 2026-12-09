"""把 A 袖第 0 步的当日资格和无标签候选母表写成可复核分区。"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import DATA, REFERENCE, file_sha, read_json, write_json
from src.lazybull.features.builder.static_core import _calculate_window_features_static
from src.lazybull.universe.domains import resolve_stock_domain
from src.lazybull.v2.sleeves._registry import get_sleeve_spec

START, END, ANCHOR = "20190401", "20261029", "20190329"
GAP, TAIL = "20260106", "20260203"
INDUSTRY = DATA / "clean/sw_industry_pit.parquet"
ARCHIVE = DATA / (
    "reports/p7_a_full_source_rebuild_20261124/a_rebuild_v1/fold_sources/native_days/"
    "b9bbfb6d3dfc7d3c01c73aa7e07e58734822a975291dc970968d40d3a5d117bb"
)
LISTINGS = DATA / (
    "reports/p7_a_full_source_rebuild_20261124/a_rebuild_v1/runs/"
    "fold0_execution_002_checkpoint_32befc69f8e1/listing_source_evidence"
)
FINANCIAL_L1_CODES = {"480000", "490000"}
FINANCIAL_L1_INDEXES = {"801780", "801790"}
KEYS = ["trade_date", "ts_code"]
SELECTION = ["amount_ma20", "total_mv", "sw_l1_code"]


def partition(dataset: str, day: str) -> Path:
    return DATA / dataset / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"


def trade_calendar() -> pd.DataFrame:
    return pd.read_parquet(DATA / "clean/trade_cal.parquet")


def open_days(cal: pd.DataFrame) -> list[str]:
    dates = pd.to_datetime(cal.loc[cal["is_open"].eq(1), "cal_date"], format="%Y%m%d")
    return sorted(dates.dt.strftime("%Y%m%d").unique())


def archived_day_file(day: str, name: str) -> Path | None:
    path = ARCHIVE / day / name
    if not path.is_file():
        return None
    manifest = read_json(path.with_name("day_manifest.json"))
    if manifest["trade_date"] != day or file_sha(path) != manifest["artifacts"].get(name):
        raise ValueError(f"无标签母表归档日或散列有误：{path}")
    return path


def dated_warning(day: str) -> tuple[pd.DataFrame, str]:
    path = partition("raw/stock_st", day)
    members = pd.read_parquet(path, columns=["trade_date", "ts_code", "name", "type"])
    if members.empty or set(members["trade_date"].astype(str)) != {day}:
        raise ValueError(f"风险警示分区为空或日期不符：{path}")
    return members, file_sha(path)


def dated_names(day: str, warnings: pd.DataFrame) -> tuple[pd.Series, str | None]:
    """优先使用已验的完整时点挂牌名单，风险警示行补充历史简称。"""
    names = warnings.drop_duplicates("ts_code").set_index("ts_code")["name"]
    receipt = LISTINGS / day / "receipt.json"
    if not receipt.is_file():
        return names, None
    values = read_json(receipt)
    pages = values["pages"]
    if values["date"] != day or pages[-1]["rows"] != 0:
        raise ValueError(f"挂牌名单未校验日期或翻页尾部：{receipt}")
    rows = []
    for page in pages:
        path = receipt.with_name(page["file"])
        if file_sha(path) != page["sha256"]:
            raise ValueError(f"挂牌名单原页摘要变化：{path}")
        rows.extend(read_json(path)["items"])
    if len({row[0] for row in rows}) != values["unique_rows"]:
        raise ValueError(f"挂牌名单唯一行数不符：{receipt}")
    dated = pd.Series({f"{code[3:]}.{code[:2].upper()}": name for code, _, name in rows})
    return names.combine_first(dated), file_sha(receipt)


def historical_industry(day: str, roster: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """以入选日含端点、移出日不含端点取当时分类，保留历史版本与金融证据。"""
    active = roster.loc[
        roster["in_date"].le(day) & (roster["out_date"].isna() | roster["out_date"].gt(day))
    ].set_index("ts_code", verify_integrity=True)
    l1 = active["l1_code"].astype("str").str.removesuffix(".0")
    indexes = active.get("index_code", pd.Series(index=active.index, dtype="str"))
    indexes = indexes.astype("str").str.removesuffix(".SI").str.removesuffix(".0")
    explicit_finance = (
        l1.isin(FINANCIAL_L1_CODES)
        | indexes.isin(FINANCIAL_L1_INDEXES)
        | active["l1_name"].isin(["银行", "非银金融"])
        | active["ind_code"].eq("440101")
    )
    status = pd.Series("unresolved", index=active.index, dtype="str")
    status.loc[active["l1_name"].notna()] = "non_financial"
    status.loc[explicit_finance] = "financial"
    proof = archived_day_file(day, "qualification_audit.parquet")
    if proof is not None:
        facts = pd.read_parquet(
            proof, columns=["source_ts_code", "finance_state", "company_type_usable_from"]
        )
        disclosed = facts.loc[
            facts["company_type_usable_from"].astype("str").le(day)
            & facts["finance_state"].isin(["financial", "non_financial"])
        ].drop_duplicates("source_ts_code", keep=False)
        fallback = disclosed.set_index("source_ts_code")["finance_state"]
        status = status.mask(status.eq("unresolved")).combine_first(fallback).fillna("unresolved")
    return l1, status, active["sw_version"]


def reconstruct_missing(
    panel: pd.DataFrame, extra: pd.DataFrame, original: pd.Index, columns: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """只用同日已有键核实可沿用的字段，缺原供应商口径的单元保留 NaN。"""
    paired = panel.index.intersection(extra.index)
    left = panel.loc[paired, columns]
    right = extra.reindex(index=paired, columns=columns)
    same = left.eq(right) | (left.isna() & right.isna())
    verified = same.all().loc[lambda values: values & left.notna().any()].index.tolist()
    output = panel.reindex(original)
    missing = original.difference(panel.index, sort=False)
    output.loc[missing, verified] = extra.reindex(missing)[verified]
    return output, verified


def day_frame(path: Path, day: str, columns: list[str]) -> pd.DataFrame:
    available = pq.ParquetFile(path).schema_arrow.names
    frame = pd.read_parquet(path, columns=[*KEYS, *(c for c in columns if c in available)])
    if not frame["trade_date"].astype(str).eq(day).all():
        raise ValueError(f"特征键超出信号日：{path}")
    return frame.drop(columns="trade_date").set_index("ts_code", verify_integrity=True)


def supplement(
    day: str, panel: pd.DataFrame, mother: pd.Index, columns: list[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    infer = DATA / "features/cs_infer" / f"{day}.parquet"
    archived = archived_day_file(day, "prelabel_mother.parquet")
    sources = {}
    if infer.is_file():
        extra = day_frame(infer, day, columns)
        sources[infer.relative_to(DATA).as_posix()] = file_sha(infer)
        columns_read = list(extra.columns)
        missing = mother.difference(panel.index, sort=False)
        fresh = panel.reindex(mother)
        fresh.loc[missing, columns_read] = extra.reindex(missing)[columns_read]
        return fresh, {"sources": sources, "verified_columns": columns_read, "route": "cs_infer"}
    if archived is not None:
        extra = day_frame(archived, day, columns)
        sources[archived.relative_to(DATA).as_posix()] = file_sha(archived)
        fresh, verified = reconstruct_missing(panel, extra, mother, columns)
        return fresh, {"sources": sources, "verified_columns": verified, "route": "archived_mother"}
    return panel.reindex(mother), {"sources": {}, "verified_columns": [], "route": "missing"}


def qualification(
    day: str, quote: pd.DataFrame, stock: pd.DataFrame, roster: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """母表以原当日行情为分母，严格依照当日事实标记入池状态。"""
    spec = get_sleeve_spec("value", version="1")
    warnings, warning_hash = dated_warning(day)
    names, listing_hash = dated_names(day, warnings)
    l1, finance, version = historical_industry(day, roster)
    frame = quote.set_index("ts_code", verify_integrity=True)
    frame = frame[["is_st", "tradable", "is_suspended", "list_days"]].copy()
    frame["main_board"] = stock["market"].eq("主板").reindex(frame.index, fill_value=False)
    frame["dated_st"] = frame.index.isin(warnings.loc[warnings["type"].eq("ST"), "ts_code"])
    frame["dated_delist"] = names.reindex(frame.index).str.contains("退", na=False)
    frame["dated_name_known"] = frame.index.isin(names.index)
    frame["industry_version"] = version.reindex(frame.index)
    frame["finance_state"] = finance.reindex(frame.index).fillna("unresolved")
    frame["sw_l1_code"] = l1.reindex(frame.index)
    # 清洗层 tradable 也包含旧 ST 标记。本接线替换该条件，单独保留停牌与上市年龄。
    frame["basic_eligible"] = (
        frame["main_board"]
        & frame["list_days"].ge(365)
        & ~frame["dated_st"]
        & ~frame["dated_delist"]
        & frame["is_suspended"].eq(0)
    )
    domain = resolve_stock_domain(spec.domain)
    bounds = {
        "amount_min": float(spec.min_amount_ma20),
        "value_min": float(domain["min_total_mv_wan"]),
        "value_max": float(domain["max_total_mv_wan"]),
    }
    frame = frame.rename(columns={"list_days": "listing_days"})
    return frame, {"stock_st_sha256": warning_hash, "listing_sha256": listing_hash, **bounds}


def apply_selection(frame: pd.DataFrame, bounds: dict[str, Any]) -> pd.DataFrame:
    result = frame.copy()
    result["pass_amount"] = result["amount_ma20"].ge(bounds["amount_min"])
    result["pass_value"] = result["total_mv"].between(bounds["value_min"], bounds["value_max"])
    result["pass_industry"] = result["finance_state"].eq("non_financial")
    result["eligible"] = result[
        ["basic_eligible", "pass_amount", "pass_value", "pass_industry"]
    ].all(axis=1)
    return result


def materialize_day(
    out: Path,
    day: str,
    quote: pd.DataFrame,
    preceding: deque[pd.DataFrame],
    stock: pd.DataFrame,
    industry: pd.DataFrame,
    columns: list[str],
) -> None:
    receipt = out / f"{day}.json"
    output = out / f"{day}.parquet"
    if receipt.exists():
        if file_sha(output) != read_json(receipt)["sha256"]:
            raise ValueError(f"无标签日分片摘要变化：{output}")
        return
    frame, facts = qualification(day, quote, stock, industry)
    train = DATA / "features/cs_train" / f"{day}.parquet"
    infer = DATA / "features/cs_infer" / f"{day}.parquet"
    path = train if train.is_file() else infer
    panel = day_frame(path, day, columns).reindex(columns=columns)
    restored, sources = supplement(day, panel, frame.index, columns)
    restored.loc[~frame.index.isin(panel.index), "list_days"] = frame["listing_days"]
    hist = pd.concat(preceding, ignore_index=True)
    amount = _calculate_window_features_static(hist, quote, 20).set_index("ts_code")
    value_path = partition("clean/daily_basic", day)
    value = pd.read_parquet(value_path, columns=["ts_code", "total_mv"])
    frame["total_mv"] = value.set_index("ts_code", verify_integrity=True)["total_mv"]
    frame["amount_ma20"] = amount["amount_ma20"]
    frame = apply_selection(frame, facts)
    frame["in_original"] = frame.index.isin(panel.index)
    frame["in_archive_or_infer_values"] = restored.notna().any(axis=1)
    frame["model_fields_nonnull"] = restored.notna().sum(axis=1)
    both = pd.concat([frame, restored], axis=1).reset_index().assign(trade_date=day)
    temp = output.with_suffix(".tmp")
    both.to_parquet(temp, index=False, compression="zstd")
    temp.replace(output)
    write_json(
        receipt,
        {
            **facts,
            **sources,
            "sha256": file_sha(output),
            "original_source": path.relative_to(DATA).as_posix(),
            "original_source_sha256": file_sha(path),
            "daily_basic_sha256": file_sha(value_path),
            "daily_sha256": file_sha(partition("clean/daily", day)),
            "mother": len(frame),
            "eligible": int(frame["eligible"].sum()),
            "unknown_finance": int(frame["finance_state"].eq("unresolved").sum()),
            "eligible_missing_panel": int((frame["eligible"] & ~frame["in_original"]).sum()),
            "eligible_all_missing": int(
                (frame["eligible"] & frame["model_fields_nonnull"].eq(0)).sum()
            ),
        },
    )


def materialize(run: Path, first: str, last: str) -> None:
    out = run / "inference"
    out.mkdir(parents=True, exist_ok=True)
    refs = REFERENCE / "root/models/stock_selection"
    columns = list(
        dict.fromkeys(c for p in sorted(refs.glob("v*_features.json")) for c in read_json(p))
    )
    columns = [c for c in columns if c not in SELECTION]
    stock_path = DATA / "clean/stock_basic.parquet"
    stock = pd.read_parquet(stock_path).set_index("ts_code", verify_integrity=True)
    industry = pd.read_parquet(INDUSTRY)
    binding = {
        "code_sha256": file_sha(Path(__file__)),
        "industry_sha256": file_sha(INDUSTRY),
        "stock_basic_sha256": file_sha(stock_path),
        "fields": columns,
    }
    identity = out / "identity.json"
    if identity.exists() and read_json(identity) != binding:
        raise ValueError("无标签母表输入身份变化")
    write_json(identity, binding)
    dates = open_days(trade_calendar())
    ring: deque[pd.DataFrame] = deque(maxlen=20)
    dates = [day for day in dates[dates.index(first) - 20 :] if day <= last]
    for index, day in enumerate(dates, 1):
        quote = pd.read_parquet(partition("clean/daily", day))
        if day >= first:
            materialize_day(out, day, quote, ring, stock, industry, columns)
        ring.append(quote[["ts_code", "trade_date", "close_adj", "vol", "amount"]])
        if index % 100 == 0:
            logger.info("无标签母表已读 {} / {}，最近 {}", index, len(dates), day)
