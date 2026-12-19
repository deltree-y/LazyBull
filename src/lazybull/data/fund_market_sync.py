# -*- coding: utf-8 -*-
"""场内现货 ETF 结构化数据同步、只读加载与就绪检查。

存储与股票原始数据物理隔离，按自然年分区：
- 日线行情：{root}/raw/fund_daily/{YYYY}-12-31.parquet
- 复权因子：{root}/raw/fund_adj/{YYYY}-12-31.parquet
- 基础信息：{root}/raw/fund_basic.parquet（单文件，market="E"）
"""

from __future__ import annotations

import math
import re
from hashlib import file_digest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pyarrow as pa

FUND_PAGE_LIMIT: int = 2000

FUND_DAILY_API: str = "fund_daily"
FUND_DAILY_FIELDS: Tuple[str, ...] = (
    "ts_code",
    "trade_date",
    "pre_close",
    "open",
    "high",
    "low",
    "close",
    "change",
    "pct_chg",
    "vol",
    "amount",
)
FUND_DAILY_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_code", pa.string()),
        pa.field("trade_date", pa.string()),
        *(pa.field(name, pa.float64()) for name in FUND_DAILY_FIELDS[2:]),
    ]
)

FUND_ADJ_API: str = "fund_adj"
FUND_ADJ_FIELDS: Tuple[str, ...] = ("ts_code", "trade_date", "adj_factor")
FUND_ADJ_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("ts_code", pa.string()),
        pa.field("trade_date", pa.string()),
        pa.field("adj_factor", pa.float64()),
    ]
)

FUND_BASIC_API: str = "fund_basic"
FUND_BASIC_FIELDS: Tuple[str, ...] = (
    "ts_code",
    "name",
    "management",
    "fund_type",
    "found_date",
    "list_date",
    "status",
    "market",
)
FUND_BASIC_SCHEMA: pa.Schema = pa.schema(
    [pa.field(name, pa.string()) for name in FUND_BASIC_FIELDS]
)

DEFAULT_ETF_NAMES: Dict[str, str] = {
    "511260.SH": "十年国债ETF",
    "511010.SH": "国债ETF",
    "518880.SH": "黄金ETF",
}

_DATE_PATTERN = re.compile(r"^[0-9]{8}$")
_QUOTE_COLUMNS: Tuple[str, ...] = (*FUND_DAILY_FIELDS, "adj_factor", "open_adj", "close_adj")
_DAY_REQUIRED_FIELDS: Tuple[str, ...] = ("open", "close", "pre_close", "adj_factor")
_PREV_DAY_REQUIRED_FIELDS: Tuple[str, ...] = ("close", "adj_factor")
_INCREMENTAL_LOOKBACK_DAYS: int = 10


def _normalize_etf_codes(etf_codes: Sequence[str]) -> Tuple[str, ...]:
    """规范化并去重升序排列 ETF 代码。"""
    return tuple(sorted({str(code).strip().upper() for code in etf_codes if str(code).strip()}))


def _validate_day_str(day: str) -> str:
    """校验 8 位 YYYYMMDD 日期字符串。"""
    normalized = str(day).strip()
    if not _DATE_PATTERN.fullmatch(normalized):
        raise ValueError(f"日期格式非法（须为 8 位 YYYYMMDD）: {day!r}")
    return normalized


def _empty_typed_frame(fields: Tuple[str, ...]) -> pd.DataFrame:
    """构造带标准列与类型的空行情/复权 DataFrame。"""
    data = {
        col: pd.Series(dtype="object" if col in ("ts_code", "trade_date") else "float64")
        for col in fields
    }
    return pd.DataFrame(data)


def _normalize_market_frame(
    frame: Optional[pd.DataFrame],
    fields: Tuple[str, ...],
    day: str,
    api_name: str,
) -> pd.DataFrame:
    """规范化 fund_daily / fund_adj 批次，校验主键格式并执行零未来守卫。"""
    if frame is None or frame.empty:
        return _empty_typed_frame(fields)
    if "ts_code" not in frame.columns or "trade_date" not in frame.columns:
        raise ValueError(f"{api_name} 返回数据缺少主键列 ts_code 或 trade_date")
    work = frame.copy()
    if work["ts_code"].isna().any() or work["trade_date"].isna().any():
        raise ValueError(f"{api_name} 返回数据存在空 ts_code 或 trade_date")
    work["ts_code"] = work["ts_code"].astype(str).str.strip().str.upper()
    work["trade_date"] = (
        work["trade_date"].astype(str).str.strip().str.replace("-", "", regex=False)
    )
    if (work["ts_code"] == "").any():
        raise ValueError(f"{api_name} 返回数据存在空字符串 ts_code")
    if not work["trade_date"].str.fullmatch(r"[0-9]{8}").all():
        raise ValueError(f"{api_name} 返回数据存在非法 trade_date 格式")
    if (work["trade_date"] > day).any():
        bad_max = str(work["trade_date"].max())
        raise ValueError(f"{api_name} 返回未来日期数据（最大 {bad_max} > 目标日 {day}），拒绝落盘")
    for col in fields[2:]:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")
        else:
            work[col] = pd.Series(float("nan"), index=work.index, dtype="float64")
    return work.loc[:, list(fields)].reset_index(drop=True)


def _coerce_partition_frame(frame: pd.DataFrame, fields: Tuple[str, ...]) -> pd.DataFrame:
    """统一既有分区列类型以便与新批次无损拼接去重。"""
    work = frame.copy()
    work["ts_code"] = work["ts_code"].astype(str).str.strip().str.upper()
    work["trade_date"] = work["trade_date"].astype(str).str.strip()
    for col in fields[2:]:
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")
    return work.loc[:, list(fields)].reset_index(drop=True)


def _merge_year_partition(
    path: Path,
    new_rows: pd.DataFrame,
    fields: Tuple[str, ...],
    schema: pa.Schema,
    family: str,
) -> int:
    """合并单个年度分区，校验主键无冲突后原子落盘，返回新增行数。"""
    from .structured_sync import save_table

    if path.is_file():
        old_df = _coerce_partition_frame(pd.read_parquet(path), fields)
    else:
        old_df = _empty_typed_frame(fields)
    combined = pd.concat([old_df, new_rows], ignore_index=True)
    merged = combined.drop_duplicates(ignore_index=True)
    if merged.duplicated(subset=["ts_code", "trade_date"]).any():
        dup = merged.loc[
            merged.duplicated(subset=["ts_code", "trade_date"], keep=False),
            ["ts_code", "trade_date"],
        ].head(5)
        raise ValueError(
            f"{family} 年度分区 {path.name} 存在主键冲突（同日不同值），拒绝覆盖: "
            f"{dup.to_dict(orient='records')}"
        )
    merged = merged.sort_values(["trade_date", "ts_code"], kind="mergesort").reset_index(drop=True)
    added = len(merged) - len(old_df)
    if added > 0 or not path.is_file():
        save_table(path, merged, schema)
    return added


def _latest_etf_day(root: Path, family: str, code: str, day: str) -> Optional[str]:
    """扫描年度分区，找出指定代码 <= day 的最大已落盘交易日。"""
    folder = root / "raw" / family
    if not folder.is_dir():
        return None
    latest: Optional[str] = None
    for path in sorted(folder.glob("????-12-31.parquet"), reverse=True):
        frame = pd.read_parquet(path, columns=["ts_code", "trade_date"])
        if frame.empty:
            continue
        codes = frame["ts_code"].astype(str).str.strip().str.upper()
        dates = frame["trade_date"].astype(str).str.strip()
        matched = dates.loc[codes.eq(code) & dates.le(day)]
        if not matched.empty:
            candidate = str(matched.max())
            if latest is None or candidate > latest:
                latest = candidate
    return latest


def _sync_family_for_codes(
    root: Path,
    client: Any,
    family: str,
    api_name: str,
    fields: Tuple[str, ...],
    schema: pa.Schema,
    day: str,
    codes: Tuple[str, ...],
    cold_start_date: str,
) -> int:
    """按代码增量拉取 fund_daily 或 fund_adj 并分年合并落盘。"""
    total_added = 0
    for code in codes:
        last_day = _latest_etf_day(root, family, code, day)
        if last_day is None:
            start_date = min(day, cold_start_date)
        else:
            lookback = (
                pd.Timestamp(last_day) - pd.Timedelta(days=_INCREMENTAL_LOOKBACK_DAYS)
            ).strftime("%Y%m%d")
            start_date = min(day, lookback)
        raw = client._query_with_pagination(
            api_name,
            fields=list(fields),
            page_limit=FUND_PAGE_LIMIT,
            ts_code=code,
            start_date=start_date,
            end_date=day,
        )
        normalized = _normalize_market_frame(raw, fields, day, api_name)
        if normalized.empty:
            continue
        for year, group in normalized.groupby(normalized["trade_date"].str[:4], sort=True):
            path = root / f"raw/{family}/{year}-12-31.parquet"
            total_added += _merge_year_partition(
                path, group.reset_index(drop=True), fields, schema, family
            )
    return total_added


def _normalize_basic_frame(frame: Optional[pd.DataFrame]) -> pd.DataFrame:
    """规范化 fund_basic 列为字符串，保留缺失值为 None。"""
    if frame is None or frame.empty:
        return pd.DataFrame({col: pd.Series(dtype="object") for col in FUND_BASIC_FIELDS})
    work = pd.DataFrame(index=frame.index)
    for col in FUND_BASIC_FIELDS:
        if col not in frame.columns:
            work[col] = None
            continue
        series = frame[col]
        work[col] = [
            None if pd.isna(val) or not str(val).strip() else str(val).strip()
            for val in series
        ]
    work = work.loc[work["ts_code"].notna()].copy()
    work["ts_code"] = work["ts_code"].str.upper()
    return work.reset_index(drop=True)


def _sync_fund_basic(root: Path, client: Any, codes: Tuple[str, ...]) -> int:
    """按需同步场内基金基础信息（market='E'），按 ts_code 保留最新非空记录。"""
    from .structured_sync import save_table

    basic_path = root / "raw/fund_basic.parquet"
    old_df = _normalize_basic_frame(pd.read_parquet(basic_path)) if basic_path.is_file() else None
    if old_df is not None and set(codes) <= set(old_df["ts_code"]):
        return len(old_df)
    fetched = client._query_with_pagination(
        FUND_BASIC_API,
        fields=list(FUND_BASIC_FIELDS),
        page_limit=FUND_PAGE_LIMIT,
        market="E",
    )
    new_df = _normalize_basic_frame(fetched)
    parts = [df for df in (old_df, new_df) if df is not None and not df.empty]
    if not parts:
        return len(old_df) if old_df is not None else 0
    combined = pd.concat(parts, ignore_index=True)
    merged = (
        combined.groupby("ts_code", sort=True, as_index=False)
        .last()
        .loc[:, list(FUND_BASIC_FIELDS)]
        .reset_index(drop=True)
    )
    save_table(basic_path, merged, FUND_BASIC_SCHEMA)
    return len(merged)


def sync_etf_market(
    root: Path,
    client: Any,
    day: str,
    etf_codes: Sequence[str],
    *,
    cold_start_date: str = "20180101",
) -> Dict[str, Any]:
    """同步指定场内 ETF 的日线行情、复权因子与基础信息。"""
    codes = _normalize_etf_codes(etf_codes)
    if not codes:
        return {}
    target_day = _validate_day_str(day)
    cold_start = _validate_day_str(cold_start_date)
    base_root = Path(root)
    daily_added = _sync_family_for_codes(
        base_root,
        client,
        "fund_daily",
        FUND_DAILY_API,
        FUND_DAILY_FIELDS,
        FUND_DAILY_SCHEMA,
        target_day,
        codes,
        cold_start,
    )
    adj_added = _sync_family_for_codes(
        base_root,
        client,
        "fund_adj",
        FUND_ADJ_API,
        FUND_ADJ_FIELDS,
        FUND_ADJ_SCHEMA,
        target_day,
        codes,
        cold_start,
    )
    basic_rows = _sync_fund_basic(base_root, client, codes)
    return {
        "codes": list(codes),
        "fund_daily_added": int(daily_added),
        "fund_adj_added": int(adj_added),
        "fund_basic_rows": int(basic_rows),
    }


def etf_partition_identities(
    root: Path,
    day: str,
    etf_codes: Sequence[str],
) -> Dict[str, str]:
    """计算目标日及跨年 T-1 相关年度分区的 SHA256 文件身份。"""
    codes = _normalize_etf_codes(etf_codes)
    if not codes:
        return {}
    target_day = _validate_day_str(day)
    base_root = Path(root)
    current_year = target_day[:4]
    prev_year = str(int(current_year) - 1)
    identities: Dict[str, str] = {}
    for year in (prev_year, current_year):
        for family in ("fund_daily", "fund_adj"):
            path = base_root / f"raw/{family}/{year}-12-31.parquet"
            if not path.is_file():
                if year == current_year:
                    raise FileNotFoundError(f"场内 ETF 缺少当年分区文件: {path}")
                continue
            with path.open("rb") as stream:
                identities[path.relative_to(base_root).as_posix()] = file_digest(
                    stream, "sha256"
                ).hexdigest()
    return dict(sorted(identities.items()))


def _load_family_rows(
    root: Path,
    family: str,
    fields: Tuple[str, ...],
    codes: Tuple[str, ...],
    min_year: Optional[int],
    max_year: Optional[int],
) -> pd.DataFrame:
    """按年份剪枝读取指定家族分区，并校验主键无重复。"""
    folder = root / "raw" / family
    if not folder.is_dir():
        return _empty_typed_frame(fields)
    frames: List[pd.DataFrame] = []
    code_set = set(codes)
    for path in sorted(folder.glob("????-12-31.parquet")):
        year = int(path.name[:4])
        if (min_year is not None and year < min_year) or (
            max_year is not None and year > max_year
        ):
            continue
        part = _coerce_partition_frame(pd.read_parquet(path), fields)
        part = part.loc[part["ts_code"].isin(code_set)]
        if not part.empty:
            frames.append(part)
    if not frames:
        return _empty_typed_frame(fields)
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(subset=["ts_code", "trade_date"]).any():
        raise ValueError(f"{family} 存在重复 (ts_code, trade_date) 主键，分区数据已损坏")
    return combined


def _empty_quote_frame() -> pd.DataFrame:
    """构造含标准行情/复权/派生列及空 trade_date 索引的空表。"""
    data = {
        col: pd.Series(dtype="object" if col in ("ts_code", "trade_date") else "float64")
        for col in _QUOTE_COLUMNS
    }
    frame = pd.DataFrame(data)
    frame.index = pd.Index([], name="trade_date", dtype="object")
    return frame


def load_etf_quotes(
    root: Path,
    etf_codes: Sequence[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """只读加载并内连接 fund_daily 与 fund_adj，派生 open_adj / close_adj。"""
    codes = _normalize_etf_codes(etf_codes)
    if not codes:
        return {}
    start = _validate_day_str(start_date) if start_date is not None else None
    end = _validate_day_str(end_date) if end_date is not None else None
    min_year = int(start[:4]) if start is not None else None
    max_year = int(end[:4]) if end is not None else None
    base_root = Path(root)
    daily_df = _load_family_rows(
        base_root, "fund_daily", FUND_DAILY_FIELDS, codes, min_year, max_year
    )
    adj_df = _load_family_rows(base_root, "fund_adj", FUND_ADJ_FIELDS, codes, min_year, max_year)
    joined = daily_df.merge(adj_df, on=["ts_code", "trade_date"], how="inner")
    if start is not None:
        joined = joined.loc[joined["trade_date"] >= start]
    if end is not None:
        joined = joined.loc[joined["trade_date"] <= end]
    result: Dict[str, pd.DataFrame] = {}
    for code in codes:
        sub = joined.loc[joined["ts_code"] == code].copy()
        if sub.empty:
            result[code] = _empty_quote_frame()
            continue
        sub["open_adj"] = sub["open"] * sub["adj_factor"]
        sub["close_adj"] = sub["close"] * sub["adj_factor"]
        sub = sub.sort_values("trade_date", kind="mergesort")
        sub = sub.loc[:, list(_QUOTE_COLUMNS)].set_index("trade_date", drop=False)
        result[code] = sub
    return result


def _is_positive_finite(value: Any) -> bool:
    """判断单个行情/复权数值是否为有限正实数。"""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num > 0.0


def _check_single_etf_readiness(
    code: str,
    df: pd.DataFrame,
    target_day: str,
    prev: Optional[str],
) -> List[str]:
    """检查单只场内 ETF 在目标日及可选上一交易日的就绪缺口。"""
    gaps: List[str] = []
    if target_day not in df.index:
        gaps.append(f"场内 ETF {code} 缺少当日({target_day})行情或复权因子")
    else:
        row = df.loc[target_day]
        bad_cols = [col for col in _DAY_REQUIRED_FIELDS if not _is_positive_finite(row[col])]
        if bad_cols:
            gaps.append(
                f"场内 ETF {code} 缺少当日({target_day})行情或复权因子有效值: {bad_cols}"
            )
    if prev is None:
        return gaps
    if prev not in df.index:
        gaps.append(f"场内 ETF {code} 缺少上一交易日({prev})收盘价或复权因子")
        return gaps
    prev_row = df.loc[prev]
    bad_prev = [
        col for col in _PREV_DAY_REQUIRED_FIELDS if not _is_positive_finite(prev_row[col])
    ]
    if bad_prev:
        gaps.append(
            f"场内 ETF {code} 缺少上一交易日({prev})收盘价或复权因子有效值: {bad_prev}"
        )
    return gaps


def check_etf_readiness(
    root: Path,
    etf_codes: Sequence[str],
    day: str,
    prev_day: Optional[str] = None,
) -> List[str]:
    """检查目标日及可选上一交易日的 ETF 行情与复权因子完备性。"""
    codes = _normalize_etf_codes(etf_codes)
    if not codes:
        return []
    target_day = _validate_day_str(day)
    prev = _validate_day_str(prev_day) if prev_day is not None else None
    quotes = load_etf_quotes(root, codes, start_date=prev or target_day, end_date=target_day)
    gaps: List[str] = []
    for code in codes:
        gaps.extend(_check_single_etf_readiness(code, quotes[code], target_day, prev))
    return gaps


def load_etf_names(root: Path) -> Dict[str, str]:
    """加载场内 ETF 中文简称映射（以内置核心映射为基底，fund_basic 覆盖/扩充）。"""
    names = dict(DEFAULT_ETF_NAMES)
    basic_path = Path(root) / "raw/fund_basic.parquet"
    if not basic_path.is_file():
        return names
    frame = pd.read_parquet(basic_path, columns=["ts_code", "name"])
    for ts_code, name in frame.itertuples(index=False, name=None):
        if pd.isna(ts_code) or pd.isna(name):
            continue
        code_str = str(ts_code).strip().upper()
        name_str = str(name).strip()
        if code_str and name_str:
            names[code_str] = name_str
    return names


__all__ = [
    "DEFAULT_ETF_NAMES",
    "FUND_ADJ_API",
    "FUND_ADJ_FIELDS",
    "FUND_ADJ_SCHEMA",
    "FUND_BASIC_API",
    "FUND_BASIC_FIELDS",
    "FUND_BASIC_SCHEMA",
    "FUND_DAILY_API",
    "FUND_DAILY_FIELDS",
    "FUND_DAILY_SCHEMA",
    "FUND_PAGE_LIMIT",
    "check_etf_readiness",
    "etf_partition_identities",
    "load_etf_names",
    "load_etf_quotes",
    "sync_etf_market",
]
