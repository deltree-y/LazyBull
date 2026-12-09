"""A2.0 拟合与评分共用的未衰减公告值、披露年龄及北向截面。"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.lazybull.factors.announcement_utils import asof_rows, choose_revisions
from src.lazybull.factors.consensus import build_consensus_lookup_by_date
from src.lazybull.factors.earnings import EARNINGS_COLS, earnings_events
from src.lazybull.factors.express import EXPRESS_COLS, express_events
from src.lazybull.factors.fund_portfolio import (
    FUND_PORTFOLIO_COLS,
    FUND_PORTFOLIO_FRESHNESS_COL,
    FUND_PORTFOLIO_RAW_COLS,
    disclosed_quarter,
    fund_events,
)
from src.lazybull.factors.holder import HOLDER_COLS, HOLDER_FRESHNESS_COL, holder_events
from src.lazybull.factors.north_flow import NORTH_NET_BUY_COLS, build_north_flow_lookup_by_date
from src.lazybull.v2.common.freshness import EVENT_FRESHNESS_TO_VALUE_COLUMNS

HOLDER = [*HOLDER_COLS, HOLDER_FRESHNESS_COL]
FUND = [*FUND_PORTFOLIO_COLS, FUND_PORTFOLIO_FRESHNESS_COL]
FileKey = tuple[Path, int, int]


def file_key(path: Path) -> FileKey:
    info = path.stat()
    return path, info.st_size, info.st_mtime_ns


@lru_cache(maxsize=1)
def _holder(key: FileKey, calendar: tuple[str, ...]) -> pd.DataFrame:
    fields = ["ts_code", "ann_date", "end_date", "holder_num"]
    return holder_events(pd.read_parquet(key[0], columns=fields), calendar)


@lru_cache(maxsize=1)
def _fund(keys: tuple[FileKey, ...], calendar: tuple[str, ...]) -> pd.DataFrame:
    quarters = (
        disclosed_quarter(pd.read_parquet(key[0], columns=FUND_PORTFOLIO_RAW_COLS), calendar)
        for key in keys
    )
    return fund_events(pd.concat(quarters, ignore_index=True))


def _files(folder: Path) -> tuple[FileKey, ...]:
    keys = tuple(file_key(p) for p in sorted(folder.glob("*.parquet")))
    if not keys:
        raise FileNotFoundError(f"A2.0 缺少结构化原件 {folder}")
    return keys


def _revisions(keys: tuple[FileKey, ...], fields: list[str]) -> pd.DataFrame:
    identity = ["ts_code", "end_date", "ann_date"]
    columns = [*identity, "update_flag", *fields]
    raw = pd.concat([pd.read_parquet(p, columns=columns) for p, _, _ in keys], ignore_index=True)
    return choose_revisions(raw, fields, "ann_date")


@lru_cache(maxsize=1)
def _announcements(forecast: tuple[FileKey, ...], express: tuple[FileKey, ...]) -> tuple:
    fore = _revisions(forecast, ["type", "p_change_min", "p_change_max"])
    fast = _revisions(express, ["revenue", "yoy_net_profit", "diluted_roe"])
    return earnings_events(fore), express_events(fast, fore)


def _event_rows(events: pd.DataFrame, codes: pd.Index, day: str, age: str) -> pd.DataFrame:
    visible = events.loc[events.ann_date.lt(day)].sort_values(
        ["ts_code", "end_date", "ann_date"], kind="stable"
    )
    rows = visible.drop_duplicates("ts_code", keep="last").set_index("ts_code").reindex(codes)
    rows[age] = (pd.Timestamp(day) - pd.to_datetime(rows.ann_date, format="%Y%m%d")).dt.days
    return rows.drop(columns=["ann_date", "end_date"])


@lru_cache(maxsize=3)
def _read_reports(key: FileKey) -> pd.DataFrame:
    return pd.read_parquet(key[0])


def _consensus(raw: Path, day: str, codes: pd.Index, fields: list[str]) -> pd.DataFrame:
    start = (pd.Timestamp(day) - pd.Timedelta(days=365)).strftime("%Y%m%d")
    keys = [k for k in _files(raw / "report_rc") if start[:4] <= k[0].stem[:4] <= day[:4]]
    if not keys:
        raise FileNotFoundError(f"A2.0 {day} 无研报年度原件")
    reports = pd.concat([_read_reports(key) for key in keys], ignore_index=True)
    visible = reports.loc[reports.report_date.ge(start) & reports.report_date.lt(day)]
    path = raw / "daily" / f"{pd.Timestamp(day):%Y-%m-%d}.parquet"
    prices = pd.read_parquet(path, columns=["ts_code", "close"])
    rows = build_consensus_lookup_by_date(visible, [day], {day: prices}).get(day)
    if rows is None:
        return pd.DataFrame(np.nan, index=codes, columns=fields)
    return rows.set_index("ts_code").reindex(codes)[fields]


@lru_cache(maxsize=100)
def _flow(key: FileKey) -> pd.DataFrame:
    row = pd.read_parquet(key[0]).drop_duplicates()
    day = key[0].stem.replace("-", "")
    if len(row) != 1 or str(row.trade_date.iat[0]) != day:
        raise ValueError(f"北向日表记录或日期不符 {key[0]}")
    return row


def _north_coverage_end(folder: Path, day: str) -> str | None:
    """只核对后继原件的日期键，历史信号的资金数值仍只取到信号日。"""
    name = f"{pd.Timestamp(day):%Y-%m-%d}.parquet"
    successor = min((p for p in folder.glob("????-??-??.parquet") if p.name > name), default=None)
    if successor is None:
        return None
    dates = pd.read_parquet(successor, columns=["trade_date"]).trade_date
    stamp = successor.stem.replace("-", "")
    if len(dates) != 1 or str(dates.iat[0]) != stamp:
        raise ValueError(f"北向后继日表记录或日期不符 {successor}")
    return stamp


def north_flow_day(raw: Path, day: str, calendar: Sequence[str]) -> dict[str, float]:
    """从同一份北向原始日分区计算 A2.0 当日的市场级广播值。"""
    loc = calendar.index(day)
    window = list(calendar[max(0, loc - 85) : loc + 1])
    folder = raw / "moneyflow_hsgt"
    if not folder.is_dir():
        raise FileNotFoundError(f"缺北向资金原件目录 {folder}")
    files = [folder / f"{pd.Timestamp(d):%Y-%m-%d}.parquet" for d in window]
    available = [p for p in files if p.is_file()]
    if not available:
        if day >= "20141117":
            raise FileNotFoundError(f"A2.0 {day} 缺北向资金窗口")
        return {}
    coverage_end = None if available[-1] == files[-1] else _north_coverage_end(folder, day)
    lookup = build_north_flow_lookup_by_date(
        pd.concat([_flow(file_key(p)) for p in available]),
        [day],
        calendar_dates=window,
        coverage_end=coverage_end,
    )
    return lookup.get(day, {})


def _north(raw: Path, day: str, frame: pd.DataFrame, calendar: tuple[str, ...]) -> pd.DataFrame:
    values = north_flow_day(raw, day, calendar)
    cols = frame.columns.intersection(NORTH_NET_BUY_COLS)
    existing = frame.loc[:, cols].copy()
    for col in cols:
        known = existing[col].dropna().to_numpy(dtype="float32")
        if known.size:
            value = values.get(col, np.nan)
            if not np.equal(known, np.float32(value)).all():
                raise ValueError(f"A2.0 {day} {col} 与北向结构化原件不符")
            existing[col] = existing[col].fillna(value)
    return existing


def build_disclosures(
    data_root: Path | str, day: str, base_frame: pd.DataFrame, calendar: Sequence[str]
) -> pd.DataFrame:
    """从同日完整母截面及该日前已披露的原件取数，保持逐股原序。"""
    raw = Path(data_root) / "raw"
    frame = (
        base_frame.set_index("ts_code", verify_integrity=True)
        if "ts_code" in base_frame
        else base_frame
    )
    codes = frame.index
    dates = tuple(calendar)
    parts = []
    if set(HOLDER).intersection(frame):
        parts.append(
            asof_rows(
                _holder(file_key(raw / "stk_holdernumber.parquet"), dates), day, codes, HOLDER
            )
        )
    if set(FUND).intersection(frame):
        parts.append(asof_rows(_fund(_files(raw / "fund_portfolio"), dates), day, codes, FUND))
    if set(NORTH_NET_BUY_COLS).intersection(frame):
        parts.append(_north(raw, day, frame, dates))
    if set(
        [*EARNINGS_COLS, *EXPRESS_COLS, "forecast_freshness_days", "express_freshness_days"]
    ).intersection(frame):
        fore, fast = _announcements(_files(raw / "forecast"), _files(raw / "express"))
        parts.extend(
            [
                _event_rows(fore, codes, day, "forecast_freshness_days"),
                _event_rows(fast, codes, day, "express_freshness_days"),
            ]
        )
    age = "consensus_freshness_days"
    consensus = [c for c in [age, *EVENT_FRESHNESS_TO_VALUE_COLUMNS[age]] if c in frame]
    if consensus:
        parts.append(_consensus(raw, day, codes, consensus))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=codes)
