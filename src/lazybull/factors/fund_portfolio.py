"""基金持仓因子模块

将公募基金持仓数据（fund_portfolio）按个股聚合后
按 ann_date point-in-time 对齐到日频。

数据来源：Tushare fund_portfolio API（5000 积分）
更新频率：季频（随基金季报/半年报/年报披露）
核心逻辑：
- 汇总所有公募基金对同一只股票的持仓，得到机构共识
- 基金持股比例上升 + 持仓基金数量增加 → 机构看好
- fund_count_chg 捕捉"拥挤度"变化（人多→可能过热，人少→可能冷门价值）

披露口径：一季报/三季报仅披露前十大重仓，半年报/年报披露全量持仓。
故变化量只在相隔两个季度的同口径报告期之间计算（0331↔0930、0630↔1231）。
"""

from itertools import groupby
from operator import itemgetter

from .announcement_utils import date_only_availability
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from ..common.date_utils import normalize_series_to_yyyymmdd
from .announcement_utils import build_latest_announcement_lookup_by_date

FUND_PORTFOLIO_COLS = [
    "fund_hold_ratio",  # 基金持股占流通股比例（全基金汇总）
    "fund_hold_ratio_chg",  # 基金持股比例较同口径上一报告期的变化
    "fund_count",  # 持仓基金数量
    "fund_count_chg",  # 持仓基金数量较同口径上一报告期的变化
]

FUND_PORTFOLIO_FRESHNESS_COL = "fund_portfolio_freshness_days"

FUND_PORTFOLIO_RAW_COLS = [
    "ts_code",
    "symbol",
    "ann_date",
    "end_date",
    "stk_float_ratio",
]

_QUARTER_ENDS = ["0331", "0630", "0930", "1231"]


def _prev_same_scope_end(end_date) -> Optional[str]:
    """返回同披露口径的上一报告期（YYYYMMDD），非法或非季度末返回 None。

    公募基金一季报/三季报仅披露前十大重仓，半年报/年报披露全量持仓，
    故持股比例与持仓基金数只在相隔两个季度的同口径报告期之间可比。
    """
    text = str(end_date)
    if len(text) != 8 or not text.isdigit():
        return None
    year, month_day = text[:4], text[4:]
    if month_day not in _QUARTER_ENDS:
        return None
    idx = _QUARTER_ENDS.index(month_day) - 2
    if idx < 0:
        return f"{int(year) - 1}{_QUARTER_ENDS[idx + 4]}"
    return f"{year}{_QUARTER_ENDS[idx]}"


def _aggregate_fund_portfolio(raw_df: pd.DataFrame) -> pd.DataFrame:
    """将基金级持仓数据聚合到个股级

    Args:
        raw_df: fund_portfolio 原始数据，包含
            ts_code(基金代码), symbol(股票代码), ann_date, end_date,
            stk_mkv_ratio, stk_float_ratio, mkv, amount

    Returns:
        个股级汇总 DataFrame(stock_code, ann_date, end_date,
                            fund_hold_ratio, fund_count)
    """
    available_cols = [c for c in FUND_PORTFOLIO_RAW_COLS if c in raw_df.columns]
    missing_cols = set(FUND_PORTFOLIO_RAW_COLS) - set(available_cols)
    if missing_cols:
        logger.warning(f"fund_portfolio 聚合缺少必要列: {sorted(missing_cols)}")
        return pd.DataFrame(
            columns=["symbol", "end_date", "fund_hold_ratio", "fund_count", "ann_date"]
        )

    # 只保留聚合所需列，避免季度原始明细在内存中保留无关宽列。
    df = raw_df.loc[:, available_cols].copy()

    # 日期标准化（兼容 datetime 和字符串类型）
    for col in ["ann_date", "end_date"]:
        if col in df.columns:
            df[col] = normalize_series_to_yyyymmdd(df[col])

    # 数值列转换
    df["stk_float_ratio"] = pd.to_numeric(df["stk_float_ratio"], errors="coerce")

    df = df.dropna(subset=["symbol", "end_date"])

    # 按个股+季度聚合
    agg_df = (
        df.groupby(["symbol", "end_date"])
        .agg(
            fund_hold_ratio=("stk_float_ratio", "sum"),  # 合计占流通股比例
            fund_count=("ts_code", "nunique"),  # 持仓基金数量
            ann_date=("ann_date", "max"),  # 取最晚公告日作为信息可用时点
        )
        .reset_index()
    )

    return agg_df


def build_fund_portfolio_lookup_by_date(
    fund_portfolio_df: pd.DataFrame,
    trading_dates: List[str],
    pre_aggregated: bool = False,
) -> Dict[str, pd.DataFrame]:
    """将基金持仓数据按 ann_date point-in-time 对齐到日频

    Args:
        fund_portfolio_df: fund_portfolio DataFrame（原始或已聚合）
        trading_dates: 交易日列表（YYYYMMDD 字符串，已排序）
        pre_aggregated: 若为 True，表示传入的已是个股级聚合数据，跳过聚合步骤

    Returns:
        Dict[str, DataFrame]: {trade_date -> DataFrame(ts_code, fund_hold_ratio, ...)}
    """
    if fund_portfolio_df is None or len(fund_portfolio_df) == 0:
        return {}

    # 聚合到个股级（若已预聚合则跳过，节省内存）
    agg = fund_portfolio_df if pre_aggregated else _aggregate_fund_portfolio(fund_portfolio_df)
    if len(agg) == 0:
        return {}

    # 变化量只对比同披露口径的上一报告期（相隔两个季度），避免前十大/全量口径断层
    agg = agg.sort_values(["symbol", "end_date"]).reset_index(drop=True)
    agg["prev_end_date"] = agg["end_date"].map(_prev_same_scope_end)
    keyed = agg.drop_duplicates(subset=["symbol", "end_date"], keep="last").set_index(
        ["symbol", "end_date"]
    )
    prev = keyed.reindex(pd.MultiIndex.from_arrays([agg["symbol"], agg["prev_end_date"]]))

    agg["fund_hold_ratio_chg"] = agg["fund_hold_ratio"].to_numpy() - prev[
        "fund_hold_ratio"
    ].to_numpy(dtype=float)
    agg["fund_count_chg"] = agg["fund_count"].to_numpy() - prev["fund_count"].to_numpy(dtype=float)

    # 上期延迟披露（公告日晚于本期）会造成前视
    prev_ann = pd.Series(prev["ann_date"].to_numpy(), index=agg.index).fillna("")
    lookahead = prev_ann > agg["ann_date"].fillna("")
    agg.loc[lookahead, ["fund_hold_ratio_chg", "fund_count_chg"]] = np.nan

    agg["ts_code"] = agg["symbol"].map(_symbol_to_ts_code)
    agg = agg.dropna(subset=["ts_code", "ann_date"])
    factor_df = agg[["ts_code", "ann_date"] + FUND_PORTFOLIO_COLS].copy()
    return build_latest_announcement_lookup_by_date(
        factor_df,
        trading_dates,
        value_cols=FUND_PORTFOLIO_COLS,
        freshness_col=FUND_PORTFOLIO_FRESHNESS_COL,
        log_name="基金持仓",
    )


def _symbol_to_ts_code(symbol: str) -> str:
    """将股票代码转换为 ts_code 格式

    Args:
        symbol: 股票代码，可以是纯6位数字（如 '000001'）
                或已含交易所后缀（如 '000001.SZ'）

    Returns:
        ts_code 格式，如 '000001.SZ'，无法识别返回 None
    """
    if symbol is None or (isinstance(symbol, float) and pd.isna(symbol)):
        return None
    s = str(symbol).strip()
    if not s or s == "nan":
        return None
    # 如果已含交易所后缀（如 TuShare fund_portfolio 返回的 symbol），直接返回
    if "." in s and s.split(".")[-1] in ("SH", "SZ", "BJ"):
        return s
    s = s.zfill(6)
    if s.startswith(("6", "9")):
        return f"{s}.SH"
    elif s.startswith(("0", "2", "3")):
        return f"{s}.SZ"
    elif s.startswith(("4", "8")):
        return f"{s}.BJ"
    return None


def disclosed_quarter(raw: pd.DataFrame, calendar: tuple[str, ...]) -> pd.DataFrame:
    """同季仅纳入已公告的基金，对同一基金的后续修订计算增量。"""
    raw = raw.rename(columns={"ts_code": "fund"})
    raw = raw.dropna(subset=["symbol", "fund", "end_date"])
    raw["ts_code"] = raw.symbol.map({s: _symbol_to_ts_code(s) for s in raw.symbol.unique()})
    raw = date_only_availability(raw.dropna(subset=["ts_code"]), calendar)
    if raw.empty:
        return pd.DataFrame()
    if raw.end_date.nunique() != 1:
        raise ValueError(f"基金持仓分区含多个报告期 {raw.end_date.unique()}")
    group = ["ts_code", "fund"]
    batch = raw.groupby([*group, "first_day", "ann_date"]).stk_float_ratio.agg(["first", "nunique"])
    batch = batch.reset_index().drop_duplicates([*group, "first_day"], keep="last")
    batch["conflict"] = batch["nunique"].gt(1).astype("int64")
    known = batch["first"].where(batch.conflict.eq(0))
    batch["amount"] = (known.fillna(0) * 100_000_000).round().astype("int64")
    batch["valid"] = known.notna().astype("int64")
    fields = ["amount", "valid", "conflict"]
    batch[fields] -= batch.groupby(group)[fields].shift(fill_value=0)
    batch["fund_count"] = (~batch.duplicated(group)).astype("int64")
    updates = batch.groupby(["ts_code", "first_day"])
    totals = updates[[*fields, "fund_count"]].sum().groupby(level=0).cumsum()
    totals["ratio"] = (totals.amount / 100_000_000).where(
        totals.valid.gt(0) & totals.conflict.eq(0)
    )
    totals["ann_date"] = updates.ann_date.max()
    return (
        totals[["fund_count", "ratio", "ann_date"]]
        .reset_index()
        .assign(end_date=raw.end_date.iat[0])
    )


def fund_events(all_events: pd.DataFrame) -> pd.DataFrame:
    """对各季度已披露的汇总值，按可见的同口径基期计算变化量。"""
    result_cols = ["ts_code", "first_day", "ann_date", *FUND_PORTFOLIO_COLS]
    if all_events.empty:
        return pd.DataFrame(columns=result_cols)
    by = ["ts_code", "first_day", "end_date", "ann_date", "fund_count", "ratio"]
    events = all_events.sort_values(by[:3], kind="stable")[by]
    previous = {p: _prev_same_scope_end(p) for p in events.end_date.unique()}
    rows = []
    for code, company in groupby(events.itertuples(index=False, name=None), key=itemgetter(0)):
        history = {}
        latest = ""
        for first_day, batch in groupby(company, key=itemgetter(1)):
            for _, _, period, release, count, ratio in batch:
                latest = max(period, latest)
                history[period] = release, count, ratio
            release, count, ratio = history[latest]
            _, prior_count, prior_ratio = history.get(previous[latest], (None, np.nan, np.nan))
            rows.append(
                (code, first_day, release, ratio, ratio - prior_ratio, count, count - prior_count)
            )
    return pd.DataFrame(rows, columns=result_cols)
