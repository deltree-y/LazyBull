"""基本面因子模块

将季度频率的财务指标数据（fina_indicator）前向填充到日频，
构建每日基本面查询表，供特征构建使用。

核心逻辑：
- 使用 ann_date（公告日期）而非 end_date（报告期末）作为数据可用时间点
- 防止前视偏差：Q4 报告（end_date=20231231）可能到 2024-04 才公告
- 对每个交易日，找到每只股票最近一次已公告的季报数据
"""

from pathlib import Path
from typing import Dict, List

import numpy as np

import pandas as pd
from loguru import logger

from ..data.loader_announcement import load_report_versions, report_state_by_observation
from .announcement_utils import (
    EventState,
    build_latest_announcement_lookup_by_date,
    choose_revisions,
    with_availability,
)
from .cashflow_quality import (
    _build_ttm_table, _CUM_NUMERIC_COLS, _CLIP_FCF_YIELD, _MIN_ABS_TOTAL_MV_YUAN,
)


# 基本面因子列名
FUNDA_COLS = [
    # 盈利能力（5+5=10）
    'roe_waa', 'roe_dt', 'roa',                    # ROE/ROA 体系
    'or_yoy', 'netprofit_yoy', 'profit_dedt',      # 增速体系
    'q_gr_yoy', 'equity_yoy',                       # 单季增速 + 净资产增长
    'grossprofit_margin', 'netprofit_margin',       # 利润率体系
    # 盈利质量（2）
    'cf_sales', 'cf_nm',                            # 经营现金流/营收, /净利润
    # 偿债/流动性（2+1=3）
    'debt_to_assets', 'current_ratio', 'quick_ratio',
    # 无形资产风险（1）
    'int_to_talcap',                                 # 无形资产/总资本比（商誉风险代理）
    # 运营效率（2）
    'assets_turn', 'inv_turn',
]
FUNDA_AUX_COLS = ['q_ocf_to_sales']
FUNDAMENTAL_FRESHNESS_COL = 'fundamental_freshness_days'


def build_fundamental_lookup_by_date(
    fina_indicator: pd.DataFrame,
    trading_dates: List[str],
) -> Dict[str, pd.DataFrame]:
    """将季度财务指标前向填充到日频，构建每日基本面查询表

    对每只股票，在每个交易日查找 ann_date <= trade_date 的最新季报数据。

    Args:
        fina_indicator: 财务指标 DataFrame，需包含 ts_code, ann_date, end_date,
                        roe_waa, or_yoy, netprofit_yoy, debt_to_assets, q_gr_yoy
        trading_dates: 交易日列表（YYYYMMDD 格式字符串，已排序）

    Returns:
        Dict[str, DataFrame]: {trade_date -> DataFrame(ts_code, roe_waa, or_yoy, ...)}
    """
    df = fina_indicator.copy()

    # 清洗：去掉 ann_date 缺失的记录（无法确定公告时间）
    df = df.dropna(subset=['ann_date'])

    # 确保日期为字符串格式
    df['ann_date'] = df['ann_date'].astype(str).str[:8]
    df['end_date'] = df['end_date'].astype(str).str[:8]

    # 仅去除完全重复记录，保留同一报告期的多次公告版本，交由 PIT 查询按交易日选择。
    # 同 (ts_code, end_date, ann_date) 多次修订时优先保留 update_flag 修正版，
    # 保证同日多公告/多次修订的选取确定、可复现。
    if 'update_flag' in df.columns:
        # update_flag == "1" 表示该条为修正/更新记录（TuShare 文档）；
        # 仅显式识别 1，不臆测任意非空值即为修正版
        df['_updated'] = df['update_flag'].astype(str).str.strip().eq('1')
        df = df.sort_values(
            ['ts_code', 'end_date', 'ann_date', '_updated'], kind='mergesort'
        )
        df = df.drop(columns=['_updated'])
    else:
        df = df.sort_values(['ts_code', 'end_date', 'ann_date'])
    df = df.drop_duplicates(subset=['ts_code', 'end_date', 'ann_date'], keep='last')

    # 确保数值列为 float
    for col in FUNDA_COLS + FUNDA_AUX_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'q_ocf_to_sales' in df.columns:
        if 'cf_sales' in df.columns:
            df['cf_sales'] = df['cf_sales'].combine_first(df['q_ocf_to_sales'])
        else:
            df['cf_sales'] = df['q_ocf_to_sales']

    available_cols = [c for c in FUNDA_COLS if c in df.columns]
    available_aux_cols = [c for c in FUNDA_AUX_COLS if c in df.columns]

    logger.info(f"基本面查询表构建: {df['ts_code'].nunique()} 只股票, {len(trading_dates)} 个交易日")

    factor_df = df[['ts_code', 'ann_date'] + available_cols + available_aux_cols].copy()
    result_dict = build_latest_announcement_lookup_by_date(
        factor_df,
        trading_dates,
        value_cols=available_cols + available_aux_cols,
        freshness_col=FUNDAMENTAL_FRESHNESS_COL,
        log_name='基本面',
    )
    logger.info(f"基本面日频查询表构建完成: {len(result_dict)} 个交易日")
    return result_dict


FUNDAMENTAL = [field for field in FUNDA_COLS if field != "cf_nm"]
CASHFLOW = ["ocf_to_revenue", "ocf_to_profit", "fcf_yield", "capex_to_ocf"]
REPORT_AGES = ["fundamental_freshness_days", "cashflow_freshness_days"]
RAW_FIELDS = [*FUNDAMENTAL, *CASHFLOW]
INDUSTRY_FIELDS = [f"zscore_{name}" for name in RAW_FIELDS]
SIZE_FIELDS = [f"{name}_sz" for name in INDUSTRY_FIELDS]
FINANCE_FIELDS = INDUSTRY_FIELDS + SIZE_FIELDS


def sparse_fields(frame: pd.DataFrame, columns: list[str]) -> EventState:
    """逐字段保留最近已公开的有效报告期，并随值保留版本证据。"""
    ordered = frame.sort_values(["_first", "_release", "end_date"], kind="stable")
    codes = ordered["ts_code"]
    periods = ordered["end_date"].astype(int)
    selected: dict[str, pd.Series] = {}
    for column in columns:
        valid = ordered[column].notna()
        greatest = periods.where(valid, 0).groupby(codes, sort=False).cummax()
        use = valid & periods.eq(greatest)
        for evidence, suffix in (
            (column, ""),
            ("_release", "_release"),
            ("_first", "_first"),
            ("end_date", "_end_date"),
            ("update_flag", "_update_flag"),
        ):
            selected[column + suffix] = (
                ordered[evidence].where(use).groupby(codes, sort=False).ffill()
            )
    states = pd.DataFrame(selected)
    latest = periods.groupby(codes, sort=False).cummax()
    for field in ("_release", "_first", "end_date", "update_flag", "_ambiguity"):
        states[field] = ordered[field].where(periods.eq(latest)).groupby(codes, sort=False).ffill()
    states["ts_code"] = codes
    states["_effective"] = ordered["_first"]
    # 时间线还保留晚到的旧报告期字段，它们可以填补已有状态的真实空缺。
    return EventState(states, priority_period=False, effective="_effective")


class FinancialSources:
    def __init__(self, root: Path, calendar: pd.DatetimeIndex) -> None:
        source = [c for c in FUNDAMENTAL if c != "cf_sales"] + ["q_ocf_to_sales"]
        mandatory = ["ts_code", "ann_date", "end_date", "update_flag"]
        fundamental = load_report_versions(root, "fina_indicator", mandatory + source)
        fundamental = choose_revisions(fundamental, source, "ann_date")
        fundamental["cf_sales"] = fundamental["q_ocf_to_sales"]
        self.fundamental = sparse_fields(
            with_availability(fundamental, "ann_date", calendar), FUNDAMENTAL
        )
        self._cashflow_at = report_state_by_observation(
            root,
            "cashflow",
            mandatory + ["f_ann_date", "report_type", "comp_type", *_CUM_NUMERIC_COLS],
            lambda rows: FinancialSources._cashflow_states(rows, calendar),
        )

    @staticmethod
    def _cashflow_states(
        raw: pd.DataFrame, calendar: pd.DatetimeIndex
    ) -> tuple[EventState, EventState]:
        # 合并报表口径，同日优先以供应商明确标识的修订版为准。
        raw = raw.loc[raw["report_type"].isin(["1", "4", "5"])].copy()
        raw["release"] = raw["f_ann_date"].fillna(raw["ann_date"])
        raw = choose_revisions(raw, _CUM_NUMERIC_COLS, "release")
        ttm = _build_ttm_table(raw)
        prepared = with_availability(ttm, "avail_date", calendar)
        return EventState(prepared), EventState(prepared.dropna(subset=["ocf_to_profit"]))

    def raw_at(self, day: str, codes: pd.Index, size: pd.Series) -> pd.DataFrame:
        date = pd.Timestamp(day)
        fina = self.fundamental.at(date, codes)
        cashflow_state, profit_state = self._cashflow_at(day)
        cash = cashflow_state.at(date, codes)
        profit = profit_state.at(date, codes)
        market_yuan = size.reindex(codes) * 10000.0
        cash["fcf_yield"] = (
            cash["fcf"] / market_yuan.where(market_yuan.abs().ge(_MIN_ABS_TOTAL_MV_YUAN))
        ).clip(*_CLIP_FCF_YIELD)
        cash["ocf_to_profit"] = profit["ocf_to_profit"]
        first = fina[[col for col in fina if col.endswith("_first")]]
        first = pd.concat([first, cash["_first"], profit["_first"]], axis=1)
        if first.gt(date).any().any():
            raise ValueError(f"{day} 财务资料的首个可用日超出信号日")
        ages = pd.DataFrame(
            {
                REPORT_AGES[0]: (date - fina["_release"]).dt.days,
                REPORT_AGES[1]: (date - cash["_release"]).dt.days,
            },
            index=codes,
        )
        return pd.concat([fina[FUNDAMENTAL], cash[CASHFLOW], ages], axis=1)
