"""按排名日收盘重建财务状态、现金流 TTM 和截面派生。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha
from scripts.v2_p7.a_v2_baseline_inputs import INDUSTRY, partition
from scripts.v2_p7.a_v2_step0_r3_events import EventState, choose_revisions, load_raw, with_availability
from src.lazybull.factors.cashflow_quality import (
    _CLIP_FCF_YIELD,
    _CUM_NUMERIC_COLS,
    _MIN_ABS_TOTAL_MV_YUAN,
    _build_ttm_table,
)
from src.lazybull.factors.fundamental import FUNDA_COLS
from src.lazybull.factors.hierarchical_industry_neutralization import hierarchical_zscore
from src.lazybull.features.neutralization import apply_size_neutralization

FUNDAMENTAL = [field for field in FUNDA_COLS if field != 'cf_nm']
CASHFLOW = ['ocf_to_revenue', 'ocf_to_profit', 'fcf_yield', 'capex_to_ocf']
REPORT_AGES = ['fundamental_freshness_days', 'cashflow_freshness_days']
DERIVED = [f'zscore_{field}' for field in FUNDAMENTAL + CASHFLOW]
REPORT_FIELDS = [*REPORT_AGES, *DERIVED, *(f'{field}_sz' for field in DERIVED if field != 'zscore_profit_dedt')]


def sparse_fields(frame: pd.DataFrame, columns: list[str]) -> EventState:
    """逐字段保留最近已公开的有效报告期，并随值保留版本证据。"""
    ordered = frame.sort_values(['_first', '_release', 'end_date'], kind='stable')
    codes = ordered['ts_code']
    periods = ordered['end_date'].astype(int)
    selected: dict[str, pd.Series] = {}
    for column in columns:
        valid = ordered[column].notna()
        greatest = periods.where(valid, 0).groupby(codes, sort=False).cummax()
        use = valid & periods.eq(greatest)
        for evidence, suffix in ((column, ''), ('_release', '_release'), ('_first', '_first'), ('end_date', '_end_date'), ('update_flag', '_update_flag')):
            selected[column + suffix] = ordered[evidence].where(use).groupby(codes, sort=False).ffill()
    states = pd.DataFrame(selected)
    latest = periods.groupby(codes, sort=False).cummax()
    for field in ('_release', '_first', 'end_date', 'update_flag', '_ambiguity'):
        states[field] = ordered[field].where(periods.eq(latest)).groupby(codes, sort=False).ffill()
    states['ts_code'] = codes
    states['_effective'] = ordered['_first']
    # 时间线还保留晚到的旧报告期字段，它们可以填补已有状态的真实空缺。
    return EventState(states, priority_period=False, effective='_effective')


class FinancialSources:
    def __init__(self, calendar: pd.DatetimeIndex):
        source = [c for c in FUNDAMENTAL if c != 'cf_sales'] + ['q_ocf_to_sales']
        mandatory = ['ts_code', 'ann_date', 'end_date', 'update_flag']
        fundamental, self.hashes = load_raw('fina_indicator', mandatory + source)
        fundamental = choose_revisions(fundamental, source, 'ann_date')
        fundamental['cf_sales'] = fundamental['q_ocf_to_sales']
        self.fundamental = sparse_fields(with_availability(fundamental, 'ann_date', calendar), FUNDAMENTAL)
        raw, hashes = load_raw('cashflow', mandatory + ['f_ann_date', 'report_type', 'comp_type', *_CUM_NUMERIC_COLS])
        self.hashes.update(hashes)
        # 合并报表口径，同日优先以供应商明确标识的修订版为准。
        raw = raw.loc[raw['report_type'].isin(['1', '4', '5'])].copy()
        raw['release'] = raw['f_ann_date'].fillna(raw['ann_date'])
        raw = choose_revisions(raw, _CUM_NUMERIC_COLS, 'release')
        self.cash_raw = raw
        ttm = _build_ttm_table(raw)
        prepared = with_availability(ttm, 'avail_date', calendar)
        self.cashflow = EventState(prepared)
        self.profit = EventState(prepared.dropna(subset=['ocf_to_profit']))
        self.industry = pd.read_parquet(INDUSTRY)
        self.hashes[INDUSTRY.relative_to(DATA).as_posix()] = file_sha(INDUSTRY)

    def _mother(self, day: str, quote: pd.DataFrame, size: pd.Series) -> pd.DataFrame:
        roster = self.industry
        active = roster.loc[roster['in_date'].le(day) & (roster['out_date'].isna() | roster['out_date'].gt(day))]
        codes = active.set_index('ts_code', verify_integrity=True).reindex(quote.index)
        return pd.DataFrame({
            'tradable': quote['tradable'],
            'log_total_mv': np.log1p(size.where(size.ge(0))),
            'sw_industry_code': codes['l2_code'],
            'sw_l1_code': codes['l1_code'],
            'industry_version': codes['sw_version'],
        }, index=quote.index)

    def at(self, day: str, quote: pd.DataFrame, size: pd.Series) -> pd.DataFrame:
        date = pd.Timestamp(day)
        mother = self._mother(day, quote, size)
        fina = self.fundamental.at(date, quote.index)
        cash = self.cashflow.at(date, quote.index)
        profit = self.profit.at(date, quote.index)
        market_yuan = size * 10000.0
        cash['fcf_yield'] = (cash['fcf'] / market_yuan.where(market_yuan.abs().ge(_MIN_ABS_TOTAL_MV_YUAN))).clip(*_CLIP_FCF_YIELD)
        cash['ocf_to_profit'] = profit['ocf_to_profit']
        mother = pd.concat([mother, fina[FUNDAMENTAL], cash[CASHFLOW]], axis=1)
        normalized = hierarchical_zscore(
            mother, FUNDAMENTAL + CASHFLOW, 'sw_industry_code', 'sw_l1_code', '__missing_l1__',
        )
        normalized = apply_size_neutralization(normalized)
        evidence = fina[[c for c in fina.columns if c not in FUNDAMENTAL]].add_prefix('fina_')
        cash_evidence = cash[['_release', '_first', 'end_date', 'fcf', 'ocf']].add_prefix('cash_')
        profit_evidence = profit[['_release', '_first', 'end_date']].add_prefix('ocf_to_profit_')
        ages = pd.DataFrame({
            REPORT_AGES[0]: (date - fina['_release']).dt.days,
            REPORT_AGES[1]: (date - cash['_release']).dt.days,
        }, index=quote.index)
        for source in (fina, cash, profit):
            first = source[[c for c in source if c.endswith('_first')]]
            if first.gt(date).any().any():
                raise ValueError(f'{day} 财报状态含未公开版本')
        return pd.concat([normalized, ages, evidence, cash_evidence, profit_evidence], axis=1)


def mother_inputs(day: str) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    daily = partition('clean/daily', day)
    basic = partition('clean/daily_basic', day)
    quote = pd.read_parquet(daily, columns=['ts_code', 'close', 'tradable']).set_index('ts_code', verify_integrity=True)
    size = pd.read_parquet(basic, columns=['ts_code', 'total_mv']).set_index('ts_code', verify_integrity=True)['total_mv']
    return quote, size.reindex(quote.index), {p.relative_to(DATA).as_posix(): file_sha(p) for p in (daily, basic)}
