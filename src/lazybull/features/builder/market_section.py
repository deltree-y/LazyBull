"""A2.0 同日完整市场截面技术、行业与市值表示。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer

from src.lazybull.factors.hierarchical_industry_neutralization import (
    hierarchical_demean,
    hierarchical_zscore,
)
from src.lazybull.factors.industry import (
    calculate_industry_alpha_windows,
    calculate_industry_momentum_features,
)
from src.lazybull.factors.momentum import calculate_acceleration
from src.lazybull.features.builder.static_core import _calculate_base_features
from src.lazybull.features.builder.static_extra import (
    _add_moneyflow_features_static,
    _add_new_individual_features_static,
    _add_value_dividend_features_static,
)
from src.lazybull.features.neutralization import apply_size_neutralization

from ...data.market_history import MarketSources

RAW = [
    "acceleration",
    "amount_ma20",
    "bb_width",
    "bp",
    "dv_ttm",
    "elg_net_amount_sum_20",
    "intraday_vol_structure",
    "ma_deviation_20",
    "macd_hist",
    "net_mf_amount",
    "opening_strength",
    "order_imbalance",
    "pe_ttm",
    "turnover_rate",
    "volatility_20",
    "volatility_5",
]
Z = [f"zscore_{col}" for col in RAW]
SZ = [f"{col}_sz" for col in Z]
RET = ["ret_1", "ret_5", "ret_20"]
EXTRA = [
    "neu_ret_1",
    "neu_ret_5",
    "neu_ret_20",
    "alpha_industry_5",
    "alpha_industry_20",
    "ind_ret_avg",
    "ind_momentum_rank",
    "zscore_size",
    "spec_score",
]
COLUMNS = [*Z, *SZ, *EXTRA]
KEYS = ["sw_industry_code", "sw_l1_code", "l2_named_key"]
DETAIL = ["open", "high", "low", "pre_close", "vol", "amount", "pct_chg"]
CLEAN = ["close", "close_adj", "tradable", "is_st", "is_suspended", "is_limit_up", "is_limit_down"]
FLOW = ["net_mf_amount", "buy_elg_amount", "sell_elg_amount"]
BASIC = ["pb", "pe_ttm", "dv_ttm", "turnover_rate", "total_mv", "circ_mv"]


class _TrailingBounds(BaseIndexer):
    """预先生成所有证券共用的固定交易日窗边界。"""

    def __init__(self, sessions: int, window: int) -> None:
        super().__init__(window_size=window)
        self.ends = np.arange(1, sessions + 1, dtype="int64")
        self.starts = np.maximum(self.ends - window, 0)

    def get_window_bounds(
        self,
        num_values: int = 0,
        min_periods: int | None = None,
        center: bool | None = None,
        closed: str | None = None,
        step: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if num_values != len(self.ends) or center or closed is not None or step is not None:
            raise ValueError("技术指标日历窗边界与报价表不一致")
        return self.starts, self.ends


def _cached(
    sources: MarketSources, key: tuple[str, str], load: Callable[[], pd.DataFrame]
) -> pd.DataFrame:
    cache = sources.market_cache
    if key not in cache:
        cache[key] = load()
    cache.move_to_end(key)
    if len(cache) > 180:
        cache.popitem(last=False)
    return cache[key]


def source_prices(sources: MarketSources, day: str, detail: bool) -> pd.DataFrame:
    def load() -> pd.DataFrame:
        price, _ = sources.prices(day, DETAIL if detail else None)
        return price

    cache = sources.market_cache
    if not detail and ("price_detail", day) in cache:
        return cache[("price_detail", day)]
    return _cached(sources, ("price_detail" if detail else "price", day), load)


def market_day(day: str, macd_raw: pd.Series, sources: MarketSources) -> pd.DataFrame:
    """在全市场报价母表上重建单日原值与 120 日预热技术指标。"""
    i = sources.positions[day]
    dates = sources.days[max(0, i - 20) : i + 1]
    current = source_prices(sources, day, True)
    clean = sources.day("clean/daily", day, CLEAN).set_index("ts_code")
    if not clean.index.sort_values().equals(current.index.sort_values()):
        raise ValueError(f"{day} 当日清洗交易状态与行情母域的证券键不一致")
    quote = current.join(clean[CLEAN[2:]], validate="one_to_one")
    history = {d: source_prices(sources, d, True).reset_index() for d in dates}
    base = _calculate_base_features(
        quote.reset_index(), history, day, sources.days, i, [5, 10, 20], sources.positions
    )
    valuation = sources.day("raw/daily_basic", day, BASIC, optional=True)
    base = _add_value_dividend_features_static(base, valuation, day)
    flows = [
        _cached(
            sources, ("flow", d), lambda d=d: sources.day("raw/moneyflow", d, FLOW, optional=True)
        )
        for d in dates
    ]
    base = _add_moneyflow_features_static(
        base, pd.concat(flows, ignore_index=True), day, sources.days, i, sources.positions
    )
    base = base.merge(
        calculate_acceleration(base), on=["ts_code", "trade_date"], validate="one_to_one"
    )
    base = base.set_index("ts_code", verify_integrity=True)
    for col in [*RAW, *BASIC]:
        if col not in base:
            base[col] = np.nan
    base["log_total_mv"] = np.log1p(base.total_mv.where(base.total_mv.ge(0)))
    # 技术窗口遵循旧实例的 120 日历史预热和平铺交易日。逐列滚动与旧按股滚动的观察顺序一致。
    price_days = sources.days[max(0, i - 120) : i + 1]
    recent = {d: source_prices(sources, d, d in dates).close_adj for d in price_days}
    closes = pd.DataFrame(recent, index=base.index).T
    twenty = _TrailingBounds(len(closes), 20)
    rolled = closes.rolling(twenty, min_periods=20)
    std = rolled.std().iloc[-1]
    middle = rolled.mean().iloc[-1]
    bands = ((middle + 2 * std) - (middle - 2 * std)).replace(0, np.nan)
    base["bb_width"] = bands / middle.replace(0, np.nan)
    returns = closes.pct_change(fill_method=None)
    for window, bounds in [(5, _TrailingBounds(len(closes), 5)), (20, twenty)]:
        base[f"volatility_{window}"] = returns.rolling(bounds, min_periods=window).std().iloc[-1]
    if not macd_raw.index.sort_values().equals(base.index.sort_values()):
        raise ValueError(f"{day} 连续 MACD 与行情母域证券键不一致")
    base["macd_hist"] = macd_raw.reindex(base.index)
    base["adj_price_missing"] = current.close_adj.isna()
    base[["close", "open", "close_adj", "adj_factor"]] = current[
        ["close", "open", "close_adj", "adj_factor"]
    ]
    return base


def market_features(base: pd.DataFrame, industry: pd.DataFrame) -> pd.DataFrame:
    """按传入的分组键计算 41 个输入，同时保留母域原值。"""
    section = base.join(industry[KEYS], validate="one_to_one")
    section["sw_industry"] = section.l2_named_key
    keys = ("sw_industry_code", "sw_l1_code", "__no_upper_level__")
    z = hierarchical_zscore(section, RAW, *keys)
    # 市值代表只取修复列，避免带入其余原值中的旧标准分。
    sizes = apply_size_neutralization(z[["tradable", "log_total_mv", *Z]]).reindex(columns=SZ)
    out = hierarchical_demean(z, RET, *keys)
    out = out.join(sizes, validate="one_to_one")
    all_stocks = section.reset_index()
    for result in (
        calculate_industry_alpha_windows(all_stocks, [5, 20], "sw_industry"),
        calculate_industry_momentum_features(all_stocks),
    ):
        out = out.join(
            result.drop(columns="trade_date").set_index("ts_code"), validate="one_to_one"
        )
    out = _add_new_individual_features_static(out)
    # 完全无归组的证券各用全市场值。旧样本复现保留历史函数的空组行为。
    missing = out.sw_industry.isna()
    log_size = np.log1p(out.circ_mv)
    tradable_size = log_size[out.tradable.eq(1)]
    std = tradable_size.std()
    values = (
        (log_size[missing] - tradable_size.mean()) / std if pd.notna(std) and std > 0 else np.nan
    )
    out.loc[missing, "zscore_size"] = values
    out.loc[missing, "spec_score"] = -(
        out.loc[missing, "zscore_size"] * out.loc[missing, "zscore_volatility_20"]
    )
    if np.isinf(out[COLUMNS].to_numpy(dtype=float)).any():
        raise ValueError(f"{base.trade_date.iloc[0]} 市场标准化后出现无穷值")
    return out
