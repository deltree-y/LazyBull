"""D3 排期分散诊断定向单元测试（纯合成数据，不依赖本地 data/ 真实文件）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.buffer_native_replay import FrozenRankSignal, RecordNativeMixin
from scripts.v2_p7.diag_d3_metrics import (
    MIN_FREE_NOTIONAL,
    compute_drawdown,
    compute_window_metrics,
    configure_offset_schedule,
    date_str,
    paired_calendar_bootstrap,
    prepare_step_for_offset,
    summarize_dispersion,
)
from src.lazybull.v2.common.cost import CostModel
from src.lazybull.v2.core.decision.portfolio_merger import SingleSleevePortfolioMerger
from src.lazybull.v2.core.execution.price_index import prepare_price_index
from src.lazybull.v2.hosts.native_engine import NativeMergeBacktestEngineML
from src.lazybull.v2.hosts.paper.performance import calculate_annualized_return


class _SyntheticUniverse:
    """纯合成选股域：返回全部候选代码。"""

    def __init__(self, codes: list[str]) -> None:
        self._codes = list(codes)

    def get_stocks(self, date: pd.Timestamp, quote_data: Any = None) -> list[str]:
        return list(self._codes)


class _SyntheticEngine(RecordNativeMixin, NativeMergeBacktestEngineML):
    """带只读记录的合成原生合并回测引擎。"""


def _build_synthetic_market(
    n_days: int = 35, n_stocks: int = 30
) -> tuple[list[pd.Timestamp], pd.DataFrame, dict[str, list[tuple[str, float]]], list[str]]:
    """构造无停牌、无涨跌停的纯合成日频行情与逐日排名。"""
    dates = list(pd.bdate_range("2024-01-02", periods=n_days))
    codes = [f"{i:06d}.SZ" for i in range(1, n_stocks + 1)]
    rows = []
    for d_idx, ts in enumerate(dates):
        day = ts.strftime("%Y%m%d")
        for s_idx, code in enumerate(codes):
            price = 10.0 + 0.05 * d_idx + 0.1 * s_idx
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "open": price,
                    "high": price * 1.02,
                    "low": price * 0.98,
                    "close": price,
                    "pre_close": price,
                    "close_adj": price,
                    "open_adj": price,
                    "is_st": 0,
                    "list_days": 500,
                    "is_suspended": 0,
                    "is_limit_up": 0,
                    "is_limit_down": 0,
                    "tradable": 1,
                }
            )
    prices = pd.DataFrame(rows)
    ranked = {
        ts.strftime("%Y%m%d"): [(code, float(n_stocks - idx)) for idx, code in enumerate(codes)]
        for ts in dates
    }
    return dates, prices, ranked, codes


def _run_synthetic_engine(stagger_tranches: int, offset: int) -> tuple[_SyntheticEngine, list]:
    """按 D3 偏移驱动逻辑运行纯合成原生引擎。"""
    dates, prices, ranked, codes = _build_synthetic_market(n_days=35, n_stocks=30)
    witness = pd.DataFrame({"ok": [True]})
    engine = _SyntheticEngine(
        portfolio_merger=SingleSleevePortfolioMerger(),
        universe=_SyntheticUniverse(codes),
        signal=FrozenRankSignal(ranked),
        features_by_date={ts.strftime("%Y%m%d"): witness for ts in dates},
        initial_capital=1_000_000.0,
        cost_model=CostModel(0.0001954, 5.0, 0.0005, 0.0005),
        rebalance_freq=20,
        holding_period=20,
        stagger_tranches=stagger_tranches,
        stop_loss_config=None,
        sell_timing="open",
        enable_pending_order=True,
        enable_position_completion=True,
        verbose=False,
        max_weight_per_stock=0.15,
        max_per_industry=None,
        position_sizing="equal",
        enable_early_rebalance_on_empty=True,
        enable_trailing_early_rebalance=True,
    )
    indexes = prepare_price_index(prices)
    engine._trade_date_index = {d: i for i, d in enumerate(dates)}
    for attr in (
        "trade_price_index",
        "pnl_price_index",
        "trade_price_open_index",
        "pnl_price_open_index",
    ):
        setattr(engine, attr, getattr(indexes, attr))
    engine.price_data_cache = prices
    engine._signal_dates = engine._get_rebalance_dates(dates)
    engine._run_total_days = len(dates)
    engine._cycle_anchor_idx = 0

    configure_offset_schedule(engine, dates, offset)
    for idx, ts in enumerate(dates):
        prepare_step_for_offset(engine, idx, ts, offset)
        engine.run_step(ts, dates, prices)
    return engine, dates


@pytest.mark.parametrize("stagger_tranches,offset", [(2, 4), (4, 3)])
def test_offset_prevents_early_rebalance_reset(stagger_tranches: int, offset: int) -> None:
    """验证 offset > 0 时首笔信号在 dates[offset] 触发，未被空仓提前调仓拉回 0。"""
    engine, dates = _run_synthetic_engine(stagger_tranches=stagger_tranches, offset=offset)
    buys = [t for t in engine.trades if t["action"] == "buy"]
    assert buys, "合成回测应产生买入成交"
    first_signal = min(date_str(t["signal_date"]) for t in buys)
    first_fill = min(date_str(t["date"]) for t in buys)
    assert first_signal == dates[offset].strftime("%Y%m%d")
    assert first_fill == dates[offset + 1].strftime("%Y%m%d")
    # 偏移前每一日均保持全现金空仓
    for idx in range(offset):
        assert engine.research_daily[idx]["positions"] == 0
        assert engine.research_daily[idx]["cash"] == pytest.approx(1_000_000.0)


def test_four_tranches_never_exceeds_top_n_20() -> None:
    """验证 4 批排期（每 5 日 5 槽位）全期最大持仓数不突破 top_n=20。"""
    engine, _ = _run_synthetic_engine(stagger_tranches=4, offset=0)
    max_positions = max(row["positions"] for row in engine.research_daily)
    assert 0 < max_positions <= 20
    # 第 1 批信号（idx=0）次日（idx=1）买入不超过 5 只
    assert engine.research_daily[1]["positions"] == 5


def test_window_metrics_calendar_cagr_mdd_and_small_notional() -> None:
    """验证自然日 365 复合年化、最大回撤、小单占比与现金不足统计口径。"""
    daily = [
        {
            "trade_date": "20240101",
            "total_value": 1_000_000.0,
            "nav": 1.0,
            "market_value": 0.0,
            "positions": 0,
        },
        {
            "trade_date": "20240702",
            "total_value": 1_200_000.0,
            "nav": 1.2,
            "market_value": 900_000.0,
            "positions": 10,
        },
        {
            "trade_date": "20241001",
            "total_value": 960_000.0,
            "nav": 0.96,
            "market_value": 800_000.0,
            "positions": 10,
        },
        {
            "trade_date": "20250101",
            "total_value": 1_250_000.0,
            "nav": 1.25,
            "market_value": 1_000_000.0,
            "positions": 10,
        },
    ]
    trades = [
        {
            "date": "20240702",
            "signal_date": "20240701",
            "action": "buy",
            "amount": 20_000.0,
            "cost": 20.0,
        },
        {
            "date": "20240702",
            "signal_date": "20240701",
            "action": "buy",
            "amount": 50_000.0,
            "cost": 40.0,
        },
        {
            "date": "20241001",
            "signal_date": "20240930",
            "action": "sell",
            "amount": 30_000.0,
            "cost": 35.0,
        },
    ]
    cash_events = [
        {"trade_date": "20240702", "ts_code": "000001.SZ", "event": "scaled"},
        {"trade_date": "20241001", "ts_code": "000002.SZ", "event": "unfilled"},
    ]
    metrics = compute_window_metrics(daily, trades, cash_events, "20240101", "20250101")
    expected_cagr = (
        calculate_annualized_return(1_000_000.0, 1_250_000.0, "20250101", "20240101") / 100.0
    )
    assert metrics["calendar_cagr"] == pytest.approx(expected_cagr, rel=1e-12)
    assert metrics["mdd"] == pytest.approx(0.20, rel=1e-12)
    assert metrics["peak_date"] == "20240702"
    assert metrics["bottom_date"] == "20241001"
    assert MIN_FREE_NOTIONAL == pytest.approx(5.0 / 0.0001954, rel=1e-12)
    assert metrics["small_buy_count"] == 1
    assert metrics["small_buy_ratio"] == pytest.approx(0.5)
    assert metrics["cash_scaled_count"] == 1
    assert metrics["cash_unfilled_count"] == 1
    assert metrics["cash_shortage_total"] == 2

    mdd_check, p_date, b_date = compute_drawdown(
        pd.Series([1.0, 1.2, 0.96, 1.25]),
        pd.Series(["20240101", "20240702", "20241001", "20250101"]),
    )
    assert (mdd_check, p_date, b_date) == (pytest.approx(0.20), "20240702", "20241001")


def test_dispersion_summary_and_paired_bootstrap() -> None:
    """验证离散度压缩比、晋级判据开关与 20 日循环块自举确定性。"""
    rows = []
    for offset, cagr, mdd in [(0, 0.25, 0.26), (2, 0.20, 0.28), (4, 0.30, 0.24)]:
        rows.append(
            {
                "window": "main",
                "stagger_tranches": 2,
                "offset": offset,
                "calendar_cagr": cagr,
                "mdd": mdd,
                "small_buy_ratio": 0.01,
            }
        )
    for offset, cagr, mdd in [(0, 0.249, 0.25), (1, 0.251, 0.255), (2, 0.250, 0.245)]:
        rows.append(
            {
                "window": "main",
                "stagger_tranches": 4,
                "offset": offset,
                "calendar_cagr": cagr,
                "mdd": mdd,
                "small_buy_ratio": 0.02,
            }
        )
    summary = summarize_dispersion(pd.DataFrame(rows), "main")
    assert summary["cagr_std_compression"] >= 0.30
    assert summary["criteria"]["all_passed"] is True
    assert summary["recommendation"] == "promote_4_tranches_candidate"

    # 测试配对块自举确定性
    dates = [d.strftime("%Y%m%d") for d in pd.bdate_range("2024-01-02", periods=60)]
    left = [{"trade_date": d, "nav": float(1.0 + 0.001 * i)} for i, d in enumerate(dates)]
    right = [{"trade_date": d, "nav": float(1.0 + 0.0015 * i)} for i, d in enumerate(dates)]
    res1 = paired_calendar_bootstrap(left, right, dates[0], dates[-1], repetitions=200, seed=42)
    res2 = paired_calendar_bootstrap(left, right, dates[0], dates[-1], repetitions=200, seed=42)
    assert res1["calendar_cagr_diff"] == res2["calendar_cagr_diff"]
    assert res1["calendar_cagr_diff"]["p5"] > 0
    assert np.isfinite(res1["mdd_loss_diff"]["p50"])
