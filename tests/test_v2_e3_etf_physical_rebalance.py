# -*- coding: utf-8 -*-
"""E3 协议物理双桶账本与自然现金流再平衡定向单元测试（纯合成数据，零生产依赖）。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Dict, List

import pandas as pd
import pytest

from scripts.v2_p7.e3_etf_physical_account import (
    COMMISSION_RATE,
    ETF_LOT_SIZE,
    MIN_COMMISSION,
    SLIPPAGE_RATE,
    STOCK_CASH_BUFFER,
    ArmSpec,
    JointRebalanceCoordinator,
    PhysicalEtfBook,
    RebalanceAwareStockEngine,
    calc_etf_fee,
    validate_joint_physical_account,
)
from scripts.v2_p7.operating_monthly_baseline import OperatingBaselineEngine
from src.lazybull.universe.base import Universe
from src.lazybull.v2.common.cost import CostModel
from src.lazybull.v2.core.decision.portfolio_merger import SingleSleevePortfolioMerger


def _qrow(td: str, open_p: float, close_p: float, pre_c: float, adj: float) -> Dict:
    return {
        "trade_date": td, "open": open_p, "close": close_p, "pre_close": pre_c, "adj_factor": adj
    }


def _make_etf_quotes(rows: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["trade_date"] = df["trade_date"].astype(str)
    return df.set_index("trade_date").sort_index()


def test_etf_book_lot_fees_and_corporate_conservation() -> None:
    """验证 100 份整手、5 元最低佣金、免印花税与除息/份额折算前后资产精确守恒。"""
    book = PhysicalEtfBook(initial_cash=20_000.0, codes=("511260.SH", "518880.SH"))

    # 1. 小额买入触发 5 元最低佣金 + 5bp 滑点，按 100 份整手买入
    buy_rec = book.buy_etf("20250102", "518880.SH", open_price=5.0, budget=600.0)
    assert buy_rec["shares"] == 100
    assert buy_rec["amount"] == pytest.approx(500.0)
    assert buy_rec["commission"] == pytest.approx(MIN_COMMISSION)
    assert buy_rec["slippage"] == pytest.approx(500.0 * SLIPPAGE_RATE)
    assert buy_rec["fee"] == pytest.approx(5.25)
    assert book.cash == pytest.approx(20_000.0 - 505.25)

    # 2. 较大额买入，验证整手上限与非负现金
    buy_bond = book.buy_etf("20250102", "511260.SH", open_price=135.0, budget=15_000.0)
    assert buy_bond["shares"] == 100
    assert book.shares["511260.SH"] % ETF_LOT_SIZE == 0
    assert book.cash >= 0.0

    # 3. 现金分红除权（模拟 511260.SH 每份派息 1.36 元）
    quotes_div = {
        "511260.SH": _make_etf_quotes([
            _qrow("20250922", 135.5, 135.66, 135.5, 1.0),
            _qrow("20250923", 134.29, 134.4, 134.30, 1.0101),
        ]),
        "518880.SH": _make_etf_quotes([
            _qrow("20250922", 5.1, 5.1, 5.0, 1.0),
            _qrow("20250923", 5.1, 5.1, 5.1, 1.0),
        ]),
    }
    before_div = book.shares["511260.SH"] * 135.66 + book.cash
    div_cash = book.apply_corporate_actions("20250923", "20250922", quotes_div)
    assert div_cash == pytest.approx(100 * (135.66 - 134.30))
    assert book.shares["511260.SH"] == 100
    assert book.shares["511260.SH"] * 134.30 + book.cash == pytest.approx(before_div, abs=1e-6)
    assert book.corporate_events[-1]["kind"] == "cash_dividend"

    # 4. 1 拆 2 标准份额折算
    quotes_split = {
        "511260.SH": _make_etf_quotes([
            _qrow("20250923", 134.29, 134.40, 134.30, 1.0101),
            _qrow("20250924", 67.20, 67.30, 67.20, 2.0202),
        ]),
        "518880.SH": _make_etf_quotes([
            _qrow("20250923", 5.1, 5.1, 5.1, 1.0),
            _qrow("20250924", 5.1, 5.1, 5.1, 1.0),
        ]),
    }
    before_split = book.shares["511260.SH"] * 134.40 + book.cash
    book.apply_corporate_actions("20250924", "20250923", quotes_split)
    assert book.shares["511260.SH"] == 200
    assert book.shares["511260.SH"] * 67.20 + book.cash == pytest.approx(before_split, abs=1e-6)
    assert book.corporate_events[-1]["kind"] == "split"

    # 5. 卖出 ETF 免印花税，费用仅佣金 + 滑点
    sell_rec = book.sell_etf_lots("20250924", "511260.SH", open_price=67.20, lots=2)
    expected_amt = 200 * 67.20
    exp_comm, exp_slip, exp_fee = calc_etf_fee(expected_amt)
    assert exp_comm == pytest.approx(max(MIN_COMMISSION, expected_amt * COMMISSION_RATE))
    assert exp_slip == pytest.approx(expected_amt * SLIPPAGE_RATE)
    assert sell_rec["fee"] == pytest.approx(exp_fee)
    assert book.shares["511260.SH"] == 0


class _DummyStockEngine:
    """轻量股票引擎桩，用于验证跨桶划转不强平在途股票及现金守恒。"""

    def __init__(
        self, cash: float, positions: Dict[str, Dict], open_prices: Dict[str, float]
    ) -> None:
        self.current_capital = float(cash)
        self.positions = positions
        self._open_prices = open_prices
        self.pending_signals = {"20190102": {"signals": {"000001.SZ": 1.0}}}

    def _get_trade_price_open(self, date: pd.Timestamp, stock: str) -> float:
        return self._open_prices[stock]

    def _get_trade_price(self, date: pd.Timestamp, stock: str) -> float:
        return self._open_prices[stock]


def test_cross_bucket_transfer_no_forced_liquidation_and_conservation() -> None:
    """验证股票超配不强平未到期股票、股票低配卖出超配 ETF 补入股票桶，且双桶守恒。"""
    arm = ArmSpec("TEST_80_10_10", 0.80, "511260.SH", 0.10, "518880.SH", 0.10, True)
    quotes = {
        "511260.SH": _make_etf_quotes([
            _qrow("20181228", 100.0, 100.0, 100.0, 1.0),
            _qrow("20190102", 100.0, 100.0, 100.0, 1.0),
            _qrow("20190701", 120.0, 120.0, 120.0, 1.0),
        ]),
        "518880.SH": _make_etf_quotes([
            _qrow("20181228", 5.0, 5.0, 5.0, 1.0),
            _qrow("20190102", 5.0, 5.0, 5.0, 1.0),
            _qrow("20190701", 6.0, 6.0, 6.0, 1.0),
        ]),
    }

    # 场景 1：股票严重超配，但账上自由现金仅有 30,000（其余 970,000 在途未到期股票）
    etf_book = PhysicalEtfBook(initial_cash=200_000.0, codes=("511260.SH", "518880.SH"))
    etf_book.initial_build("20181228", {"511260.SH": 100.0, "518880.SH": 5.0}, arm.etf_weights())
    coord = JointRebalanceCoordinator(arm, etf_book, quotes, "20181126")
    coord.on_day_start("20190102", "20181228")
    assert coord.rebalance_pending is True

    stock_eng = _DummyStockEngine(
        cash=30_000.0,
        positions={"000001.SZ": {"shares": 97_000, "buy_trade_price": 10.0}},
        open_prices={"000001.SZ": 10.0},
    )
    day_sells = [{"action": "sell", "sell_type": "rebalance", "amount": 20_000.0, "cost": 20.0}]
    coord.on_before_stock_buys(stock_eng, pd.Timestamp("20190102"), day_sells)

    # 期望：目标划出约 40,000，但受物理自由现金约束仅划出 30,000 - 100 = 29,900，在途股票 97,000 股毫发无损！
    assert stock_eng.positions["000001.SZ"]["shares"] == 97_000
    assert coord.today_transfer_in_stock == pytest.approx(-(30_000.0 - STOCK_CASH_BUFFER))
    assert stock_eng.current_capital == pytest.approx(STOCK_CASH_BUFFER)
    assert coord.transfers_log[-1]["direction"] == "stock_to_etf"

    # 场景 2：2019-07 股票大跌低配，ETF 大涨超配 -> 卖超配 ETF 补入股票桶
    coord.on_day_start("20190701", "20190102")
    stock_eng2 = _DummyStockEngine(
        cash=100_000.0,
        positions={"000001.SZ": {"shares": 40_000, "buy_trade_price": 10.0}},
        open_prices={"000001.SZ": 10.0},
    )
    etf_cash_before = etf_book.cash
    etf_trade_off = len(etf_book.trades)
    coord.on_before_stock_buys(stock_eng2, pd.Timestamp("20190701"), day_sells)
    assert coord.today_transfer_in_stock > 0.0
    assert stock_eng2.current_capital == pytest.approx(100_000.0 + coord.today_transfer_in_stock)
    assert coord.transfers_log[-1]["direction"] == "etf_to_stock"

    # 验证单日物理守恒门（构造两行 daily_df 检验 validate_joint_physical_account）
    day_etf_trades = etf_book.trades[etf_trade_off:]
    daily_df = pd.DataFrame([
        {
            "trade_date": "20190102", "total_value": 800_000.0,
            "stock_cash": 100_000.0, "stock_sell_amount": 0.0, "stock_buy_amount": 0.0,
            "stock_fees": 0.0, "stock_div_cash": 0.0,
            "etf_cash": etf_cash_before, "etf_sell_amount": 0.0, "etf_buy_amount": 0.0,
            "etf_fees": 0.0, "etf_div_cash": 0.0,
            "transfer_in_stock": 0.0, "transfer_in_etf": 0.0,
            "etf_shares_511260_SH": 1000, "etf_shares_518880_SH": 20000,
        },
        {
            "trade_date": "20190701", "total_value": 800_000.0,
            "stock_cash": stock_eng2.current_capital,
            "stock_sell_amount": 0.0, "stock_buy_amount": 0.0,
            "stock_fees": 0.0, "stock_div_cash": 0.0,
            "etf_cash": etf_book.cash,
            "etf_sell_amount": sum(
                t["amount"] for t in day_etf_trades if t["action"] == "sell"
            ),
            "etf_buy_amount": sum(t["amount"] for t in day_etf_trades if t["action"] == "buy"),
            "etf_fees": sum(t["fee"] for t in day_etf_trades),
            "etf_div_cash": 0.0,
            "transfer_in_stock": coord.today_transfer_in_stock,
            "transfer_in_etf": -coord.today_transfer_in_stock,
            "etf_shares_511260_SH": etf_book.shares["511260.SH"],
            "etf_shares_518880_SH": etf_book.shares["518880.SH"],
        },
    ])
    states = [
        {"trade_date": "20190102", "positions": {"000001.SZ": {"shares": 40_000}}},
        {"trade_date": "20190701", "positions": {"000001.SZ": {"shares": 40_000}}},
    ]
    val = validate_joint_physical_account(daily_df, states, ("511260.SH", "518880.SH"), 800_000.0)
    assert val["valid"] is True, val["violations"]
    assert val["transfer_algebra_sum"] == pytest.approx(0.0)


class _StubUniverse(Universe):
    def __init__(self, codes: List[str]) -> None:
        self._codes = list(codes)

    def get_stocks(self, date: pd.Timestamp, quote_data=None) -> List[str]:
        return list(self._codes)


class _StubSignal:
    top_n = 2

    def __init__(self, codes: List[str]) -> None:
        self._codes = list(codes)

    def generate_ranked(self, date: pd.Timestamp, universe, data) -> List:
        return [(c, float(len(self._codes) - i)) for i, c in enumerate(self._codes)]

    def generate(self, date: pd.Timestamp, universe, data) -> Dict[str, float]:
        return dict(self.generate_ranked(date, universe, data)[: self.top_n])


def test_a100_arm_matches_operating_baseline_engine_exact() -> None:
    """验证 100% 股票臂（rebalance_hook=None）与原 OperatingBaselineEngine 逐分一致。"""
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    dates = pd.bdate_range("2024-01-02", periods=12)
    rows = []
    for idx, dt in enumerate(dates):
        td = dt.strftime("%Y%m%d")
        for j, code in enumerate(codes):
            px = 10.0 + j * 2.0 + idx * 0.15 * (1 if j % 2 == 0 else -0.5)
            rows.append({
                "ts_code": code, "trade_date": td,
                "open": px, "high": px * 1.02, "low": px * 0.98, "close": px * 1.01,
                "open_adj": px, "close_adj": px * 1.01,
                "is_st": 0, "is_suspended": 0, "is_limit_up": 0, "is_limit_down": 0,
                "tradable": 1, "pct_chg": 1.0,
            })
    price_df = pd.DataFrame(rows)
    witness = pd.DataFrame({"ok": [True]})
    feats = {dt.strftime("%Y%m%d"): witness for dt in dates}

    def _make_kwargs() -> Dict:
        return {
            "portfolio_merger": SingleSleevePortfolioMerger(),
            "universe": _StubUniverse(codes),
            "signal": _StubSignal(codes),
            "features_by_date": feats,
            "initial_capital": 1_000_000.0,
            "cost_model": CostModel(0.0001954, 5.0, 0.0005, 0.0005),
            "rebalance_freq": 4,
            "holding_period": 4,
            "stagger_tranches": 2,
            "sell_timing": "open",
            "enable_pending_order": True,
            "enable_position_completion": True,
            "verbose": False,
            "position_sizing": "equal",
            "data_storage": SimpleNamespace(load_raw_by_date=lambda *a, **k: None),
        }

    base = OperatingBaselineEngine(**_make_kwargs())
    cand = RebalanceAwareStockEngine(**_make_kwargs(), rebalance_hook=None)
    nav_base = base.run(dates[0], dates[-1], list(dates), price_df)
    nav_cand = cand.run(dates[0], dates[-1], list(dates), price_df)

    assert len(base.trades) > 0
    pd.testing.assert_frame_equal(nav_base, nav_cand, check_exact=True)
    assert cand.current_capital == pytest.approx(base.current_capital, abs=0.0)
    assert len(cand.trades) == len(base.trades)
