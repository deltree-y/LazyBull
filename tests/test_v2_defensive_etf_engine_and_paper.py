"""阶段 1B 双桶引擎、纸面原子提交和恢复的合成回归。"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from src.lazybull.data.fund_market_sync import load_etf_quotes
from src.lazybull.v2.common.cost import CostModel
from src.lazybull.v2.common.trading_config import TradingConfig
from src.lazybull.v2.core.accounting.defensive_etf_book import (
    COORDINATOR_ATTR,
    DEFENSIVE_ETF_STATE_KEY,
    DefensiveEtfBook,
    DefensiveEtfCoordinator,
    calc_etf_fee,
)
from src.lazybull.v2.core.accounting.engine_state import export_state, loads_blob, state_to_blob
from src.lazybull.v2.core.signal.base import Signal
from src.lazybull.v2.hosts.backtest.runtime import create_backtest_engine_from_config
from src.lazybull.v2.hosts.paper import entrypoints, factory
from src.lazybull.v2.hosts.paper.config_adapter import DefensiveEtfConfig, PaperHostError
from src.lazybull.v2.hosts.paper.state_service import adjust_v2_account, reset_v2_t0
from tests import test_v2_a20_host
from tests.test_v2_defensive_etf_data_and_config import _adj_row, _daily_row
from tests.test_v2_p2a_t5_equivalence import (
    _FakeStorage,
    _make_det_signal,
    _StaticUniverse,
)
from tests.test_v2_p4_t2_factory import _CALENDAR_STRS, _CODES

a20_account = test_v2_a20_host.account
ETF_CODES = ("511260.SH", "518880.SH")
WEIGHTS = tuple((code, 0.1) for code in ETF_CODES)
ENABLED = DefensiveEtfConfig(enabled=True, stock_weight=0.8, targets=WEIGHTS)
SECTION = {
    "enabled": True,
    "stock_weight": 0.8,
    "etf_weights": dict(WEIGHTS),
    "rebalance_deadband": 0.01,
}
CAPITAL = 1_000_000.0
FIRST, SECOND, THIRD = _CALENDAR_STRS[:3]
STOCK_COST = (0.0001954, 5.0, 0.0005, 0.0005)


def _etf_rows(root, days, missing=None) -> None:
    for year in sorted({day[:4] for day in days}):
        daily, adj = [], []
        for code, price in zip(ETF_CODES, (105.0, 6.0), strict=True):
            for day in days:
                if day[:4] != year:
                    continue
                daily.append(_daily_row(code, day, close=price, open_px=price - 0.05))
                if (code, day) != missing:
                    adj.append(_adj_row(code, day, factor=1.0))
        for family, rows in (("fund_daily", daily), ("fund_adj", adj)):
            folder = root / "raw" / family
            folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(folder / f"{year}-12-31.parquet", index=False)


def _set_section(root, section) -> None:
    path = root / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if section is None:
        config.pop("defensive_etf", None)
    else:
        config["defensive_etf"] = section
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def _paper(a20_account, section=SECTION, *, missing=None):
    root, data = a20_account
    _set_section(root, section)
    _etf_rows(data, _CALENDAR_STRS, missing=missing)
    return factory.create_paper_host(store=root, data_root=str(data))


def _snapshot(host) -> dict:
    return loads_blob(host.store.load_engine_state_blob())


def _backtest(days, config=None, quotes=None):
    prices = pd.DataFrame([
        {
            "trade_date": day, "ts_code": code, "close": px, "close_adj": px,
            "open": px, "open_adj": px,
            "is_suspended": 0, "is_limit_up": 0, "is_limit_down": 0,
        }
        for day in days for code, px in zip(_CODES[:2], (10.0, 12.0), strict=True)
    ])
    dates = [pd.Timestamp(day) for day in days]
    stock_engine = create_backtest_engine_from_config(
        trading_config=TradingConfig(
            initial_capital=CAPITAL, top_n=2, rebalance_freq=5, min_buy_value_ratio=0.0,
        ),
        universe=_StaticUniverse(_CODES[:2]),
        signal=_make_det_signal(Signal, 2, {}, [(_CODES[0], 0.6), (_CODES[1], 0.4)]),
        features_by_date={day: pd.DataFrame({"ts_code": _CODES[:2]}) for day in days},
        stock_basic=pd.DataFrame(),
        data_storage=_FakeStorage(),
        cost_model=CostModel(*STOCK_COST),
        defensive_etf_config=config,
        etf_quotes=quotes,
    )
    return stock_engine, stock_engine.run(dates[0], dates[-1], dates, prices)


@pytest.mark.parametrize("config", [
    DefensiveEtfConfig(),
    DefensiveEtfConfig(enabled=True, targets=((ETF_CODES[0], 0.0),)),
])
def test_disabled_backtest_is_bit_identical(config) -> None:
    baseline, base_nav = _backtest(_CALENDAR_STRS)
    disabled, nav = _backtest(_CALENDAR_STRS, config)
    pd.testing.assert_frame_equal(nav, base_nav, check_exact=True)
    pd.testing.assert_frame_equal(disabled.get_trades(), baseline.get_trades(), check_exact=True)
    assert vars(disabled).keys() == vars(baseline).keys()
    assert state_to_blob(export_state(disabled)) == state_to_blob(export_state(baseline))
    assert COORDINATOR_ATTR not in vars(disabled)
    assert len(disabled.get_trades()) > 0


@pytest.mark.parametrize("section", [
    {"enabled": False},
    {"enabled": True, "stock_weight": 1.0, "etf_weights": {ETF_CODES[0]: 0.0}},
])
def test_disabled_paper_has_identical_files(a20_account, tmp_path, section) -> None:
    baseline = _paper(a20_account, None)
    alternate = tmp_path / "disabled"
    alternate.mkdir()
    (alternate / "config.yaml").write_bytes(
        (baseline.store.root_path / "config.yaml").read_bytes()
    )
    disabled = _paper((alternate, a20_account[1]), section)
    for day in (FIRST, SECOND, THIRD):
        baseline.run_t1(day)
        disabled.run_t1(day)
    assert DEFENSIVE_ETF_STATE_KEY not in _snapshot(disabled)
    paths = [
        "state/engine_state.bin", "state/account.json", "nav/nav.parquet",
        "trades/trades.parquet", f"instructions/{SECOND}.parquet",
    ]
    for relative in paths:
        assert (baseline.store.root_path / relative).read_bytes() == (
            disabled.store.root_path / relative
        ).read_bytes(), relative
    baseline_frames = sorted((baseline.store.root_path / "instructions").glob("*.parquet"))
    assert [path.name for path in baseline_frames] == sorted(
        path.name for path in (disabled.store.root_path / "instructions").glob("*.parquet")
    )
    for path in baseline_frames:
        assert path.read_bytes() == (disabled.store.instructions_path / path.name).read_bytes()


def test_etf_dividend_split_and_conservation_guard() -> None:
    code = ETF_CODES[0]
    book = DefensiveEtfBook(50_000, [code])
    fill = book.buy_etf(FIRST, code, 10.0, 40_001, adj_factor=1.0)
    assert fill["shares"] > 0
    old_shares = book.shares_of(code)
    old_value = book.total_value({code: 10.0})
    quotes = {code: pd.DataFrame(
        {"close": [10.0, 9.0, 4.5], "pre_close": [10.0, 9.0, 4.5],
         "adj_factor": [1.0, 10.0 / 9.0, 20.0 / 9.0]},
        index=[FIRST, SECOND, THIRD],
    )}
    assert book.apply_corporate_actions(SECOND, FIRST, quotes) == old_shares
    assert book.shares_of(code) == old_shares
    assert book.total_value({code: 9.0}) == pytest.approx(old_value, abs=1e-4, rel=0)
    assert book.apply_corporate_actions(THIRD, SECOND, quotes) == 0.0
    assert book.shares_of(code) == 2 * old_shares
    assert book.lots[code]["buy_trade_price"] == 5.0
    assert book.total_value({code: 4.5}) == pytest.approx(old_value, abs=1e-4, rel=0)
    assert [event["kind"] for event in book.corporate_events] == ["cash_dividend", "split"]
    quotes[code].loc[THIRD, "pre_close"] = 11.0
    with pytest.raises(AssertionError, match="ETF 除权守恒失败"):
        book.apply_corporate_actions(THIRD, SECOND, quotes)
    assert calc_etf_fee(0.0) == (0.0, 0.0, 0.0)


def test_first_t0_and_open_fills_agree_across_projections(a20_account, monkeypatch) -> None:
    host = _paper(a20_account)
    ensured = []
    monkeypatch.setattr(entrypoints, "ensure_value_day", lambda *a, **kw: ensured.append((a, kw)))
    entrypoints.run_v2_day(FIRST, paper_root=host.store.root_path, data_root=str(a20_account[1]))
    assert ensured == [((host.panel_store.root, FIRST), {"etf_codes": ETF_CODES})]
    assert host.engine_kwargs["initial_capital"] == 800_000.0
    assert host.store.load_account()["cash"] == CAPITAL
    assert host.store.load_account()["positions"] == {}
    nav = host.store.load_all_nav().iloc[0]
    assert nav.total_value == CAPITAL and nav.nav == 1.0
    instructions = host.store.load_instructions_frame(SECOND)
    defensive = instructions[instructions.ts_code.isin(ETF_CODES)]
    stock = instructions[~instructions.ts_code.isin(ETF_CODES)]
    assert defensive.ts_code.tolist() == list(ETF_CODES)
    assert set(defensive.price_type) == {"open"}
    assert not stock.empty and set(stock.price_type) == {"close"}
    signals = _snapshot(host)["fields"]["pending_signals"]
    fixed = signals[pd.Timestamp(FIRST)]["instruction_shares"]
    assert set(fixed) == set(stock.ts_code) and set(fixed).isdisjoint(ETF_CODES)
    assert _snapshot(host)[DEFENSIVE_ETF_STATE_KEY]["initial_signal_armed"]
    first_blob = host.store.load_engine_state_blob()
    (host.store.instructions_path / f"{SECOND}.parquet").unlink()
    orders = host.run_t0(FIRST)
    assert set(ETF_CODES).issubset({order.ts_code.value for order in orders})
    assert host.store.load_engine_state_blob() == first_blob
    pd.testing.assert_frame_equal(
        instructions, host.store.load_instructions_frame(SECOND), check_exact=True
    )

    host.run_t1(SECOND)
    receipt = host.store.load_run_record("t1", SECOND)
    trades = host.store.load_all_trades()
    defensive = trades[trades.ts_code.isin(ETF_CODES)]
    assert dict(zip(defensive.ts_code, defensive.price, strict=True)) == {
        ETF_CODES[0]: 104.95, ETF_CODES[1]: 5.95,
    }
    assert set(defensive.stamp_tax) == {0.0} and (defensive.shares % 100 == 0).all()
    stock_trades = trades[~trades.ts_code.isin(ETF_CODES)]
    assert not stock_trades.empty
    assert all(
        row.price == receipt["mark_prices"][row.ts_code] for row in stock_trades.itertuples()
    )
    account = entrypoints.load_v2_account_state(host.store)
    pv = _snapshot(host)[DEFENSIVE_ETF_STATE_KEY]["joint_portfolio_values"][-1]
    expected = pv["portfolio_value"]
    marked = account.get_total_value(receipt["mark_prices"])
    assert marked == pytest.approx(expected, abs=1e-6, rel=0)
    assert receipt["nav"] == host.store.load_all_nav().iloc[-1].total_value == expected
    assert host.store.check_consistency(auto_repair=False) == "ok"
    assert entrypoints.format_v2_positions(SECOND, store=host.store, data_root=a20_account[1])
    assert entrypoints.load_display_nav(host.store, host.store.root_path, None) is not None


def _rebalance_fixture(tmp_path, days, stock_cash):
    _etf_rows(tmp_path, days)
    quotes = load_etf_quotes(tmp_path, ETF_CODES)
    coord = DefensiveEtfCoordinator(ENABLED, CAPITAL, quotes)
    coord.initial_signal_armed = coord.initial_build_done = True
    coord.last_processed_date = days[0]
    book = coord.book
    for code in ETF_CODES:
        px = float(quotes[code].loc[days[0], "open"])
        book.buy_etf(days[0], code, px, 100_000.0)
    stock = _CODES[0]
    stock_engine = SimpleNamespace(
        current_capital=stock_cash,
        positions={stock: {"shares": 100, "buy_trade_price": 10.0}},
        pending_signals={pd.Timestamp(days[1]): {
            "signals": {stock: 1.0}, "instruction_shares": {stock: 900_000},
        }},
        pending_condition_sells={stock: {"sell_type": "holding_period"}},
        cost_model=CostModel(*STOCK_COST),
        _get_trade_price_open=lambda d, c: 10.0,
        _get_trade_price=lambda d, c: 10.0,
    )
    return coord, stock_engine


@pytest.mark.parametrize(("days", "stock_cash", "direction"), [
    (("20251231", "20260105", "20260106"), 1_300_000.0, "stock_to_etf"),
    (("20260630", "20260701", "20260702"), 250_000.0, "etf_to_stock"),
    (("20260630", "20260701", "20260702"), 799_000.0, "deadband_skip"),
])
def test_semiannual_gate_transfers_and_fixed_shares(tmp_path, days, stock_cash, direction) -> None:
    coord, stock_engine = _rebalance_fixture(tmp_path, days, stock_cash)
    stock = _CODES[0]
    calendar = list(map(pd.Timestamp, days))
    indexes = {date: i for i, date in enumerate(calendar)}
    coord.on_day_start(calendar[1], calendar, indexes)
    coord.on_before_stock_buys(stock_engine, calendar[1], [])
    assert coord.rebalance_pending and stock_engine.positions[stock]["shares"] == 100
    assert coord.day_trades == [] and stock_engine.current_capital == stock_cash
    before_plan = deepcopy(stock_engine.pending_signals)
    before_state = coord.export_state_dict()
    delta, rows = coord.preview_t0_plan(stock_engine, days[1], calendar[1], {stock: 10.0})
    assert coord.export_state_dict() == before_state
    assert stock_engine.pending_signals == before_plan
    assert bool(rows) == (direction != "deadband_skip")
    assert (delta == 0.0) == (direction == "deadband_skip")

    cost = stock_engine.cost_model.calculate_sell_cost(1000.0)
    stock_engine.current_capital += 1000.0 - cost
    del stock_engine.positions[stock]
    coord.on_day_end(calendar[1], stock_cash=stock_cash, stock_portfolio_value=stock_cash + 1000)
    coord.on_day_start(calendar[2], calendar, indexes)
    coord.on_before_stock_buys(
        stock_engine, calendar[2], [{"sell_type": "holding_period", "amount": 1000.0, "cost": cost}]
    )
    transfer = coord.day_transfer
    assert transfer["direction"] == direction and not coord.rebalance_pending
    assert transfer["transfer_in_stock"] == -transfer["transfer_in_etf"]
    fixed = stock_engine.pending_signals[calendar[1]].get("instruction_shares")
    if direction == "stock_to_etf":
        assert transfer["transfer_in_stock"] < 0 and fixed is None
        assert any(fill["action"] == "buy" for fill in coord.day_trades)
        assert stock_engine.current_capital >= ENABLED.stock_cash_buffer
    elif direction == "etf_to_stock":
        assert transfer["transfer_in_stock"] > 0 and fixed is None
        assert any(fill["action"] == "sell" for fill in coord.day_trades)
        assert all(fill["stamp_tax"] == 0.0 for fill in coord.day_trades)
    else:
        assert transfer["transfer_in_stock"] == 0.0 and fixed == {stock: 900_000}
        assert not coord.day_trades


def test_etf_readiness_blocks_without_authority(a20_account) -> None:
    host = _paper(a20_account, missing=(ETF_CODES[0], FIRST))
    host.run_t1(FIRST)
    assert host.last_day_result.t0_status == "not_ready"
    assert not host.last_day_result.driven and not host.generation_details
    assert (host.store.runs_path / f"gap_{FIRST}.json").is_file()
    assert host.store.load_engine_state_blob() is None


def test_stock_to_etf_transfer_keeps_cash_buffer(tmp_path) -> None:
    days = ("20260630", "20260701")
    coord, stock_engine = _rebalance_fixture(tmp_path, days, stock_cash=150.0)
    date = pd.Timestamp(days[1])
    stock_engine.positions[_CODES[0]]["shares"] = 130_000
    calendar = list(map(pd.Timestamp, days))
    coord.on_day_start(date, calendar, {day: i for i, day in enumerate(calendar)})
    coord.on_before_stock_buys(
        stock_engine, date, [{"sell_type": "holding_period", "amount": 160.0, "cost": 10.0}]
    )
    assert coord.day_transfer["direction"] == "stock_to_etf"
    assert coord.today_transfer_in_stock == -50.0
    assert stock_engine.current_capital == ENABLED.stock_cash_buffer
    assert stock_engine.positions[_CODES[0]]["shares"] == 130_000


def _drive_with_residual_order(a20_account):
    host = _paper(a20_account)
    host.run_t1(FIRST)
    stock_path = a20_account[1] / "clean" / "daily" / "2026-07-07.parquet"
    prices = pd.read_parquet(stock_path)
    prices["is_limit_up"] = 1
    prices.to_parquet(stock_path, index=False)
    host.run_t1(SECOND)
    assert host.store.load_instructions_frame(THIRD) is not None
    return host


def test_idempotent_reentry_and_fill_validation(a20_account) -> None:
    host = _drive_with_residual_order(a20_account)
    before = host.store.load_engine_state_blob()
    nav, trades = host.store.load_all_nav(), host.store.load_all_trades()
    result = host.last_day_result
    host.run_t1(SECOND, fills=result.fills)
    result2 = host.last_day_result
    assert not result2.driven and result2.nav == result.nav and result2.orders == result.orders
    assert set(trades.ts_code) == set(ETF_CODES)
    host.run_t0(SECOND)
    assert host.store.load_engine_state_blob() == before
    pd.testing.assert_frame_equal(nav, host.store.load_all_nav(), check_exact=True)
    pd.testing.assert_frame_equal(trades, host.store.load_all_trades(), check_exact=True)


@pytest.mark.parametrize("missing", ["account", "nav", "trades", "instructions", "run"])
def test_recovers_each_half_commit_projection(a20_account, missing) -> None:
    host = _drive_with_residual_order(a20_account)
    store = host.store
    raw = store.load_engine_state_blob()
    account, nav, trades = store.load_account(), store.load_all_nav(), store.load_all_trades()
    instructions = store.load_instructions_frame(THIRD)
    receipt = store.load_run_record("t1", SECOND)
    if missing == "account":
        (store.state_path / "account.json").unlink()
    elif missing == "nav":
        store.rewrite_day_nav(SECOND, None)
    elif missing == "trades":
        store.rewrite_day_trades(SECOND, [])
    elif missing == "instructions":
        (store.instructions_path / f"{THIRD}.parquet").unlink()
    else:
        (store.runs_path / f"t1_{SECOND}.json").unlink()
    fresh_host = factory.create_paper_host(store=store, data_root=str(a20_account[1]))
    fresh_host.run_t1(SECOND)
    assert store.load_engine_state_blob() == raw and store.load_account() == account
    assert fresh_host.last_day_result.driven is False
    assert store.check_consistency(auto_repair=False) == "ok"
    pd.testing.assert_frame_equal(nav, store.load_all_nav(), check_exact=True)
    pd.testing.assert_frame_equal(trades, store.load_all_trades(), check_exact=True)
    pd.testing.assert_frame_equal(
        instructions, store.load_instructions_frame(THIRD), check_exact=True
    )
    recovered = store.load_run_record("t1", SECOND)
    assert recovered == receipt


def test_enabled_backtest_cross_month_joint_nav(tmp_path) -> None:
    days = pd.bdate_range("2026-06-25", periods=12).strftime("%Y%m%d").tolist()
    _etf_rows(tmp_path, days)
    stock_engine, nav = _backtest(days, ENABLED, load_etf_quotes(tmp_path, ETF_CODES))
    coordinator = getattr(stock_engine, COORDINATOR_ATTR)
    assert stock_engine.initial_capital == 800_000.0
    assert nav.iloc[0]["portfolio_value"] == CAPITAL and nav.iloc[0]["nav"] == 1.0
    assert (nav["nav"] == nav["portfolio_value"] / CAPITAL).all()
    assert (nav[["stock_cash", "etf_cash"]] >= 0.0).all().all()
    assert nav["date"].tolist() == [pd.Timestamp(day) for day in days]
    assert coordinator.book.lots
    assert all(p["shares"] % 100 == 0 for p in coordinator.book.lots.values())
    assert not stock_engine.get_trades().empty
    assert all(p["shares"] % 100 == 0 for p in stock_engine.positions.values())


def test_configuration_switch_requires_reset_or_migration(a20_account) -> None:
    host = _paper(a20_account, None)
    host.run_t1(FIRST)
    before = host.store.load_engine_state_blob()
    enabled = _paper(a20_account)
    with pytest.raises(PaperHostError, match="纯股票单桶历史"):
        enabled.run_t1(SECOND)
    assert host.store.load_engine_state_blob() == before


def test_double_bucket_adjustments_and_reset_t0(a20_account) -> None:
    host = _paper(a20_account)
    host.run_t1(FIRST)
    host.run_t1(SECOND)
    store = host.store
    before = _snapshot(host)[DEFENSIVE_ETF_STATE_KEY]
    after_cash = adjust_v2_account(
        store, command="cash", trade_date=SECOND, values={"set": 50_000.0}, host=host,
    )
    assert after_cash["cash"] == 50_000.0 + before["cash"]
    with pytest.raises(PaperHostError, match="整手份额"):
        adjust_v2_account(
            store, command="add-shares", trade_date=SECOND, host=host,
            values={"ts_code": ETF_CODES[1], "shares": 1, "price": 6.0},
        )
    adjust_v2_account(
        store, command="add-shares", trade_date=SECOND, host=host,
        values={"ts_code": ETF_CODES[1], "shares": 100, "price": 6.0},
    )
    after = _snapshot(host)[DEFENSIVE_ETF_STATE_KEY]
    assert after["cash"] == before["cash"] - 600.0
    assert after["lots"][ETF_CODES[1]]["shares"] == before["lots"][ETF_CODES[1]]["shares"] + 100
    assert store.check_consistency(auto_repair=False) == "ok"
    assert entrypoints.format_v2_positions(SECOND, store=store, data_root=a20_account[1])
    reset_v2_t0(store, trade_date=SECOND, data_root=str(a20_account[1]))
    assert not _snapshot(host)[DEFENSIVE_ETF_STATE_KEY]["pending_instruction_rows"]
    assert store.check_consistency(auto_repair=False) == "ok"
    disabled = _paper(a20_account, {"enabled": False})
    with pytest.raises(PaperHostError, match="禁止关闭 defensive_etf"):
        disabled.run_t1(SECOND)
