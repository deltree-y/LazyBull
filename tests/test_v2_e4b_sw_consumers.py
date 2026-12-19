"""收盘模型视图与盘前、收盘行业上限共用同一按日来源。"""

from types import SimpleNamespace

import pandas as pd
from pandas.testing import assert_frame_equal

from src.lazybull.data.sw_views import resolve_view
from src.lazybull.v2.core.execution.buy_execution import _industry_capacity_ok
from src.lazybull.v2.core.execution.run_loop import BacktestRunLoopMixin
from src.lazybull.v2.hosts.backtest.replay import _replay_industry_reader
from src.lazybull.v2.hosts.paper.host import PaperHost
from test_v2_e4b_sw_source import Client, make_root
from test_v2_e4b_sw_store import update
from tests.test_v2_p4_t1_engine_state import _make_engine, _wired_engine


def test_two_roots_reverse_dates_and_quote_order(tmp_path):
    one = tmp_path / "first"
    two = tmp_path / "second"
    make_root(one)
    make_root(two)
    update(one, Client())
    prior = resolve_view(one, "20261218")
    today = resolve_view(one, "20261221")
    other = resolve_view(two, "20261221")
    order = pd.Index(["300480.SZ", "302132.SZ", "920097.BJ"], name="ts_code")
    assert prior.groups(order).ind_code.iloc[0] == other.groups(order).ind_code.iloc[0]
    assert today.groups(order).ind_code.iloc[0] == "270108"
    assert_frame_equal(today.groups(order[::-1]), today.groups(order).iloc[::-1])
    assert_frame_equal(resolve_view(one, "20261218").groups(order), prior.groups(order))
    assert today.groups(order).industry_finance_state.tolist() == [
        "non_financial",
        "non_financial",
        "unresolved",
    ]


def test_same_phases_with_no_legacy_static_mapping(tmp_path, monkeypatch):
    make_root(tmp_path)
    update(tmp_path, Client())
    monkeypatch.setattr(
        "src.lazybull.v2.core.decision.industry_constraint.get_shenwan_level", lambda: "l3"
    )
    host = object.__new__(PaperHost)
    host.signal = SimpleNamespace(model_asof="20260201")
    host.engine_kwargs = {"max_per_industry": 1}
    host.panel_store = SimpleNamespace(root=tmp_path)
    phases = host._industry_phases("20261221")
    assert phases is not None
    assert phases[0].set_index("ts_code").loc["300480.SZ", "sw_l3"] == "电子器件"

    def legacy():
        raise AssertionError("读取了旧静态行业表")

    reader, backtest = _replay_industry_reader(tmp_path, ["20261221"], "value", 1, legacy)
    assert_frame_equal(reader(), phases[0], check_exact=True)
    before, close = backtest[pd.Timestamp("20261221")]
    assert host._industry_step_options(phases)["industries"] == (before, close)
    assert before["300480.SZ"] == "电子器件" and close["300480.SZ"] == "电子配件"
    assert "302132.SZ" not in before and close["302132.SZ"] == "电子器件"
    host.engine_kwargs["max_per_industry"] = None
    assert host._industry_phases("20261221") is None
    assert _replay_industry_reader(tmp_path, ["20261221"], "value", None, legacy) == (None, None)


def test_run_step_phase_switch_preserves_capacity_at_each_stage():
    date = pd.Timestamp("20261221")
    seen = []
    positions = {"600000.SH": {"shares": 100}}
    engine = SimpleNamespace(
        _trade_date_index={date: 0}, _signal_dates={}, _cycle_anchor_idx=-1, trades=[],
        positions=positions, max_per_industry=1, enable_pending_order=True,
        stop_loss_monitor=False, enable_position_completion=False, _run_total_days=1,
        _reset_daily_warning_items=lambda: None, _collect_deferred_log=lambda _: None,
        _calculate_portfolio_value=lambda *_: {}, _finalize_day=lambda *_: None,
        _try_early_rebalance=lambda idx, date, cycle, *args: cycle,
    )

    def read(phase):
        seen.append((phase, _industry_capacity_ok(engine, "300480.SZ")))

    def score(idx, stamp, cycle, *args):
        read("收盘信号")
        return cycle

    engine._process_pending_orders = lambda _: read("延迟阶段")
    engine._run_signal_day = score
    engine._run_daily_trade_executions = lambda *_: read("常规收盘执行")
    before = {"600000.SH": "电子配件", "300480.SZ": "电子器件"}
    close = {"600000.SH": "电子配件", "300480.SZ": "电子配件"}
    BacktestRunLoopMixin.run_step(engine, date, [date], pd.DataFrame(), industries=(before, close))
    assert seen == [("延迟阶段", True), ("收盘信号", False), ("常规收盘执行", False)]
    assert engine.positions is positions


def test_enabled_industry_replay_matches_restored_steps_with_delayed_buy():
    from src.lazybull.v2.core.accounting.engine_state import (
        export_state, restore_state, state_from_blob, state_to_blob,
    )
    from scripts.v2_p4.t05b_step_driver import _deep_equal

    dates, factory, prices = _make_engine(n_days=8)
    first = prices.ts_code.eq("A") & prices.trade_date.eq(dates[0].strftime("%Y%m%d"))
    prices.loc[first, "is_suspended"] = 1
    old = {"A": "甲组", "B": "甲组"}
    new = {"A": "乙组", "B": "甲组"}
    by_day = dict.fromkeys(dates, (new, new))
    by_day[dates[0]] = (old, old)
    by_day[dates[1]] = (old, new)

    def start():
        engine = _wired_engine(factory, dates, prices)
        engine.max_per_industry = 1
        engine.industry_mapping = old
        return engine

    def seed(engine):
        engine.pending_order_manager.add_order(
            stock="A", action="buy", current_date=dates[0], signal_date=dates[0],
            target_value=10_000.0, reason="合成跨日挂单",
        )

    continuous = start()
    seed(continuous)
    nav = continuous.run(dates[0], dates[-1], dates, prices, industry_by_day=by_day)

    stepped = start()
    seed(stepped)
    for day in dates:
        stepped.run_step(day, dates, prices, industries=by_day[day])
        snapshot = state_to_blob(export_state(stepped))
        stepped = start()
        restore_state(stepped, state_from_blob(snapshot))
    assert_frame_equal(continuous.get_trades(), stepped.get_trades(), check_exact=True)
    assert_frame_equal(nav, stepped._generate_nav_curve(), check_exact=True)
    difference = _deep_equal(
        state_to_blob(export_state(continuous)), state_to_blob(export_state(stepped))
    )
    assert difference is None, difference
    assert any(row["stock"] == "A" and row["date"] == dates[1] for row in continuous.trades)
