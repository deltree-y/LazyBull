"""阶段 1C 展示、LCD 诊断与 E3 物理双桶等价性回归。"""

import sys
from datetime import datetime
from pathlib import Path
from types import MethodType, SimpleNamespace

import pandas as pd
import pytest
from dotenv import load_dotenv

from scripts import paper_trade
from scripts.v2_p7.e3_etf_physical_account import (
    FROZEN_ARMS,
    JointRebalanceCoordinator,
    PhysicalEtfBook,
    RebalanceAwareStockEngine,
)
from src.lazybull.common import config
from src.lazybull.common.smb_client import SMBFileReader
from src.lazybull.data import DataLoader, Storage
from src.lazybull.v2.common.cost import CostModel
from src.lazybull.v2.common.trading_config import TradingConfig
from src.lazybull.v2.core.accounting.defensive_etf_book import COORDINATOR_ATTR
from src.lazybull.v2.core.signal.base import Signal
from src.lazybull.v2.hosts.backtest.runtime import create_backtest_engine_from_config
from src.lazybull.v2.hosts.paper import entrypoints, factory, positions_mobile
from src.lazybull.v2.hosts.paper.config_adapter import DefensiveEtfConfig
from src.lazybull.v2.hosts.paper.instruction_format import format_instruction_frame_lines
from tests.test_respi_35lcd_disp import _load_module, isolated_lcd_runtime  # noqa: F401
from tests.test_v2_a20_host import account as _a20_account
from tests.test_v2_defensive_etf_engine_and_paper import (
    CAPITAL,
    ENABLED,
    ETF_CODES,
    FIRST,
    SECOND,
    STOCK_COST,
    THIRD,
    _etf_rows,
    _paper,
)
from tests.test_v2_p2a_t5_equivalence import _FakeStorage, _make_det_signal, _StaticUniverse


BOND, GOLD = ETF_CODES
STOCK = "000001.SZ"
a20_account = _a20_account


@pytest.mark.parametrize("enabled", [True, False])
def test_positions_published_and_later_session(a20_account, enabled, monkeypatch) -> None:
    host = _paper(a20_account) if enabled else _paper(a20_account, section={"enabled": False})
    root = a20_account[1]
    stock_path = root / "clean" / "daily" / f"{pd.Timestamp(THIRD):%Y-%m-%d}.parquet"
    stock_daily = pd.read_parquet(stock_path)
    stock_daily.assign(pre_close=stock_daily["close"]).to_parquet(stock_path, index=False)
    host.run_t1(FIRST)
    host.run_t1(SECOND)
    receipt = host.store.load_run_record("t1", SECOND)
    account = entrypoints.load_v2_account_state(host.store)
    published = entrypoints.format_v2_positions(SECOND, store=host.store, data_root=root)
    later = entrypoints.format_v2_positions(THIRD, store=host.store, data_root=root)

    assert f"总资产: {receipt['nav']:,.2f}" in published
    monkeypatch.setattr(positions_mobile, "_benchmark_return", lambda start, day: -0.02)
    mobile = entrypoints.format_v2_positions(SECOND, store=host.store, data_root=root, mobile=True)
    assert f"总资产 {receipt['nav']:,.0f} 元" in mobile
    assert f"账户 {receipt['nav'] / CAPITAL - 1:+.2%} · 中证A100 -2.00%" in mobile
    if enabled:
        path = root / "raw" / "fund_daily" / f"{THIRD[:4]}-12-31.parquet"
        funds = pd.read_parquet(path)
        funds.loc[funds.trade_date.eq(THIRD) & funds.ts_code.eq(BOND), "close"] = 107.0
        funds.loc[funds.trade_date.eq(THIRD) & funds.ts_code.eq(GOLD), "close"] = 0.0
        funds.loc[funds.trade_date.eq(THIRD) & funds.ts_code.eq(GOLD), "pre_close"] = 6.5
        funds.to_parquet(path, index=False)
        later = entrypoints.format_v2_positions(THIRD, store=host.store, data_root=root)
        stock_marks = {k: v for k, v in receipt["mark_prices"].items() if k not in ETF_CODES}
        expected = account.get_total_value({**stock_marks, BOND: 107.0, GOLD: 6.5})
        assert f"总资产: {expected:,.2f}" in later
        for text in (published, later):
            assert {BOND, GOLD, "十年国债ETF", "黄金ETF", "国债ETF"}.issubset(text.split())
        assert all(name in mobile for name in ("十年国债ETF", "黄金ETF"))
    else:
        monkeypatch.setattr(entrypoints, "load_etf_names", lambda root: {})
        path = root / "raw" / "fund_daily" / f"{THIRD[:4]}-12-31.parquet"
        path.unlink()
        assert entrypoints.format_v2_positions(
            SECOND, store=host.store, data_root=root,
        ) == published
        assert entrypoints.format_v2_positions(THIRD, store=host.store, data_root=root) == later


def test_instruction_table_uses_etf_name_close_limits_and_amount(tmp_path: Path) -> None:
    storage = Storage(root_path=str(tmp_path))
    _etf_rows(tmp_path, (FIRST, SECOND))
    orders = pd.DataFrame([
        {"ts_code": BOND, "action": "buy", "shares": 200, "target_weight": 0.1},
        {"ts_code": GOLD, "action": "sell", "shares": 500, "target_weight": 0.1},
    ])
    lines = format_instruction_frame_lines(
        SECOND, orders, t0_date=FIRST, loader=DataLoader(storage=storage, verbose=False),
    )
    bond_line = next(line for line in lines if "十年国债ETF" in line)
    gold_line = next(line for line in lines if "黄金ETF" in line)
    assert {"105.00", "115.50", "21,000"}.issubset(bond_line.split())
    assert {"6.00", "5.40", "3,000"}.issubset(gold_line.split())
    assert not any("缺 T0 收盘价" in line for line in lines)


def test_model_overview_etf_switch() -> None:
    host = SimpleNamespace(
        resolved_model_versions={"value_sleeve_version": "A2.0"},
        signal=SimpleNamespace(
            model_version=4, model_asof="20261031", feature_columns=["ret_1"], model_sha256="abc",
        ),
        defensive_etf_config=DefensiveEtfConfig(),
    )
    baseline = (
        "当前模型 A2.0 / maintenance / full，版本 4\n"
        "训练截止日 20261031，1 个输入列\n"
        "集成种子 42、61、82，前 20 名，半 Kelly，两批调仓\n"
        "模型 SHA-256 abc"
    )
    assert factory.format_host_model_info(host) == baseline
    host.defensive_etf_config = ENABLED
    assert factory.format_host_model_info(host) == (
        f"{baseline}\n防御双桶: 80% 股票 + 10% {BOND} + 10% {GOLD}"
        "（1/7月自然现金流再平衡，死区 1%）"
    )
    host.defensive_etf_config = DefensiveEtfConfig(
        enabled=True, stock_weight=0.85, targets=((BOND, 0.075), (GOLD, 0.075)),
        rebalance_months=(),
    )
    assert f"7.5% {BOND} + 7.5% {GOLD}（纯漂移不调仓" in factory.format_host_model_info(host)


def test_real_uses_grouped_capital_and_fallback_for_unquoted_holdings(a20_account, monkeypatch):
    host = _paper(a20_account)
    host.run_t1(FIRST)
    host.run_t1(SECOND)
    account = entrypoints.load_v2_account_state(host.store)
    marks = host.store.load_run_record("t1", SECOND)["mark_prices"]
    stock = next(code for code in account.positions if code not in ETF_CODES)
    quotes = pd.DataFrame({"TS_CODE": [stock], "PRICE": [25.0]})
    client = SimpleNamespace(get_realtime_quote=lambda codes: quotes)
    monkeypatch.setattr("src.lazybull.data.tushare_client.TushareClient", lambda **kw: client)
    calls = []
    monkeypatch.setattr(
        paper_trade, "build_realtime_portfolio_summary_from_quotes", lambda **kw: calls.append(kw),
    )
    paper_trade._run_real_v2()
    assert calls[0]["initial_capital"] == CAPITAL
    prices = calls[0]["rt_df"].set_index("TS_CODE")["PRICE"]
    assert prices[stock] == 25.0
    assert {code: prices[code] for code in ETF_CODES} == {code: marks[code] for code in ETF_CODES}


def test_display_nav_rejects_tampered_grouped_a20_projection(a20_account) -> None:
    host = _paper(a20_account)
    host.run_t1(FIRST)
    host.run_t1(SECOND)
    store = host.store
    assert store.load_config()["extra"]["value_sleeve_version"] == "A2.0"
    nav = entrypoints.load_display_nav(store, store.root_path, None)
    nav.loc[nav.index[-1], "total_value"] += 1.0
    nav.to_parquet(store.nav_path / "nav.parquet", index=False)
    with pytest.raises(ValueError, match="净值投影与当日发布金额不符"):
        entrypoints.load_display_nav(store, store.root_path, None)


def test_config_resolves_root_dotenv_from_unrelated_cwd(tmp_path, monkeypatch) -> None:
    root = tmp_path / "project"
    root.mkdir()
    other = tmp_path / "service"
    other.mkdir()
    (root / ".env").write_text(
        "STAGE1C_TEST_SMB_USER=test-user\nSTAGE1C_TEST_TOKEN=file-value\n", encoding="utf-8",
    )
    monkeypatch.setattr(config, "__file__", str(root / "src/lazybull/common/config.py"))
    monkeypatch.setattr(
        config, "load_dotenv", lambda **kw: load_dotenv(dotenv_path=other / ".env", **kw)
        if "dotenv_path" not in kw else load_dotenv(**kw),
    )
    monkeypatch.setenv("STAGE1C_TEST_SMB_USER", "temporary-placeholder")
    monkeypatch.delenv("STAGE1C_TEST_SMB_USER")
    monkeypatch.setenv("STAGE1C_TEST_TOKEN", "service-value")
    monkeypatch.chdir(other)
    settings = config.Config()
    assert settings.get_env("STAGE1C_TEST_SMB_USER") == "test-user"
    assert settings.get_env("STAGE1C_TEST_TOKEN") == "service-value"


def _lcd_receipt(day: str, **additional: object) -> dict:
    return {
        "engine": "v2", "run_kind": "t1", "value_sleeve_version": "A2.0",
        "a20_model_asof": "20261031", "trade_date": day, **additional,
    }


def test_lcd_smb_authentication_fresh_account_and_cache_retry(
    tmp_path, monkeypatch, isolated_lcd_runtime,  # noqa: F811
) -> None:
    lcd = _load_module()
    monkeypatch.setattr(lcd, "_calc_rebalance_status", lambda: (None, None))
    monkeypatch.setattr(lcd, "_build_intraday_chart", lambda *args: None)
    reader = SMBFileReader("nas.test", "paper")
    monkeypatch.setattr(lcd, "_smb_reader", reader)

    def denied(relative: str) -> bytes:
        raise ConnectionError("SMB 认证失败 user=guest")

    monkeypatch.setattr(reader, "_read_file_raw", denied)
    assert lcd._fetch_realtime_holdings_snapshot() is None
    assert lcd.get_last_holdings_diag_hint() == "SMB认证失败(检查.env凭证)"
    state = lcd.DisplayState()
    lcd._refresh_display_state(state, refresh_realtime=True)
    assert state.status_hint == "SMB认证失败(检查.env凭证)"

    def missing_account(relative: str) -> bytes:
        if relative == "config.yaml":
            return (
                b"extra:\n  value_sleeve_version: A2.0\n"
                b"paper_trade:\n  initial_capital: 1000000\n"
            )
        raise FileNotFoundError(relative)

    monkeypatch.setattr(reader, "_read_file_raw", missing_account)
    previous = {"positions": {}, "cash": CAPITAL, "initial_capital": CAPITAL}
    lcd._set_cached_holdings_snapshot(previous)
    assert lcd._fetch_realtime_holdings_snapshot() is None
    assert lcd.get_last_holdings_diag_hint() == "A2.0待首日交易发布"
    assert lcd._get_cached_holdings_snapshot()["cash"] == CAPITAL

    cache_clears = []
    reads = []
    clear_cache = reader.clear_cache

    def flush() -> None:
        cache_clears.append(True)
        clear_cache()

    def published(relative: str) -> bytes:
        reads.append(relative)
        if relative == f"runs/t1_{SECOND}.json" and cache_clears:
            return lcd.json.dumps(_lcd_receipt(SECOND)).encode("utf-8")
        raise FileNotFoundError(relative)

    monkeypatch.setattr(reader, "clear_cache", flush)
    monkeypatch.setattr(reader, "_read_file_raw", published)
    assert lcd.load_published_day_with_cache_retry(tmp_path, reader, SECOND, {}) == (
        _lcd_receipt(SECOND)
    )
    assert cache_clears == [True]
    assert reads == [f"runs/t1_{SECOND}.json", f"runs/t0_{SECOND}.json", f"runs/t1_{SECOND}.json"]
    with pytest.raises(ValueError, match="尚未发布"):
        lcd.load_published_day_with_cache_retry(tmp_path, reader, THIRD, {})
    assert lcd.get_last_holdings_diag_hint() == f"等待运行记录发布({THIRD})"


def _mock_lcd_daily(lcd, monkeypatch, client, *, day: str) -> None:
    monkeypatch.setattr("src.lazybull.data.tushare_client.TushareClient", lambda **kw: client)
    monkeypatch.setattr(lcd, "_daily_index_changes", lambda *args: {})
    monkeypatch.setattr(lcd, "_is_realtime_quote_window", lambda now: False)
    monkeypatch.setattr(lcd, "_should_prefer_daily_holdings_snapshot", lambda now: True)
    monkeypatch.setattr(lcd, "_get_target_cycle_data_date", lambda *args, **kw: day)


def test_lcd_published_marks_used_before_market_wide_spot_fallback(
    monkeypatch, isolated_lcd_runtime,  # noqa: F811
) -> None:
    lcd = _load_module()
    positions = {BOND: SimpleNamespace(shares=100, buy_price=100.0)}
    published = _lcd_receipt(SECOND, mark_prices={BOND: 105.0}, nav=11_000.0)
    snapshot = {
        "positions": positions, "cash": 500.0, "initial_capital": 10_500.0,
        "a20_model_asof": "20261031", "published_account_day": published,
    }
    monkeypatch.setattr(lcd, "_load_published_holdings", lambda: snapshot)
    client = SimpleNamespace(get_daily=lambda **kw: pd.DataFrame(), query=lambda *a, **kw: None)
    _mock_lcd_daily(lcd, monkeypatch, client, day=THIRD)

    def reject_spot(*args: object) -> None:
        pytest.fail("盘后已有完整发布估值，不应调用实时全市场接口")

    monkeypatch.setattr(lcd, "_fetch_realtime_quotes_efinance", reject_spot)
    monkeypatch.setattr(lcd, "_fetch_realtime_quotes_akshare", reject_spot)
    result = lcd._fetch_realtime_holdings_snapshot()
    assert result["quote_source"] == "D" and result["current_date"] == SECOND
    assert result["quotes"].iloc[0][["PRICE", "PRE_CLOSE", "TIME"]].tolist() == [
        105.0, 105.0, "15:00:00",
    ]
    assert lcd._build_realtime_portfolio_summary(result)["total_assets"] == published["nav"]
    published["nav"] += 1.0
    with pytest.raises(ValueError, match="发布金额不符"):
        lcd._build_realtime_portfolio_summary(result)


def test_lcd_etf_normalization_rankings_industry_and_quotes(
    monkeypatch, isolated_lcd_runtime,  # noqa: F811
) -> None:
    lcd = _load_module()
    codes = (BOND, GOLD, "159934.SZ", "600000.SH", STOCK, "920001.BJ")
    assert [lcd.infer_cn_ts_code(code[:6]) for code in codes] == list(codes)
    assert lcd._normalize_ts_code_key("invalid") == ""
    industry_levels = {STOCK: ("银行", "银行Ⅱ", "城商行")}
    monkeypatch.setattr(lcd, "_get_shenwan_levels_mapping", lambda: industry_levels)
    positions = {
        code: SimpleNamespace(shares=100, buy_price=price)
        for code, price in zip((STOCK, BOND, GOLD), (10.0, 100.0, 6.0))
    }
    stock_daily = pd.DataFrame({"ts_code": [STOCK], "close": [10.1], "pre_close": [10.0]})
    fund_daily = pd.DataFrame({
        "ts_code": [BOND, GOLD], "close": [105.0, 6.2], "pre_close": [100, 6],
    })
    queries = []

    def query(api: str, **kwargs: object) -> pd.DataFrame:
        queries.append((api, kwargs))
        return fund_daily

    _mock_lcd_daily(
        lcd, monkeypatch, SimpleNamespace(get_daily=lambda **kw: stock_daily, query=query),
        day=SECOND,
    )
    snapshot = lcd._build_post_close_daily_snapshot({"positions": positions}, datetime(2026, 7, 7))
    assert queries == [("fund_daily", {"trade_date": SECOND})]
    assert snapshot["quotes"].set_index("TS_CODE")["PRICE"].to_dict() == {
        STOCK: 10.1, BOND: 105.0, GOLD: 6.2,
    }
    ranks = {row["code"]: row["name"] for row in lcd._build_stock_rankings(snapshot)}
    assert (ranks["511260"], ranks["518880"]) == ("十年国债ETF", "黄金ETF")
    panel = lcd._build_industry_panel(snapshot)
    assert {row["industry"] for row in panel["industries"]} == {"防御ETF", "银行"}
    assert [panel[f"l{level}_industry_count"] for level in (1, 2, 3)] == [1, 1, 1]

    monkeypatch.setitem(sys.modules, "akshare", SimpleNamespace(
        stock_zh_a_spot=lambda: pd.DataFrame({"代码": ["000001"], "最新价": [10.1]}),
        fund_etf_spot_em=lambda: pd.DataFrame({"代码": ["511260", "518880"], "最新价": [105.0, 6.2]}),
    ))
    live = lcd._fetch_realtime_quotes_akshare(list(positions))
    assert set(live["TS_CODE"]) == set(positions)
    ef = SimpleNamespace(stock=SimpleNamespace(get_latest_quote=lambda codes: pd.DataFrame({
        "代码": ["511260", "518880"], "最新价": [105.0, 6.2],
    })))
    monkeypatch.setitem(sys.modules, "efinance", ef)
    monkeypatch.setattr(lcd, "_configure_efinance_session", lambda: None)
    assert set(lcd._fetch_realtime_quotes_efinance(list(ETF_CODES))["TS_CODE"]) == set(ETF_CODES)


def _parity_market() -> tuple[list[str], pd.DataFrame, dict[str, pd.DataFrame]]:
    days = [
        "20251225", "20251226", "20251229", "20251230", "20251231", "20260105",
        "20260106", "20260629", "20260630", "20260701", "20260702", "20260703", "20260706",
        "20261229", "20261230", "20261231", "20270104", "20270105",
    ]
    stock_prices = [10.0] * 5 + [20.0] * 4 + [8.0] * (len(days) - 9)
    stock = pd.DataFrame({
        "trade_date": days, "ts_code": STOCK, "open": stock_prices, "close": stock_prices,
        "open_adj": stock_prices, "close_adj": stock_prices, "is_suspended": 0,
        "is_limit_up": 0, "is_limit_down": 0,
    })
    bond = [100.0] * 2 + [98.0] * (len(days) - 2)
    gold = [6.0] * 3 + [3.0] * (len(days) - 3)
    funds = {
        BOND: pd.DataFrame({"open": bond, "close": bond, "pre_close": bond,
                            "adj_factor": [1.0] * 2 + [100 / 98] * (len(days) - 2)}, index=days),
        GOLD: pd.DataFrame({"open": gold, "close": gold, "pre_close": gold,
                            "adj_factor": [1.0] * 3 + [2.0] * (len(days) - 3)}, index=days),
    }
    return days, stock, funds


def _parity_stock_engine(days, capital, **etf_kwargs):
    return create_backtest_engine_from_config(
        trading_config=TradingConfig(
            initial_capital=capital, top_n=1, rebalance_freq=4, min_buy_value_ratio=0.0,
        ),
        universe=_StaticUniverse([STOCK]),
        signal=_make_det_signal(Signal, 1, {}, [(STOCK, 1.0)]),
        features_by_date={day: pd.DataFrame({"ts_code": [STOCK]}) for day in days},
        stock_basic=pd.DataFrame(), data_storage=_FakeStorage(), cost_model=CostModel(*STOCK_COST),
        **etf_kwargs,
    )


def test_production_and_e3_physical_books_match_each_day() -> None:
    days, stock, funds = _parity_market()
    calendar = list(map(pd.Timestamp, days))
    production = _parity_stock_engine(days, CAPITAL, defensive_etf_config=ENABLED, etf_quotes=funds)
    coord = getattr(production, COORDINATOR_ATTR)
    production_shares = {}
    production_day_end = coord.on_day_end

    def record_production_day(date: pd.Timestamp, **values: float) -> dict:
        production_shares[date] = {code: coord.book.shares_of(code) for code in ETF_CODES}
        return production_day_end(date, **values)

    coord.on_day_end = record_production_day
    production_nav = production.run(calendar[0], calendar[-1], calendar, stock).set_index("date")

    arm = next(arm for arm in FROZEN_ARMS if arm.arm_id == "PHYS_80_10Y10_AU10_REB")
    book = PhysicalEtfBook(CAPITAL - CAPITAL * arm.w_a, ETF_CODES)
    reference_coord = JointRebalanceCoordinator(arm, book, funds, days[1])
    reference = _parity_stock_engine(days, CAPITAL * arm.w_a)
    reference.rebalance_hook = reference_coord.on_before_stock_buys
    reference._run_daily_trade_executions = MethodType(
        RebalanceAwareStockEngine._run_daily_trade_executions, reference,
    )
    reference_step = reference.run_step
    seen = []

    def reference_run_step(date, dates, prices) -> None:
        day = date.strftime("%Y%m%d")
        reference_coord.on_day_start(day, seen[-1] if seen else None)
        reference_step(date, dates, prices)
        seen.append(day)
        stock_value = reference.portfolio_values[-1]["portfolio_value"]
        total = stock_value + book.total_value(reference_coord.prices(day, "close"))
        actual = production_nav.loc[date]
        for field, expected in {
            "stock_cash": reference.current_capital, "etf_cash": book.cash,
            "transfer_in_stock": reference_coord.today_transfer_in_stock,
            "portfolio_value": total, "nav": total / CAPITAL,
        }.items():
            assert abs(actual[field] - expected) < 1e-9, (day, field, actual[field], expected)
        for code in ETF_CODES:
            assert abs(production_shares[date][code] - book.shares[code]) < 1e-9, (day, code)

    reference.run_step = reference_run_step
    reference.run(calendar[0], calendar[-1], calendar, stock)
    assert seen == days
    assert production_nav.iloc[0]["nav"] == 1.0
    assert [event["kind"] for event in book.corporate_events] == ["cash_dividend", "split"]
    assert [event["kind"] for event in coord.book.corporate_events] == ["cash_dividend", "split"]
    expected_transfers = [
        ("20260106", "stock_to_etf"), ("20260703", "etf_to_stock"), ("20270104", "deadband_skip"),
    ]
    for transfers in (coord.transfers_log, reference_coord.transfers_log):
        assert [(row["trade_date"], row["direction"]) for row in transfers] == expected_transfers
