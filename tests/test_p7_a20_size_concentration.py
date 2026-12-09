"""A2.0 市值额度的金额边界、决策时间、现金归因和冻结门槛。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a20_size_concentration import DailySize, SizeBudget, book_amounts, buy_decision
from scripts.v2_p7.a20_size_concentration_audit import verify_buy_amounts
from scripts.v2_p7.a20_size_concentration_stats import cash_path, compound_attribution, verdict


def test_total_market_cap_units_and_missing(tmp_path: Path) -> None:
    row = pd.DataFrame(
        dict(
            ts_code=list("abcdefg"),
            trade_date="20240102",
            total_mv=[499999, 500000, 1999999, 2000000, np.nan, 0, np.inf],
        )
    )
    row.to_parquet(tmp_path / "2024-01-02.parquet")
    view = DailySize(tmp_path)
    bands = view.on("20240102")
    assert bands == {"a": False, "b": True, "c": True, "d": False}
    assert book_amounts(dict(a=50, b=80, c=20, e=12), bands) == (100, 12)
    assert "20240102" in view.pins


def test_whole_order_considers_fee_and_existing_unknown() -> None:
    assert buy_decision(True, 600, 100, 0, 1000) == "allow"
    assert buy_decision(True, 600, 100, 1, 1000) == "cap"
    assert buy_decision(True, 700, 1, 0, 1000) == "cap"
    assert buy_decision(False, 760, 100, 1, 1000) == "allow"
    assert buy_decision(None, 0, 50, 1, 1000) == "unknown"


def test_guard_uses_previous_market_cap_through_successive_fills() -> None:
    quote = {"held": True, "first": True, "second": True, "fallback": False}
    observed = []

    def sizes(day):
        observed.append(day)
        return quote

    engine = SimpleNamespace(positions={"held": 6000}, trades=[], current_capital=4000)
    engine._get_trade_price = lambda date, stock: 1.0
    engine._position_market_value = lambda date, stock: engine.positions[stock]
    engine._get_min_buy_value_threshold = lambda date: 0
    engine._calculate_portfolio_value = lambda date: engine.current_capital + sum(
        engine.positions.values()
    )
    engine.cost_model = SimpleNamespace(calculate_buy_cost=lambda amount: 5.0)

    def native_buy(date, stock, target_value, **kwargs):
        shares = int(target_value / 100) * 100
        engine.positions[stock] = shares
        engine.current_capital -= shares + 5
        engine.trades.append(dict(stock=stock, shares=shares, amount=float(shares), cost=5.0))

    engine._buy_stock_direct = native_buy
    guard = SizeBudget(engine, {"20240103": "20240102"}, SimpleNamespace(on=sizes))
    for stock in ("first", "second", "missing", "fallback"):
        engine._buy_stock_direct(pd.Timestamp("2024-01-03"), stock, 700, pd.Timestamp("2023-12-29"))
    assert [r["decision"] for r in guard.orders] == ["allow", "cap", "unknown", "allow"]
    assert [r["stock"] for r in engine.trades] == ["first", "fallback"]
    assert observed == ["20240102"] * 4


def balance(equity, stocks, fees):
    return pd.DataFrame(
        dict(trade_date=list("abcd"), total_value=equity, market_value=stocks, fees=fees)
    )


def test_cash_control_matches_starting_exposure_and_chains_components() -> None:
    base = balance([100, 99, 108, 103], [0, 90, 60, 55], [0, 1, 0, 1])
    capped = balance([100, 99, 103, 109], [0, 45, 82, 88], [0, 1, 0.5, 0.25])
    neutral = cash_path(base, base)
    np.testing.assert_allclose(neutral.total_value, base.total_value)
    cash = cash_path(base, capped)
    assert cash.total_value.iloc[2] == pytest.approx(103.5)
    np.testing.assert_allclose(
        cash.market_value / cash.total_value, capped.market_value / capped.total_value
    )
    parts = compound_attribution(cash.iloc[1:])
    assert sum(parts.values()) == pytest.approx((109 - 103) / 99)
    assert parts["stock_weight_contribution"] == pytest.approx(
        (cash.total_value.iloc[-1] - 103) / 99
    )
    invalid = capped.copy()
    invalid.loc[0, "market_value"] = 1.0
    with pytest.raises(ValueError, match="无法识别"):
        cash_path(base, invalid)


def test_gates_include_uncertainty_stress_and_worst_up_market() -> None:
    rows = pd.DataFrame(
        dict(
            window=["main", "stress", *map(str, range(2019, 2027))],
            mdd_narrow=0.03,
            mdd_narrow_p5=0.001,
            cagr_diff=-0.01,
            return_diff=0.02,
            return_mix=0.0001,
            sse_return=0.05,
        )
    )
    assert all(r["passed"] for r in verdict(rows))
    rows.loc[0, "mdd_narrow_p5"] = 0
    rows.loc[1, "return_mix"] = 0
    rows.loc[9, "return_diff"] = -0.081
    assert [r["measure"] for r in verdict(rows) if not r["passed"]] == [
        "main_mdd_lower90",
        "stress_over_cash",
        "rising_worst",
    ]


def test_independent_audit_reconstructs_fee_unknown_and_prior_day(tmp_path: Path) -> None:
    day, prior = "20240103", "20240102"
    book = tmp_path / "book"
    book.mkdir()
    for family, date, field, values in [
        ("raw/daily_basic", "2024-01-02", "total_mv", [500000, 700000, 2000000]),
        ("clean/daily", "2024-01-03", "close", [10, 10, 10]),
    ]:
        base = tmp_path / "data" / family
        base.mkdir(parents=True)
        pd.DataFrame({"ts_code": list("abc"), field: values}).to_parquet(base / f"{date}.parquet")
    holdings = {
        s: dict(shares=n, last_known_price=10) for s, n in (("a", 500), ("c", 100), ("u", 100))
    }
    state = [dict(trade_date=day, positions=holdings)]
    trade = [dict(date="2024-01-03", action="buy", stock="c", shares=100, amount=1000.0)]
    receipt = dict(
        stats=dict(fee_config=dict(commission_rate=0.0002, min_commission=5.0, slippage=0.0))
    )
    for name, data in (("states", state), ("trades", trade), ("receipt", receipt)):
        (book / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
    pd.DataFrame(dict(trade_date=[day], total_value=[9995.0])).to_parquet(
        book / "daily_nav.parquet"
    )
    attempts = pd.DataFrame(
        dict(
            day=day,
            classification_day=prior,
            stock=["b", "c"],
            shares=100,
            amount=1000.0,
            fee=5.0,
            existing=5000.0,
            unknown=1000.0,
            equity=10000.0,
            classified=[True, False],
            decision=["cap", "allow"],
        )
    )
    assert verify_buy_amounts(tmp_path, book, attempts, {day: prior})["rejected_cap"] == 1
    attempts.loc[0, "equity"] += 0.02
    with pytest.raises(AssertionError):
        verify_buy_amounts(tmp_path, book, attempts, {day: prior})
