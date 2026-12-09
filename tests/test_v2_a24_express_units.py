"""A2.4 量纲、可见日、双口径配对和冻结门槛的合成回归。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a20_earnings_lookup import EventLookup
from scripts.v2_p7.a24_inputs import CHANGED, Values, growth, replace_inputs
from scripts.v2_p7.a24_metrics import (
    decide,
    matched_cash,
    metrics,
    paired_intervals,
    rank_days,
    trades_in,
)


def test_growth_keeps_sign_and_missing():
    left = pd.Series([120.0, -50.0, 20.0, 1.0, 1.0, 1e12, np.nan, np.inf, 1.0])
    right = pd.Series([100.0, -100.0, -20.0, 0.0, 1e-6, 1.0, 10.0, 3.0, np.inf])
    actual = growth(left, right)
    np.testing.assert_allclose(
        actual,
        [20.0, 50.0, 200.0, np.nan, np.nan, (1e12 - 1) * 100, np.nan, np.nan, np.nan],
        equal_nan=True,
    )


def source_values():
    events = pd.DataFrame(
        {
            "ts_code": ["A", "A", "A", "A"],
            "period": [20231231, 20231231, 20240331, 20231231],
            "pub": [20240301, 20240315, 20240420, 20240503],
            "express_profit_yoy": [100.0, 150.0, 200.0, 999.0],
            "express_surprise": [90.0, 130.0, 170.0, 990.0],
            "unit_growth": [30.0, -10.0, 20.0, 900.0],
            "unit_surprise": [20.0, -30.0, -10.0, 891.0],
        }
    )
    source = Values.__new__(Values)
    calendar = pd.bdate_range("2024-03-01", "2024-10-01").strftime("%Y%m%d").astype(int).to_numpy()
    source.events = EventLookup(events, calendar, [*CHANGED, "unit_growth", "unit_surprise"])
    return source


def test_visibility_revisions_carry_and_half_life():
    days = [
        "20240301",
        "20240304",
        "20240315",
        "20240318",
        "20240422",
        "20240506",
        "20240818",
        "20240506",
    ]
    keys = pd.DataFrame({"ts_code": ["A"] * 7 + ["B"], "trade_date": days})
    source = source_values()
    raw = source.at(keys, decayed=False)
    np.testing.assert_allclose(
        raw.unit_growth, [np.nan, 30, 30, -10, 20, 20, 20, np.nan], equal_nan=True
    )
    assert source.at(keys, decayed=True).unit_growth.iat[6] == pytest.approx(10.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, object])
def test_replace_matches_precision_and_only_existing_columns(dtype):
    source = source_values()
    frame = pd.DataFrame(
        {
            "ts_code": ["A", "A"],
            "trade_date": ["20240301", "20240304"],
            "express_profit_yoy": pd.Series([None, 100.0], dtype=dtype),
            "untouched": [77.0, 99.0],
        }
    )
    before = frame[["ts_code", "trade_date", "untouched"]].copy()
    report = replace_inputs(frame, ["untouched", "express_profit_yoy"], source, decayed=False)
    assert list(report) == ["express_profit_yoy"] and report["express_profit_yoy"]["changed"] == 1
    np.testing.assert_allclose(frame.express_profit_yoy, [np.nan, 30.0], equal_nan=True)
    assert "express_surprise" not in frame
    pd.testing.assert_frame_equal(before, frame[before.columns], check_exact=True)
    frame.loc[1, "express_profit_yoy"] = 999
    with pytest.raises(AssertionError):
        replace_inputs(frame, ["express_profit_yoy"], source, decayed=False)


def book(nav):
    size = len(nav)
    return pd.DataFrame(
        {
            "trade_date": pd.bdate_range("2020-01-02", periods=size).strftime("%Y%m%d"),
            "nav": nav,
            "total_value": np.asarray(nav) * 1_000_000,
            "fees": np.arange(size),
            "buy_amount": 0.0,
            "market_value": 0.9 * np.asarray(nav) * 1_000_000,
        }
    )


def test_window_and_circular_blocks_keep_initial_peak(monkeypatch):
    from scripts.v2_p7 import a24_metrics

    monkeypatch.setattr(a24_metrics, "REPEATS", 40)
    a = book([1.0, 0.8, 0.85, 0.85])
    b = book([1.0, 0.9, 0.91, 0.92])
    s = metrics(a)
    assert s["mdd"] == pytest.approx(0.2) and s["peak"] == a.trade_date.iat[0] and s["fees"] == 6
    assert s["return"] == pytest.approx(-0.15)
    assert all(v == {"p05": 0.0, "p95": 0.0} for v in paired_intervals(a, a.copy()).values())
    # 一整块恰好循环这三个区间一次，净积与旋转无关；初始的第一笔跌幅也计入回撤。
    ci = paired_intervals(a, b)
    assert ci["mdd_narrow"]["p05"] == pytest.approx(0.1)
    assert ci["natural_cagr_change"]["p05"] == pytest.approx(
        metrics(b)["natural_cagr"] - s["natural_cagr"]
    )
    with pytest.raises(AssertionError):
        paired_intervals(a, b.iloc[::-1])


def test_frozen_gates_include_equalities_but_interval_is_strict():
    main = {"mdd_narrow": 0.0, "natural_cagr_change": 0.002}
    stress = {"mdd_narrow": 0.0}
    fixed = [{"return_change": 0.0}] * 5 + [{"return_change": -0.01}] * 3
    ci = {"mdd_narrow": {"p05": 0.0}, "natural_cagr_change": {"p05": 0.0}}
    assert not decide(main, stress, fixed, ci)["historical_candidate"]
    ci["natural_cagr_change"]["p05"] = 0.00001
    assert decide(main, stress, fixed, ci)["historical_candidate"]
    assert not decide(main, {"mdd_narrow": -1e-10}, fixed, ci)["historical_candidate"]
    assert not decide(main, stress, [{"return_change": -0.01}, *fixed[1:]], ci)[
        "historical_candidate"
    ]


def test_cash_control_uses_prior_weight_and_preserves_unidentified_day():
    a, b = book([1.0, 1.1, 0.99]), book([1.0, 1.05, 0.9975])
    a["fees"] = b["fees"] = 0.0
    a["market_value"] = a.total_value
    b["market_value"] = b.total_value * 0.5
    control = matched_cash(a, b)
    assert control["available"] and control["return"] == pytest.approx(-0.0025)
    assert control["stock_composition_and_trading"] == pytest.approx(0.0, abs=1e-13)
    assert control["stock_weight_contribution"] == pytest.approx(0.0075)
    a.loc[a.index[0], "market_value"] = 0.0
    missing = matched_cash(a, b)
    assert missing == {"available": False, "unidentified_dates": [a.trade_date.iat[1]]}


def test_rank_membership_and_execution_windows():
    frame = pd.DataFrame(
        {
            "ts_code": [f"s{i:02d}" for i in range(22)],
            "trade_date": "20240301",
            "rank": np.arange(1, 23),
            "score": np.arange(22, 0, -1, dtype=float),
        }
    )
    other = frame.copy()
    other.loc[[0, 1, 19, 20], "rank"] = [2, 1, 21, 20]
    days = rank_days(frame, other, ["20240301", "20240304"])
    assert days.top_replaced.iat[0] == 1 and days.same_rank.iat[0] == 18
    assert days.comparable.tolist() == [True, False]
    old = pd.DataFrame(
        {
            "date": ["20240301", "20240304", "20240304"],
            "stock": ["A", "B", "C"],
            "shares": [100, 200, 100],
        }
    )
    new = old.copy()
    new.loc[1, "shares"] = 300
    new.loc[2, "stock"] = "D"
    assert trades_in([old, new], "20240301", "20240304") == {
        "base_buy_keys": 2,
        "new_buy_keys": 2,
        "same_buy_keys": 1,
        "base_only_buy_keys": 1,
        "new_only_buy_keys": 1,
        "common_different_shares": 1,
    }
