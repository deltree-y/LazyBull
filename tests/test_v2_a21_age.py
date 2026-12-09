"""A2.1 用小型合成数据约束公告时点、资格分组和共同市场变量。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a21_age_panel import DailyFinance
from scripts.v2_p7.a21_age_readout import age_bins, classify, daily_spreads, interval, matched
from scripts.v2_p7 import a21_market_context
from scripts.v2_p7.a21_market_context import latest_fx, slopes
from scripts.v2_p7.a_v2_step0_r3_events import choose_revisions, with_availability
from scripts.v2_p7.a_v2_step0_r3_finance import sparse_fields


def test_field_age_follows_valid_disclosure_including_late_revision():
    rows = pd.DataFrame([
        ("X", "20231231", "20240405", 4.0, "0"),
        ("X", "20240331", "20240423", np.nan, "0"),
        ("X", "20231231", "20240426", 5.0, "1"),
        ("X", "20240630", "20240705", 0.0, "0"),
    ], columns=["ts_code", "end_date", "ann_date", "inv_turn", "update_flag"])
    calendar = pd.bdate_range("2024-04-01", "2024-07-15")
    data = choose_revisions(rows, ["inv_turn"], "ann_date")
    events = sparse_fields(with_availability(data, "ann_date", calendar), ["inv_turn"])
    daily = DailyFinance(events.by_day)
    codes = pd.Index(["X", "Y"], name="ts_code")
    for day, value, field_release, report_release in [
        ("20240405", np.nan, None, None), ("20240408", 4.0, "20240405", "20240405"),
        ("20240424", 4.0, "20240405", "20240423"), ("20240429", 5.0, "20240426", "20240423"),
        ("20240708", 0.0, "20240705", "20240705"),
    ]:
        at = daily.at(pd.Timestamp(day), codes)
        pd.testing.assert_frame_equal(at, events.at(pd.Timestamp(day), codes))
        assert (pd.isna(at.at["X", "inv_turn"]) if np.isnan(value) else at.at["X", "inv_turn"] == value)
        for key, expected in (("inv_turn_release", field_release), ("_release", report_release)):
            assert (pd.isna(at.at["X", key]) if expected is None else at.at["X", key] == pd.Timestamp(expected))
        assert pd.isna(at.at["Y", "inv_turn"])


def market_section() -> pd.DataFrame:
    return pd.DataFrame({
        "trade_date": "20240902", "sector": "SW:1", "ts_code": [f"s{i}" for i in range(12)],
        "total_mv_wan": 80 * 10000, "field_period": 20240630, "report_period": 20240630,
        "field_release": [20240830, 20240501] * 6, "report_age": 8,
        "field_age": [3, 124] * 6, "inv_turn": np.arange(12, dtype=float),
        "neutral_return": [0.0, 0.01, 0.0, 0.01, 0, 0, 0, 0, 0.08, 0.02, 0.08, 0.02],
    })


def test_four_cell_effect_uses_same_report_and_all_four_outcomes():
    data = classify(market_section())
    cells, members = matched(data)
    assert len(cells) == 1 and len(members) == 8
    assert cells.iloc[0].weight == 2
    assert cells.iloc[0]["diff"] == pytest.approx(0.07)
    data.loc[data.field_age.gt(90), "report_period"] = 20240331
    empty, members = matched(data)
    assert empty.empty and members.empty
    dates = ["20240902", "20240903"]
    daily = daily_spreads(empty, dates)
    assert daily.index.tolist() == dates and daily["diff"].isna().all()
    assert interval(daily["diff"])["ci90"] is None


def test_breakpoints_ties_and_signal_only_order():
    bins = age_bins(pd.Series([1, 30, 31, 90, 91, 180, 181])).tolist()
    assert bins == ["0-30", "0-30", "31-90", "31-90", "91-180", "91-180", ">180"]
    frame = market_section()
    before = classify(frame)
    frame["neutral_return"] = np.nan
    pd.testing.assert_series_equal(before.level, classify(frame).level)
    frame["inv_turn"] = 1.
    assert classify(frame).level.isna().all()
    frame["inv_turn"] = np.arange(12)
    frame.loc[frame.index[:4], "field_period"] = 20240331
    assert classify(frame).level.iloc[:4].isna().all()
    assert matched(classify(frame.iloc[:0]))[0].empty


def test_calendar_axis_with_many_repeated_or_missing_signals():
    daily = pd.Series(np.full(260, np.nan))
    daily.iloc[::21] = 0.03
    result = interval(daily)
    assert result["blocks_with_support"] == 13
    assert result["ci90"] == pytest.approx([.03, .03])
    assert result["mean"] == pytest.approx(.03)
    assert interval(daily.iloc[:100])["ci90"] is None


def test_matched_group_weight_uses_least_represented_cell():
    cells = pd.DataFrame({"trade_date": ["20240902"] * 2, "weight": [1, 3],
                          "fresh_spread": [0.08, 0.02], "old_spread": [-0.02, 0.04],
                          "diff": [.10, -.02]})
    daily = daily_spreads(cells, ["20240902", "20240903"])
    assert daily.loc["20240902", "diff"] == pytest.approx(.01)
    assert daily.loc["20240902", "weight"] == 4
    assert np.isnan(daily.loc["20240903", "diff"])


def test_frozen_fx_receipt_can_be_checked_offline(tmp_path, monkeypatch):
    data = tmp_path / "sample.parquet"
    data.write_bytes(b"test")
    monkeypatch.setattr(a21_market_context, "OUT", tmp_path)
    monkeypatch.setattr(a21_market_context, "FX", data)
    a21_market_context.write_json(tmp_path / "fx_receipt.json", {"sha256": a21_market_context.sha(data)})
    a21_market_context.fetch_fx()
    data.write_bytes(b"altered")
    with pytest.raises(ValueError, match="字节不符"):
        a21_market_context.fetch_fx()


def test_fx_cutoff_distinguishes_stale_quotes_and_missing_history():
    fx = pd.DataFrame({"trade_date": ["20240102", "20240103", "20240105"],
                       "bid_close": [7., 8., 9.], "ask_close": [7.2, 8.2, 9.2]})
    values = latest_fx(fx, ["20240102", "20240104", "20240105", "20240118"])
    assert values.mid.iloc[1:3].tolist() == pytest.approx([7.1, 8.1])
    assert values.mid.iloc[[0, 3]].isna().all()


def test_fx_beta_controls_market_with_same_valid_pairs():
    rng = np.random.default_rng(83)
    market = pd.Series(rng.normal(0, .01, 120))
    fx = .3 * market + rng.normal(0, .001, 120)
    stocks = pd.DataFrame({"A": .7 * market + 2.3 * fx, "B": -.5 * market - 1.5 * fx})
    stocks.iloc[:45, 1] = np.nan
    beta, count = slopes(stocks, market, fx)
    assert beta.A == pytest.approx(2.3)
    assert count.B == 75 and np.isnan(beta.B)
    estimate, _ = slopes(pd.DataFrame({"X": 3 * market}), market, None)
    assert estimate.X == pytest.approx(3.)
