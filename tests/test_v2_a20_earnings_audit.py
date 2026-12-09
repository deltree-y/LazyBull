"""A2.0 业绩预告与快报核验的合成用例。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7 import a20_earnings_source as source
from scripts.v2_p7.a20_earnings_events import dependency, derive, latest, versions
from scripts.v2_p7.a20_earnings_exposure import episode_stats, next_open
from scripts.v2_p7.a20_earnings_lookup import EventLookup, serial, supersession
from scripts.v2_p7.a20_earnings_matrix import compare, precision
from scripts.v2_p7.a20_earnings_offline import allowed
from scripts.v2_p7.a20_earnings_ranks import mask_old
from scripts.v2_p7.a20_earnings_units import agreement


def test_offline_unit_rebuild_requires_registered_structured_inputs(tmp_path):
    raw = tmp_path / "data/raw/express/test.parquet"
    other = tmp_path / "data/backup/old_answers.csv"
    page = tmp_path / "report.pdf"
    assert allowed(raw, tmp_path, {raw})
    assert not allowed(other, tmp_path, {raw})
    assert not allowed(page, tmp_path, {raw, page})


def example_events(values, fields):
    return pd.DataFrame(values, columns=["ts_code", "period", "pub", *fields]).astype(
        {"ts_code": "string", "period": "int32", "pub": "int32"}
    )


def test_revision_priority_masks_only_conflicting_component():
    raw = pd.DataFrame(
        [
            ("X", "20230331", "20230401", "0", 20, 3),
            ("X", "20230331", "20230401", "1", 40, 3),
            ("X", "20230331", "20230401", "1", None, 3),
            ("X", "20230331", "20230402", "0", 70, 4),
        ],
        columns=["ts_code", "end_date", "ann_date", "update_flag", "amount", "roe"],
    )
    result, info = versions(raw, ["amount", "roe"])
    assert info["update_priority_dropped"] == 1 and info["ambiguous_versions"] == 1
    assert (
        np.isnan(result.iloc[0].amount) and result.iloc[0].roe == 3 and result.iloc[1].amount == 70
    )


def test_raw_amount_and_missing_bounds_survive_historical_formula():
    fc = example_events(
        [
            ("X", 20231231, 20240120, "预增", 10, 30),
            ("X", 20231231, 20240204, "减亏", None, 20),
            ("X", 20231231, 20240210, "略增", 60, 80),
        ],
        ["type", "p_change_min", "p_change_max"],
    )
    ex = example_events(
        [
            ("X", 20221231, 20230301, 200.0, 500.0, 2.0),
            ("X", 20231231, 20240204, 300.0, 100000.0, 6.0),
            ("X", 20221231, 20240212, 750.0, 700.0, 3.0),
        ],
        ["revenue", "yoy_net_profit", "diluted_roe"],
    )
    forecast, fast = derive(fc, ex)
    row = fast.loc[fast.period.eq(20231231)].iloc[0]
    assert (
        row.express_revenue_yoy == 50 and row.express_profit_yoy == 100000 and row.express_roe == 6
    )
    assert row.express_surprise == 99980 and row.forecast_mid_pub == 20240120
    assert forecast.iloc[1][source.FC].isna().all()
    same_day = dependency(
        ex.iloc[[1]], fc.assign(value=range(3)), "period", "value", "matched", allow_same_day=False
    )
    assert same_day.matched.iat[0] == 0


def test_latest_fiscal_period_next_open_and_unknown_issuer():
    rows = example_events(
        [
            ("X", 20230331, 20230407, 10.0),
            ("X", 20230630, 20230708, 30.0),
            ("X", 20230331, 20230711, 15.0),
        ],
        ["value"],
    )
    cal = np.array([20230407, 20230410, 20230707, 20230710, 20230711, 20230712])
    data = EventLookup(rows, cal, ["value"])
    codes = pd.Series(["X", "X", "X", "X", "Y"])
    days = np.array([20230407, 20230410, 20230710, 20230712, 20230712])
    pos = data.positions(codes, days)
    np.testing.assert_allclose(
        data.take(pos, "value"), [np.nan, 10.0, 30.0, 30.0, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        data.take(pos, "first"), [np.nan, 20230410, 20230710, 20230710, np.nan], equal_nan=True
    )
    assert len(latest(rows)) == 2
    empty = EventLookup(rows.iloc[:0], cal, ["value"])
    assert np.isnan(empty.take(empty.positions(codes, days), "value")).all()
    np.testing.assert_allclose(
        next_open([20230708, 20230712, None], cal), [20230710, np.nan, np.nan], equal_nan=True
    )
    assert serial(np.array([20240229]))[0] - serial(np.array([20240228]))[0] == 1


def test_same_period_cutoff_masks_only_used_fields():
    states = pd.DataFrame(
        {"date": [20230410] * 4, "latest_formal_period": [20221231, 20230331, 20221231, 20230331]}
    )
    for f in source.FIELDS:
        states[f + "_pub"] = [20230313] * 4
        states[f + "_period"] = [20221231] * 4
        states[f + "_formal"] = [20230410, None, 20230406, None]
        states[f + "_first_express"] = [20230405, None, 20230406, None]
    fc = supersession(states, "forecast")
    assert fc.forecast_status.tolist() == [
        "express_only",
        "formal_date_unknown",
        "express_and_formal",
        "formal_date_unknown",
    ]
    assert fc.forecast_newer_period_only.tolist() == [False, True, False, True]
    matrix = pd.DataFrame(
        {
            "forecast_type_score": [0.0, 3.0, 5.0, np.nan],
            "express_roe": [1.0, 2.0, 3.0, 4.0],
            "price": [5.0] * 4,
        }
    )
    original = matrix.copy()
    result, counts = mask_old(matrix, states)
    assert counts == {"forecast": {"forecast_type_score": 2}, "express": {"express_roe": 1}}
    np.testing.assert_allclose(
        result.forecast_type_score, [np.nan, 3, np.nan, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(result.express_roe, [1, 2, np.nan, 4], equal_nan=True)
    pd.testing.assert_series_equal(result.price, matrix.price)
    pd.testing.assert_frame_equal(original, matrix)


def test_report_clock_separates_rank_days_from_right_censoring():
    values = pd.DataFrame(
        {
            "ts_code": ["X", "X", "Y"],
            "date": [20230302, 20230306, 20251212],
            "forecast_period": [20221231] * 3,
            "forecast_days_after": [1, 5, 11],
        }
    )
    clock = pd.DataFrame(
        {
            "ts_code": ["X", "Y"],
            "period": [20221231] * 2,
            "own_visible": [20230201, 20251001],
            "replacement_visible": [20230302, 20251202],
            "next_family_visible": [20230310, np.nan],
        }
    )
    rows, summary = episode_stats(values, "forecast", "main", clock)
    assert rows.observed_span.tolist() == [5.0, 1.0] and rows.ranked_days.tolist() == [2, 1]
    assert rows.right_censored.tolist() == [False, True]
    assert (
        summary["completed_clock_days_median"] == 8
        and summary["censored_clock_days_lower_median"] == 11
    )


def test_precision_and_units_do_not_suppress_missing_or_large_differences():
    x = np.array([2.0, np.nan, 3.0], dtype="float32")
    y = np.array([np.nextafter(np.float32(2.0), np.float32(3.0)), np.nan, 1.0], dtype="float32")
    audit = compare(x, y)
    assert audit["outside_tolerance"] == 1 and audit["float32_diff"] == 2
    fine = precision(x, y, x, np.array([0, 0, 0]), 120.0)
    assert fine["rounding_cases"] == 2 and fine["one_float32_step"] == 1
    assert compare([np.nan, 0.0], [1.0, 0.0])["missing_diff"] == 1
    assert (
        agreement(pd.Series([1000.0, np.nan]), pd.Series([999.5, 30.0]), currency=True)["agree"]
        == 1
    )
    assert agreement(pd.Series([1000.0]), pd.Series([20.0]), currency=False)["agree"] == 0


def test_official_structured_pagination_reads_to_empty_and_reuses_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "OUT", tmp_path)
    calls = []

    def page(session, name, params, fields):
        assert fields == ["ts_code", "end_date", "actual_date"]
        calls.append(params["offset"])
        return {0: [["X", "20100331", "20100401"]], 1: [["Y", "20100331", "20100402"]], 2: []}[
            params["offset"]
        ]

    monkeypatch.setattr(source, "remote_page", page)
    item = source.fetch(("disclosure_date", "20100331"))
    assert item["distinct"] == 2 and item["pages"] == [1, 1, 0]
    assert source.fetch(("disclosure_date", "20100331")) == item and calls == [0, 1, 2]
    monkeypatch.setattr(source, "remote_page", lambda *args: [["X", "20100630", "20100701"]])
    with pytest.raises(ValueError, match="分页重复"):
        source.fetch(("disclosure_date", "20100630"))
