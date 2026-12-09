"""A2.2/A2.3 的测试答案只使用在测试现场构造的结构化记录。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7 import a22_ar_structured_replay as replay
from scripts.v2_p7 import a23_ar_filed as filed
from scripts.v2_p7 import a23_ar_readout as readout
from scripts.v2_p7.a22_ar_clock import dates_of_disclosure, source_events
from scripts.v2_p7.a22_ar_revisions import later_matches


def test_replay_does_not_open_web_files_or_derived_external_answers(tmp_path, monkeypatch):
    project = tmp_path / "project"
    staging = project / "temp/replay"
    monkeypatch.setattr(replay, "ROOT", project)
    assert replay.permitted_path(staging / "data/raw/input.parquet", staging)
    for path in (staging / "example.PDF", staging / "screenshot.png", staging / "page.html",
                 project / "data/backup/extract.csv", project / "data/backup/old_answers.py",
                 project / "data/reports/other/answer.parquet", tmp_path / "arbitrary/notes.parquet"):
        assert not replay.permitted_path(path, staging)


def test_offline_evidence_keeps_first_receipt_on_repeat_or_disagreement(tmp_path):
    path = tmp_path / "evidence.json"
    original = {"run_at": "initial", "method_sha256": "test", "generated": {"p": "x"}}
    replay.preserve_receipt(path, original)
    before = path.read_bytes()
    replay.preserve_receipt(path, {**original, "run_at": "later"})
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="原收据已保留"):
        replay.preserve_receipt(path, {**original, "generated": {"p": "y"}})
    assert path.read_bytes() == before


def test_guard_intercepts_local_parquet_and_network_before_processing(tmp_path, monkeypatch):
    from socket import getaddrinfo

    project = tmp_path / "project"
    staging = project / "temp/replay"
    monkeypatch.setattr(replay, "ROOT", project)
    monkeypatch.setattr(replay, "OUT", project / "data/reports/current")
    monkeypatch.setattr(replay, "BASE", project / "data/reports/prior")
    monkeypatch.setattr(replay.clock, "run", lambda: pd.read_parquet(project / "data/backup/old.parquet"))
    with pytest.raises(PermissionError, match="清单外"):
        replay.isolated_run(staging)
    monkeypatch.setattr(replay.clock, "run", lambda: getaddrinfo("localhost", 80))
    with pytest.raises(PermissionError, match="离线"):
        replay.isolated_run(staging)


def records(rows: list[tuple], field: str) -> pd.DataFrame:
    data = pd.DataFrame(rows, columns=["end_date", "ann_date", "report_type", field])
    return data.assign(ts_code="X", f_ann_date=data.ann_date, comp_type="1")


def test_conflicting_amounts_and_unconfirmed_adjustment_are_quarantined():
    raw = records([("20230331", "20230420", "1", 300.), ("20230331", "20230420", "5", 310.),
                   ("20230331", "20230420", "4", 370.), ("20230331", "20240419", "4", 370.)], "revenue")
    actual = pd.DataFrame([("X", "20230331", "20230421"), ("X", "20240331", "20240419")],
                          columns=["ts_code", "end_date", "actual_date"])
    calendar, _ = dates_of_disclosure(actual)
    events, receipt = source_events(raw, calendar, "income", ["revenue"])
    rows = events.set_index("date")
    assert receipt["type4_without_later_date"] == 1
    assert pd.isna(rows.at[20230421, "revenue"]) and rows.at[20230421, "revenue_conflict"]
    assert rows.at[20240419, "revenue"] == 370.


def test_as_filed_uses_only_available_statements_and_requires_latest_report():
    items = [("20221231", "20230301"), ("20230331", "20230420"), ("20231231", "20240301"),
             ("20240331", "20240422"), ("20240630", "20240712")]
    actual, _ = dates_of_disclosure(pd.DataFrame(items, columns=["end_date", "actual_date"]).assign(ts_code="X"))
    inc = records([("20230331", "20230420", "1", 60.), ("20240331", "20240422", "1", 120.),
                   ("20240331", "20240425", "1", 150.)], "revenue")
    bs = records([(*pair, "1", v) for pair, v in zip(items[:4], [20., 40., 40., 60.])],
                 "accounts_receiv").assign(total_assets=1000.)
    income, _ = source_events(inc, actual, "income", ["revenue"])
    balance, _ = source_events(bs, actual, "balance", ["accounts_receiv", "total_assets"])
    events, roster = filed.timeline(income, balance, actual)
    days = [20240422, 20240423, 20240425, 20240426, 20240712, 20240715]
    q = pd.DataFrame({"date": np.array(days, dtype="int32"), "ts_code": pd.Series(["X"]*6, dtype="string"),
                      "sector": ["SW2021:220000"]*6})
    values = filed.signal(q, roster, events).set_index("date")
    assert values.at[20240422, "period"] == 20231231
    assert values.at[20240423, filed.FEATURE] == pytest.approx(np.log(2.4/2))
    assert values.at[20240425, filed.FEATURE] == pytest.approx(np.log(2.4/2))
    assert values.at[20240426, filed.FEATURE] == pytest.approx(np.log(3/2))
    assert values.at[20240712, "period"] == 20240331
    assert values.at[20240715, "period"] == 20240630 and pd.isna(values.at[20240715, filed.FEATURE])
    early_events, early_roster = filed.timeline(income.loc[income.date.lt(20240425)],
        balance.loc[balance.date.lt(20240425)], actual.loc[actual.official.lt(20240425)])
    early = filed.signal(q.loc[q.date.le(20240425)], early_roster, early_events).set_index("date")
    pd.testing.assert_series_equal(values.loc[early.index, filed.FEATURE], early[filed.FEATURE])


def test_revision_match_checks_unchanged_vendor_and_later_statement_dates():
    dates = [20180420, 20200425]
    rows = pd.DataFrame({"ts_code": "X", "period": 20180331, "reason": "comparable", "date": dates,
        "cumulative": [2.123, 2.12], "v_ar_turn": 2.12, "v_date": dates[0], "i_date": dates,
        "b_date": dates[0], "o_date": 20180202, "i_revenue": [106.15, 106.0],
        "b_accounts_receiv": 60., "o_accounts_receiv": 40.})
    matches = later_matches(rows)
    assert matches.inside_original_tolerance.tolist() == [True]
    assert later_matches(rows.assign(v_date=dates)).empty


def test_ranks_precede_label_censoring_score_tiers_and_cap_bands():
    ranks = np.arange(1, 19)
    data = pd.DataFrame({"date": 20240102, "ts_code": [f"X{i}" for i in ranks],
        "rank": ranks, "sector": "SW2021:220000", "total_mv_wan": 500000.,
        "period": 20230930, filed.FEATURE: np.tile(np.arange(6), 3)})
    scored = readout.classify(data)
    assert scored.cap_band.astype(str).unique().tolist() == ["50-<200"]
    assert list(scored.side[:6]) == ["low", "low", "middle", "middle", "high", "high"]
    assert scored.score_third.astype(int).tolist() == [1]*6 + [2]*6 + [3]*6
    scored = scored.assign(maturity_status="mature", maturity=20240201, neutral_return=scored[filed.FEATURE]/100)
    scored.loc[scored["rank"].eq(6), "maturity"] = 20240202
    cells, members = readout.matched(scored, 20240201)
    assert len(members) == 11 and "X6" not in set(members.ts_code)
    assert cells.weight.tolist() == [1, 2, 2]
    daily = readout.daily_effect(cells, [20240102, 20240103])
    assert daily.at[20240102, "spread"] == pytest.approx((.035 + 4*.04)/5)
    assert pd.isna(daily.at[20240103, "spread"])
    tied = readout.classify(data.assign(**{filed.FEATURE: 1.}))
    assert tied.side.eq("middle").all()


def test_unsupported_days_and_empty_windows_stay_missing():
    data = pd.DataFrame({k: [] for k in [*readout.PEERS, "ts_code", "side", "neutral_return", "maturity", "maturity_status"]})
    cells, members = readout.matched(data, 20240201)
    daily = readout.daily_effect(cells, [20240102])
    assert members.empty and pd.isna(daily.at[20240102, "spread"])
    assert readout.interval(daily.spread)["mean"] is None
