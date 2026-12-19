"""申万观察时刻、旧版保留和变更接续。"""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.lazybull.data.sw_industry_pit import named_view, select_batch
from src.lazybull.data.sw_mapping import resolve_members
from src.lazybull.data.sw_store import load_base
from src.lazybull.data.sw_transition import empty_deltas, first_close, groups_at, plan_transition
from test_v2_e4b_sw_source import DAYS, FRIDAY, codes, make_root, members


@pytest.mark.parametrize(
    "stamp,effective",
    [
        ("2026-12-18T15:00:00+08:00", "20261218"),
        (FRIDAY, "20261221"),
        ("2026-12-19T01:00:00Z", "20261221"),
        ("2026-12-21T07:00:00.000001Z", "20261222"),
        ("2026-12-24T15:00:01+08:00", None),
    ],
)
def test_clock(stamp, effective):
    assert first_close(DAYS, pd.Timestamp(stamp)) == effective


def test_transition_preserves_history_and_full_key(tmp_path):
    make_root(tmp_path)
    history, frozen = load_base(tmp_path, {})
    raw = members()
    raw.loc[len(raw)] = raw.iloc[0].tolist()
    raw.loc[2, "ts_code"] = "T00018.SH"
    source = resolve_members(raw, codes())
    previous = groups_at(history, empty_deltas(), frozen, codes(), "20261221")
    plan = plan_transition(previous, source, pd.Timestamp(FRIDAY), DAYS, batch_id="a")
    assert dict(zip(plan.events.ts_code, plan.events.ind_code)) == {
        "300480.SZ": "270108",
        "302132.SZ": "270109",
    }
    assert set(plan.events.in_date) == {"20261221"}
    index = pd.Index(["302132.SZ", "600000.SH", "300480.SZ", "920097.BJ"], name="ts_code")
    expected = named_view(select_batch(history, "20261218"), frozen, index)
    assert_frame_equal(
        groups_at(history, plan.events, frozen, codes(), "20261218", index),
        expected,
        check_exact=True,
    )
    close = groups_at(history, plan.events, frozen, codes(), "20261221", index)
    assert close.loc["600000.SH", "sw_version"] == "SW2014"
    assert close.loc["302132.SZ", "sw_version"] == "SW2021"
    assert not close.loc["920097.BJ", "industry_known"]
    same = plan_transition(
        close, source, pd.Timestamp("2026-12-21T10:00:00+08:00"), DAYS, batch_id="b"
    )
    assert same.events.empty


def test_future_dates_and_pending_calendar(tmp_path):
    make_root(tmp_path)
    history, frozen = load_base(tmp_path, {})
    raw = members()
    raw.loc[0, "in_date"] = "20261221"
    normalized = resolve_members(raw, codes())
    prior = groups_at(history, empty_deltas(), frozen, codes(), "20261218")
    plan = plan_transition(prior, normalized, pd.Timestamp(FRIDAY), DAYS[:2], batch_id="a")
    assert plan.events.empty
    assert plan.pending.ts_code.tolist() == ["302132.SZ"]
    assert plan.decisions.set_index("ts_code").loc["300480.SZ", "state"] == (
        "future_requires_confirmation"
    )


def test_return_to_prior_code_with_two_observations_on_same_effective_day(tmp_path):
    make_root(tmp_path)
    history, frozen = load_base(tmp_path, {})
    before = groups_at(history, empty_deltas(), frozen, codes(), "20261221")
    membership = resolve_members(members(), codes())
    first = plan_transition(before, membership, pd.Timestamp(FRIDAY), DAYS, batch_id="first")
    changed = groups_at(history, first.events, frozen, codes(), "20261221")
    assert changed.loc["300480.SZ", "ind_code"] == "270108"
    membership.loc[membership.ts_code.eq("300480.SZ"), "class_l3"] = "270109"
    second = plan_transition(
        changed, membership, pd.Timestamp("2026-12-21T14:00:00+08:00"),
        DAYS, batch_id="second", prior=first.events,
    )
    events = pd.concat([first.events, second.events], ignore_index=True)
    after = groups_at(history, events, frozen, codes(), "20261221")
    assert after.loc["300480.SZ", "ind_code"] == "270109"
    assert after.loc["300480.SZ", "sw_version"] == "SW2021"
    assert set(events.in_date) == {"20261221"}


def test_conflicting_member_revisions_are_isolated():
    raw = members()
    raw.loc[2] = raw.iloc[0]
    raw.loc[2, "name"] = "另一来源行"
    rows = resolve_members(raw, codes())
    assert set(rows.loc[rows.ts_code.eq("300480.SZ"), "mapping_state"]) == {
        "conflicting_stock_rows"
    }
