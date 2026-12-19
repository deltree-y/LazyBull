"""隔离验证可见时钟、历史等价和候选代间切换。"""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from scripts.v2_p7.e4a_sw_mapping import CODE_FIELDS
from scripts.v2_p7.e4a_sw_source import first_close
from scripts.v2_p7.e4a_sw_transition import (
    Clock,
    CodeViews,
    empty_deltas,
    groups_at,
    plan_transition,
    reconcile_deltas,
)
from src.lazybull.data.sw_industry_pit import named_view, normalize_events, select_batch

SESSIONS = ["20121123", "20261001", "20261009", "20261012", "20261013", "20261014"]
KEYS = pd.Index(["000001.SZ", "000002.SZ", "000003.SZ"], name="ts_code")


@pytest.fixture
def base():
    history = normalize_events(
        pd.DataFrame(
            [
                ["000003", "20121123", "999999", "2012-11-22"],
                ["000001", "20261001", "210101", "2026-09-30"],
                ["000001", "20261001", "480101", "2026-10-09 15:01:00"],
                ["000002", "20261013", "210101", "2026-10-01 00:00:00"],
            ],
            columns=["code6", "in_date", "ind_code", "source_updated_at"],
        )
    )
    table = pd.DataFrame(
        [
            ["SW2021", "210000", "L1", "农林牧渔", "801010.SI"],
            ["SW2021", "210100", "L2", "乙二级", "801011.SI"],
            ["SW2021", "210101", "L3", "乙三级", "850001.SI"],
            ["SW2021", "480000", "L1", "银行", "801780.SI"],
            ["SW2021", "480100", "L2", "甲二级", "801781.SI"],
            ["SW2021", "480101", "L3", "甲三级", "850002.SI"],
        ],
        columns=CODE_FIELDS,
    )
    return history, CodeViews(table)


def snapshot(codes, dates=None, securities=None):
    return pd.DataFrame(
        {
            "ts_code": securities or list(KEYS[: len(codes)]),
            "mapping_state": "mapped",
            "class_l3": codes,
            "vendor_in_date": dates or [None] * len(codes),
        }
    )


@pytest.mark.parametrize(
    ("time", "expected"),
    [
        ("2026-10-09 14:59:59", "20261009"),
        ("2026-10-09 15:00:00", "20261009"),
        ("2026-10-09 15:00:01", "20261012"),
        ("2026-10-10 13:00:00", "20261012"),
        ("2026-10-02 13:00:00", "20261009"),
        ("2026-10-15 00:00:00", None),
    ],
)
def test_observation_cutoff(time, expected):
    assert first_close(SESSIONS, pd.Timestamp(time, tz="Asia/Shanghai")) == expected


def test_history_unchanged_with_applied_candidate_and_extreme_future_codes(base):
    history, codes = base
    clock = Clock(SESSIONS, pd.Timestamp("2026-10-10T00:00:00+08:00"), "batch1")
    before = groups_at(history, empty_deltas(), codes, clock.checkpoint, KEYS)
    plan = plan_transition(before, snapshot(["210101", "480101"]), clock)
    assert plan.deltas.in_date.eq("20261012").all()
    assert not plan.deltas.date_only.any()
    assert set(plan.decisions.state) == {"change", "new", "not_observed"}
    early = groups_at(history, plan.deltas, codes, "20261009", KEYS)
    assert early.loc["000001.SZ", "ind_code"] == "210101"
    changed = groups_at(history, plan.deltas, codes, "20261013", KEYS)
    assert changed.loc["000001.SZ", "industry_finance_state"] == "non_financial"
    assert changed.loc["000002.SZ", "industry_finance_state"] == "financial"
    extreme = codes.old.assign(industry_name="极端未来值", industry_code="999999").iloc[:1]
    future = CodeViews(codes.old, extreme, clock.observed)
    for day in SESSIONS[:3]:
        assert_frame_equal(
            named_view(select_batch(history, day), codes.old, KEYS),
            groups_at(history, plan.deltas, future, day, KEYS),
            check_exact=True,
        )
    assert (
        groups_at(history, plan.deltas, future, "20121123", KEYS).loc["000003.SZ", "sw_version"]
        == "UNMAPPED"
    )


def test_disappear_retry_recover_and_change_back(base):
    history, codes = base
    first = Clock(SESSIONS, pd.Timestamp("2026-10-09T10:00+08:00"), "batch1")
    prior = groups_at(history, empty_deltas(), codes, first.checkpoint, KEYS)
    observed = snapshot(["480101"])
    plan = plan_transition(prior, observed, first)
    success = groups_at(history, plan.deltas, codes, first.checkpoint, KEYS)
    assert plan_transition(success, observed, first, plan.deltas).deltas.empty
    missing = snapshot(["480101"], securities=["000002.SZ"])
    second = Clock(SESSIONS, pd.Timestamp("2026-10-12T10:00+08:00"), "batch2")
    later = plan_transition(success, missing, second, plan.deltas)
    assert later.decisions.set_index("ts_code").loc["000001.SZ", "state"] == "not_observed"
    combination = reconcile_deltas(plan.deltas, later, second)
    current = groups_at(history, combination, codes, second.checkpoint, KEYS)
    assert current.loc["000001.SZ", "ind_code"] == "480101"
    recovered = Clock(SESSIONS, pd.Timestamp("2026-10-13T15:00:01+08:00"), "batch3")
    back = plan_transition(current, snapshot(["210101"]), recovered, combination)
    assert back.deltas.in_date.tolist() == ["20261014"]
    all_deltas = reconcile_deltas(combination, back, recovered)
    truncated = groups_at(history, combination, codes, "20261013", KEYS)
    assert_frame_equal(truncated, groups_at(history, all_deltas, codes, "20261013", KEYS))
    assert (
        groups_at(history, all_deltas, codes, "20261014", KEYS).loc["000001.SZ", "ind_code"]
        == "210101"
    )


def test_future_and_same_time_conflict(base):
    history, codes = base
    clock = Clock(SESSIONS, pd.Timestamp("2026-10-09T14:00:00+08:00"), "one")
    old = groups_at(history, empty_deltas(), codes, clock.checkpoint, KEYS)
    first = plan_transition(old, snapshot(["480101", "480101"], [None, "20261012"]), clock)
    assert first.decisions.set_index("ts_code").loc["000002.SZ", "state"] == (
        "future_requires_confirmation"
    )
    next_clock = Clock(SESSIONS, clock.observed, "two")
    conflict = plan_transition(old, snapshot(["210101"]), next_clock, first.deltas)
    assert conflict.decisions.state.eq("conflicting_observation").sum() == 1
    assert reconcile_deltas(first.deltas, conflict, next_clock).empty
    no_calendar = Clock(SESSIONS, pd.Timestamp("2026-10-15T00:00:00+08:00"), "three")
    pending = plan_transition(old, snapshot(["480101"]), no_calendar)
    assert pending.deltas.empty and pending.decisions.state.eq("pending_calendar").any()


def test_known_unchanged_classification_does_not_migrate_version_or_name(base):
    history, codes = base
    clock = Clock(SESSIONS, pd.Timestamp("2026-10-09T14:00:00+08:00"), "same")
    old = groups_at(history, empty_deltas(), codes, clock.checkpoint, KEYS)
    old.loc["000001.SZ", "sw_version"] = "SW2014"
    current = snapshot(["210101"], ["20261008"]).assign(l3_name="新名称")
    plan = plan_transition(old, current, clock)
    record = plan.decisions.set_index("ts_code").loc["000001.SZ"]
    assert plan.deltas.empty
    assert record.state == "unchanged"
    assert record.old_version == "SW2014"
    assert record.old_l3_name != record.new_l3_name
    assert record.old_in_date != record.vendor_in_date
    old.loc["000001.SZ", ["sw_version", "l1_code", "l2_code"]] = ["UNMAPPED", None, None]
    assert len(plan_transition(old, current, clock).deltas) == 1
