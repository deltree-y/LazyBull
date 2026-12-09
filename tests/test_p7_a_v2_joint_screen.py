"""组合筛选的公告、实收和两档门槛反例。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a_v2_joint_accounts import breadth_decision
from scripts.v2_p7.a_v2_joint_disclosure import (
    FUND,
    HOLDER,
    assert_available,
    fund_quarter,
    fund_states,
    holder_states,
)
from scripts.v2_p7.a_v2_joint_financial import (
    adjusted_growth,
    minimum_report_period,
    significant_profit_clock,
)
from scripts.v2_p7.a_v2_joint_inputs import DEDT, compare_columns
from scripts.v2_p7.a_v2_joint_report import gate


def test_real_matrix_missing_derived_column_reports_key() -> None:
    expected = pd.DataFrame({DEDT: [0.5]}, index=["000011.SZ"])
    with pytest.raises(ValueError, match=f"{DEDT}.*000011.SZ"):
        compare_columns(expected.drop(columns=DEDT), expected, [DEDT])


def test_date_only_holiday_and_older_comparison_revision() -> None:
    clock = pd.to_datetime(["20190426", "20190429", "20190430", "20190506", "20190507"])
    raw = pd.DataFrame(
        {
            "ts_code": ["000011.SZ"] * 3,
            "ann_date": ["20190426", "20190430", "20190506"],
            "end_date": ["20181231", "20190331", "20181231"],
            "holder_num": [50000, 44082, 49000],
        }
    )
    result = holder_states(raw, clock).set_index("_first")
    assert result.loc["2019-05-06", "holder_num"] == 44082
    assert result.loc["2019-05-07", HOLDER[0]] == pytest.approx((44082 - 49000) / 49000)
    frame = pd.DataFrame(index=["000011.SZ"])
    for column in (
        "holder_release",
        "holder_first",
        "holder_prev_release",
        "holder_prev_first",
        "holder_prev2_release",
        "holder_prev2_first",
    ):
        frame[f"holder_evidence_{column}"] = result.loc["2019-05-06", column]
    for column in ("_release", "fund_first", "fund_prev_first", "fund_prev_release"):
        frame[f"fund_evidence_{column}"] = pd.NaT
    assert_available(frame, pd.Timestamp("20190506"), clock)
    frame["holder_evidence_holder_first"] = pd.Timestamp("20190430")
    with pytest.raises(ValueError, match="000011.SZ.*日期型公告提前"):
        assert_available(frame, pd.Timestamp("20190430"), clock)


def test_fund_waits_for_all_members_and_revises_comparison() -> None:
    clock = pd.to_datetime(["20210420", "20210421", "20210422", "20210423", "20210426"])
    raw = pd.DataFrame(
        {
            "ts_code": ["A.OF", "A.OF", "B.OF", "A.OF"],
            "symbol": ["002182.SZ"] * 4,
            "ann_date": ["20210420", "20210420", "20210421", "20210423"],
            "end_date": ["20200930", "20210331", "20210331", "20200930"],
            "stk_float_ratio": [1.0, 1.0, 2.0, 1.5],
        }
    )
    states = fund_states(fund_quarter(raw, clock)).set_index("_first")
    assert states.loc["2021-04-21", "end_date"] == "20200930"
    assert states.loc["2021-04-22", FUND[0]] == 3.0
    assert states.loc["2021-04-22", FUND[1]] == 2.0
    assert states.loc["2021-04-26", FUND[1]] == 1.5


def test_profit_clock_ignores_same_value_reprint() -> None:
    table = pd.DataFrame(
        {
            "ts_code": ["x"] * 4,
            "end_date": ["20231231"] * 3 + ["20240331"],
            "_first": [1, 2, 3, 4],
            "_release": [1, 2, 3, 4],
            "profit_dedt": [3.0, 3.0, 2.0, 2.0],
        }
    )
    assert significant_profit_clock(table)["_first"].to_list() == [1, 3, 4]
    assert adjusted_growth(2, 1, 1, 2) == 2
    assert adjusted_growth(2, -1, -1, 2) == -2
    assert adjusted_growth(2, 0, 1, 2) == 0
    assert np.isnan(adjusted_growth(2, np.nan, 1, 2))
    assert minimum_report_period(pd.Timestamp("20240430")) == "20230930"
    assert minimum_report_period(pd.Timestamp("20240506")) == "20240331"
    assert minimum_report_period(pd.Timestamp("20241101")) == "20240930"


def test_breadth_integer_boundaries_and_common_path() -> None:
    assert breadth_decision(1, 3, 0) == "normal"
    assert breadth_decision(1, 4, 0) == "halve"
    assert breadth_decision(1, 4, 1) == "unknown"
    assert breadth_decision(1, 8, 1) == "halve"
    assert breadth_decision(0, 0, 0) == "unknown"
    growth = {"cagr": 0.02, "mdd": 0.01}
    defence = {"cagr": -0.01, "mdd": -0.03}
    assert gate([growth, defence]) == "未达门槛"
    assert gate([growth, growth]) == "收益路径"
    assert gate([defence, defence]) == "防守路径"
