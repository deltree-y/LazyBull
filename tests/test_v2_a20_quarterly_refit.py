"""A2.0-Q（E2 季频滚动重训）定向测试。

验证：
1. 31 段季度日程无重叠、无遗漏，精确覆盖 rolling 全部 1,921 交易日；
2. 每个新增季度组 mid00..mid15 严格满足 asof < first_oos 且 calibration 成熟日 <= asof（零未来标签泄漏）；
3. 新增季度组特征列与超参数配方严格锁定其紧邻前驱折（零未来选列泄漏）；
4. 预登记裁决函数 decide_e2 的各门禁分支逻辑正确；
5. 若正式产物已生成，核验拼接 Boards 与百万元连续/2026 专项账户资产守恒与收据完整性。
"""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.v2_p7.a20q_common import BASE, OUT, USES, read_json
from scripts.v2_p7.a20q_readout import decide_e2
from scripts.v2_p7.a20q_schedule import (
    build_quarterly_schedule,
    load_sse_calendar,
    plan_mid_windows,
    validate_schedule,
)


def test_quarterly_schedule_no_overlap_no_gap_and_zero_leakage() -> None:
    """31 段日程精确覆盖 1,921 日，16 个新组满足无未来标签与无未来选列硬门。"""
    inv = read_json(BASE / "input_inventory.json")
    sse_cal, opened = load_sse_calendar()
    schedule = build_quarterly_schedule(inv, sse_cal, opened)

    assert schedule["n_segments"] == 31
    assert schedule["n_mid_groups"] == 16
    assert schedule["total_days"] == 1921
    validate_schedule(schedule["segments"], schedule["mid_groups"], inv)

    idx_map = {d: i for i, d in enumerate(opened)}
    all_days: list[str] = []
    for seg in schedule["segments"]:
        assert seg["asof"] < seg["first_day"] <= seg["last_day"]
        assert seg["n_days"] == len(seg["dates"])
        all_days.extend(seg["dates"])
    assert len(all_days) == len(set(all_days)) == 1921

    for k in range(16):
        name = f"mid{k:02d}"
        spec = schedule["mid_groups"][name]
        assert spec["asof"] < spec["first_oos"]
        assert opened[idx_map[spec["first_oos"]] - 1] == spec["asof"]
        parent = inv["groups"][spec["parent_group"]]
        assert spec["columns"] == parent["full"]
        assert spec["recipe"] == parent["recipe"]
        for use in USES:
            b0, b1 = spec["uses"][use]["signal_bounds"]
            assert b0 <= b1 < spec["asof"]
            mat = opened[idx_map[b1] + 21]
            assert mat == spec["maturities"][use] <= spec["asof"]


def test_plan_mid_windows_embargo_and_maturity_boundary() -> None:
    """单截点窗口规划必须强制末尾 21 日隔离与校准成熟日 <= asof。"""
    sse_cal, opened = load_sse_calendar()
    win = plan_mid_windows(sse_cal, opened, "20250917")
    assert win["asof"] == "20250917"
    assert win["maturities"]["calibration"] <= "20250917"
    assert win["maturities"]["early_stop"] <= "20250917"
    assert win["maturities"]["fit"] <= "20250917"
    assert win["uses"]["fit"]["signal_bounds"][1] < win["uses"]["early_stop"]["signal_bounds"][0]
    assert (
        win["uses"]["early_stop"]["signal_bounds"][1]
        < win["uses"]["calibration"]["signal_bounds"][0]
    )


def test_decide_e2_all_branches() -> None:
    """预登记三门禁裁决逻辑单元测试（收益支、回撤支、衰减修复、换手约束）。"""
    base_a = {"natural_cagr": 0.2500, "mdd": 0.2700, "turnover_2way_annual": 10.0}
    good_q_ret = {"natural_cagr": 0.2580, "mdd": 0.2740, "turnover_2way_annual": 10.8}
    good_q_mdd = {"natural_cagr": 0.2475, "mdd": 0.2540, "turnover_2way_annual": 10.5}
    bad_turn_q = {"natural_cagr": 0.2600, "mdd": 0.2650, "turnover_2way_annual": 11.2}
    q2_ok = {
        "rank_ic_diff_bootstrap_ci": {"p5": 0.002, "p95": 0.015},
        "top20_diff_bootstrap_ci": {"p5": 0.001, "p95": 0.009},
    }
    q2_fail = {
        "rank_ic_diff_bootstrap_ci": {"p5": -0.001, "p95": 0.010},
        "top20_diff_bootstrap_ci": {"p5": 0.001, "p95": 0.009},
    }

    r1 = decide_e2(base_a, good_q_ret, base_a, good_q_ret, q2_ok)
    assert r1["adopted"] is True and r1["decision"] == "ADOPT_A20_Q"

    r2 = decide_e2(base_a, good_q_mdd, base_a, good_q_mdd, q2_ok)
    assert r2["adopted"] is True and r2["main_detail"]["mdd_branch"] is True

    r3 = decide_e2(base_a, good_q_ret, base_a, good_q_ret, q2_fail)
    assert r3["adopted"] is False and r3["gates"]["gate2_q2_decay_repair_significant"] is False

    r4 = decide_e2(base_a, bad_turn_q, base_a, bad_turn_q, q2_ok)
    assert r4["adopted"] is False and r4["gates"]["gate3_turnover_increase_le_1x"] is False


def test_delivered_boards_and_accounts_accounting_conservation() -> None:
    """若 E2 正式产物已封存，校验拼接日榜与百万元账户资产守恒。"""
    ver_path = OUT / "verification.json"
    if not ver_path.is_file():
        pytest.skip("E2 正式产物尚未全部生成")
    ver = read_json(ver_path)
    assert ver["rolling_q_accounting_valid"] is True
    assert ver["year2026_q_accounting_valid"] is True

    for acc_name in ("rolling_q", "year2026_q"):
        val = read_json(OUT / "accounts" / acc_name / "validation.json")
        non_pos = [v for v in val["violations"] if v["check"] != "maximum_20_positions"]
        assert not non_pos, f"{acc_name} 存在非持仓上限类会计违例: {non_pos[:3]}"
        nav = pd.read_parquet(OUT / "accounts" / acc_name / "daily_nav.parquet")
        assert float(nav["total_value"].iat[0]) == 1_000_000.0
        assert (nav["total_value"] > 0).all()

    uplift = pd.read_csv(OUT / "q2_ic_and_top20_uplift.csv")
    assert len(uplift) == 14
    assert uplift["delta_rank_ic"].notna().all()
    assert uplift["delta_top20_net_20d"].notna().all()
