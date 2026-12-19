"""Task 1 (D1) 诊断工具纯合成单元测试（严禁依赖本地 data/ 真实文件）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.diag_d1_head_and_decay import (
    COST_FACTOR,
    PriceGrid,
    circular_block_bootstrap_ci,
    compute_day_returns_and_state,
    compute_seed_dispersion,
)


def _make_synthetic_grid(n_days: int = 55, n_stocks: int = 4) -> PriceGrid:
    dates = [f"202401{i:02d}" for i in range(1, n_days + 1)]
    codes = [f"00000{i}.SZ" for i in range(1, n_stocks + 1)]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    code_to_idx = {c: i for i, c in enumerate(codes)}
    # 构造确定性递增/波动价格
    base = np.linspace(10.0, 20.0, n_days)[:, None]
    mult = np.array([1.0, 1.5, 2.0, 0.8])[None, :]
    close_adj = base * mult
    open_adj = close_adj * 1.005
    suspended = np.zeros((n_days, n_stocks), dtype=np.int8)
    limit_up = np.zeros((n_days, n_stocks), dtype=np.int8)
    limit_down = np.zeros((n_days, n_stocks), dtype=np.int8)
    return PriceGrid(
        dates=dates,
        date_to_idx=date_to_idx,
        code_to_idx=code_to_idx,
        open_adj=open_adj,
        close_adj=close_adj,
        suspended=suspended,
        limit_up=limit_up,
        limit_down=limit_down,
    )


def test_compute_seed_dispersion_exact_and_ties() -> None:
    """验证三种子居中百分位秩与样本标准差（ddof=1）计算。"""
    df = pd.DataFrame(
        {
            "seed_42": [1.0, 2.0, 3.0, 4.0],
            "seed_61": [1.0, 2.0, 3.0, 4.0],
            "seed_82": [4.0, 2.0, 2.0, 1.0],
        }
    )
    disp = compute_seed_dispersion(df)
    # 第 0 行：p42=0.125, p61=0.125, p82=0.875
    expected_0 = np.std([0.125, 0.125, 0.875], ddof=1)
    assert disp.iloc[0] == pytest.approx(expected_0, rel=1e-12)
    # 若三者完全一致，分歧度为 0
    same = pd.DataFrame({"seed_42": [1.0, 2.0], "seed_61": [1.0, 2.0], "seed_82": [1.0, 2.0]})
    assert np.allclose(compute_seed_dispersion(same).to_numpy(), 0.0)


def test_three_segment_product_identity_and_net_return() -> None:
    """验证三段无缝衔接收益乘积恒等式与费后净收益精确公式。"""
    grid = _make_synthetic_grid()
    t_idx = 22
    codes = np.array(["000001.SZ", "000002.SZ"])
    res, fb = compute_day_returns_and_state(grid, t_idx, codes)
    assert fb == 0
    assert not res["entry_blocked"].any()
    prod = (1.0 + res["r_1_6"]) * (1.0 + res["r_6_11"]) * (1.0 + res["r_11_21"])
    np.testing.assert_allclose(prod, 1.0 + res["r_gross_20"], rtol=1e-12)
    expected_net = COST_FACTOR * (1.0 + res["r_gross_20"]) - 1.0
    np.testing.assert_allclose(res["r_net_20"], expected_net, rtol=1e-12)


def test_entry_blocked_exit_delay_and_no_lookahead() -> None:
    """验证 T+1 涨停受阻留现、跌停顺延卖出、超 5 日回退收盘价以及无未来泄漏。"""
    grid = _make_synthetic_grid()
    t_idx = 22
    b_idx = t_idx + 1
    e20_idx = b_idx + 20

    # 000001.SZ: T+1 涨停受阻 -> 留现金 0.0
    grid.limit_up[b_idx, 0] = 1
    # 000002.SZ: E20 跌停，顺延 2 日至 e20_idx + 2 开盘卖出
    grid.limit_down[e20_idx, 1] = 1
    grid.limit_down[e20_idx + 1, 1] = 1
    # 000003.SZ: E20 起连续 6 日停牌 -> 回退最近有效 close_adj
    grid.suspended[e20_idx:e20_idx + 6, 2] = 1

    codes = np.array(["000001.SZ", "000002.SZ", "000003.SZ", "000004.SZ"])
    res_before, fb = compute_day_returns_and_state(grid, t_idx, codes)

    assert bool(res_before["entry_blocked"][0]) is True
    assert res_before["r_net_20"][0] == 0.0
    assert res_before["r_1_6"][0] == 0.0

    expected_gross_2 = grid.open_adj[e20_idx + 2, 1] / grid.close_adj[b_idx, 1] - 1.0
    assert res_before["r_gross_20"][1] == pytest.approx(expected_gross_2, rel=1e-12)
    assert fb == 1  # 000003.SZ 触发回退

    # 无未来泄漏检验：篡改 T+1 及之后所有价格，past_ret_5 与 ma20_dev 必须逐位不变
    grid.close_adj[t_idx + 1:, :] *= 9.9
    grid.open_adj[t_idx + 1:, :] *= 9.9
    res_after, _ = compute_day_returns_and_state(grid, t_idx, codes)
    np.testing.assert_allclose(res_after["past_ret_5"], res_before["past_ret_5"], rtol=0, atol=0)
    np.testing.assert_allclose(res_after["ma20_dev"], res_before["ma20_dev"], rtol=0, atol=0)


def test_circular_block_bootstrap_ci_boundaries() -> None:
    """验证循环块自举边界：常数序列、可复现性与空序列。"""
    const_ci = circular_block_bootstrap_ci(np.full(50, 0.0123), block_size=20, n_boot=200, seed=42)
    assert const_ci["n"] == 50
    assert const_ci["p5"] == pytest.approx(0.0123, rel=1e-12)
    assert const_ci["p95"] == pytest.approx(0.0123, rel=1e-12)

    arr = np.linspace(-0.05, 0.08, 60)
    ci_1 = circular_block_bootstrap_ci(arr, block_size=20, n_boot=500, seed=42)
    ci_2 = circular_block_bootstrap_ci(arr, block_size=20, n_boot=500, seed=42)
    assert ci_1 == ci_2
    assert ci_1["p5"] <= ci_1["p50"] <= ci_1["p95"]

    empty_ci = circular_block_bootstrap_ci(np.array([np.nan]), block_size=20, n_boot=100, seed=42)
    assert empty_ci["n"] == 0
    assert np.isnan(empty_ci["mean"])
