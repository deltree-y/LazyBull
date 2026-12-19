"""D4 下行共振动态风险聚类离线诊断工具的纯合成数据单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts/v2_p7/diag_d4_downside_clustering.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("diag_d4_downside_clustering", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


d4 = _load_module()


def _build_three_comovement_groups(seed: int = 2026) -> tuple[np.ndarray, list[str], list[int]]:
    """合成 3 组跨行业共跌股票的 140 天日收益矩阵（含前 125 天历史 + 15 天未来）。"""
    rng = np.random.default_rng(seed)
    n_days = 140
    # 构造 3 个独立驱动因子（在下跌日表现明显分化），每组 5 只股票共 15 只
    f1 = rng.normal(-0.002, 0.025, size=n_days)
    f2 = rng.normal(-0.002, 0.025, size=n_days)
    f3 = rng.normal(-0.002, 0.025, size=n_days)
    factors = [f1, f2, f3]
    cols = []
    codes = []
    true_groups = []
    for g_idx, fac in enumerate(factors):
        for k in range(5):
            noise = rng.normal(0.0, 0.002, size=n_days)
            cols.append(fac + noise)
            codes.append(f"G{g_idx}_{k:02d}.SZ")
            true_groups.append(g_idx)
    mat = np.column_stack(cols)
    return mat, codes, true_groups


def test_downside_clustering_recovers_three_groups_and_no_lookahead():
    """验证 C^down 与层次聚类 100% 还原 3 组共跌结构，且严格不使用 T+1 及之后数据。"""
    daily_ret, codes, true_groups = _build_three_comovement_groups(seed=7)
    t_idx = 124
    pool_idx = np.arange(len(codes), dtype=int)

    res_clean = d4.cluster_universe_on_day(daily_ret, t_idx, pool_idx, codes, window_days=120)
    # 用 K=3 从 corr_down 切分应 100% 还原 3 个真实共跌组
    labels_k3 = d4.hierarchical_cluster_from_corr(res_clean.corr_down, (3,))[3]
    assert len(set(labels_k3.tolist())) == 3
    for g_idx in range(3):
        grp_lbls = {int(labels_k3[i]) for i, g in enumerate(true_groups) if g == g_idx}
        assert len(grp_lbls) == 1
    assert len({int(labels_k3[i]) for i in (0, 5, 10)}) == 3

    # 严格无前视验证：把 T+1 及之后的所有日收益替换为极端污染值，结果必须逐位一致
    corrupted = daily_ret.copy()
    corrupted[t_idx + 1:, :] = -0.99
    corrupted[t_idx + 1:, :5] = 0.99
    res_future_dirty = d4.cluster_universe_on_day(
        corrupted, t_idx, pool_idx, codes, window_days=120
    )
    np.testing.assert_array_equal(res_clean.corr_down, res_future_dirty.corr_down)
    np.testing.assert_array_equal(res_clean.corr_res, res_future_dirty.corr_res)
    assert res_clean.down_labels_k15 == res_future_dirty.down_labels_k15
    assert res_clean.res_labels_k15 == res_future_dirty.res_labels_k15


def test_enb_exact_values_at_extremes_and_weighted():
    """验证 ENB = 1 / sum(w^2) 在完全均分、完全集中及不等权金额口径下的精确值。"""
    # 完全均分：20 只股票分属 20 个不同组 -> ENB = 20.0, max_weight = 0.05
    codes_20 = [f"S{i:02d}" for i in range(20)]
    w_ew = {c: 1.0 / 20.0 for c in codes_20}
    grp_unique = {c: f"G{i:02d}" for i, c in enumerate(codes_20)}
    m_even = d4.compute_enb_metrics(w_ew, grp_unique)
    assert m_even["enb"] == pytest.approx(20.0, rel=1e-12)
    assert m_even["max_weight"] == pytest.approx(0.05, rel=1e-12)
    assert m_even["n_groups"] == 20

    # 完全集中：全部 20 只落入同一组 -> ENB = 1.0, max_weight = 1.0
    grp_single = {c: "G_ALL" for c in codes_20}
    m_conc = d4.compute_enb_metrics(w_ew, grp_single)
    assert m_conc["enb"] == pytest.approx(1.0, rel=1e-12)
    assert m_conc["max_weight"] == pytest.approx(1.0, rel=1e-12)
    assert m_conc["n_groups"] == 1

    # 不等权金额：A 组 60 万，B 组 40 万 -> HHI = 0.36 + 0.16 = 0.52 -> ENB = 1 / 0.52
    w_amt = {"S0": 300_000.0, "S1": 300_000.0, "S2": 400_000.0}
    grp_ab = {"S0": "A", "S1": "A", "S2": "B"}
    m_amt = d4.compute_enb_metrics(w_amt, grp_ab)
    assert m_amt["enb"] == pytest.approx(1.0 / 0.52, rel=1e-12)
    assert m_amt["max_weight"] == pytest.approx(0.6, rel=1e-12)


def test_cluster_cap_substitution_and_top50_cash_truncation():
    """验证 max_per_cluster=3 顺延补位、Top-50 截断留现及收益归因恒等式。"""
    # 场景 1：前 10 名同属 C1，11..50 名均匀分属 C2..C8 -> 选出前 3 名 C1 + 17 名顺延补位，共 20 只
    ranked_60 = [f"STK_{i:02d}" for i in range(1, 61)]
    cmap_full = {}
    for i, c in enumerate(ranked_60):
        if i < 10:
            cmap_full[c] = "C01"
        else:
            cmap_full[c] = f"C{((i - 10) % 7) + 2:02d}"
    sel, skipped, cash = d4.select_cluster_capped_basket(
        ranked_60, cmap_full, top_n=20, candidate_n=50, max_per_cluster=3
    )
    assert len(sel) == 20
    assert skipped == 7
    assert cash == pytest.approx(0.0)
    assert sel[:3] == ["STK_01", "STK_02", "STK_03"]
    assert "STK_04" not in sel
    assert "STK_11" in sel

    # 场景 2：前 50 名全部只有 4 个簇（每簇最多 3 只 -> 至多选 12 只），51..60 有新簇但必须被截断！
    cmap_trunc = {}
    for i, c in enumerate(ranked_60):
        if i < 50:
            cmap_trunc[c] = f"C{(i % 4) + 1:02d}"
        else:
            cmap_trunc[c] = f"C{(i % 10) + 10:02d}"
    sel2, skipped2, cash2 = d4.select_cluster_capped_basket(
        ranked_60, cmap_trunc, top_n=20, candidate_n=50, max_per_cluster=3
    )
    assert len(sel2) == 12
    assert skipped2 == 38
    assert cash2 == pytest.approx(8.0 / 20.0, rel=1e-12)
    assert all(c not in sel2 for c in ranked_60[50:])

    # 验证归因恒等式：diff_total == diff_selection + diff_cash_drag
    ret_map = {c: (0.02 if i % 2 == 0 else -0.05) for i, c in enumerate(ranked_60)}
    attr = d4.compute_basket_attribution(ranked_60[:20], sel2, ret_map, top_n=20)
    assert attr["diff_total"] == pytest.approx(
        attr["diff_selection"] + attr["diff_cash_drag"], abs=1e-15
    )
    assert attr["diff_cash_drag"] != 0.0


def test_suspended_returns_nan_and_down_days_fallback_and_label_equiv():
    """验证停牌不填 0、下跌日不足 20 天回退及标签去均值等价性。"""
    close = np.array([[10.0, 20.0], [11.0, 22.0], [12.1, 24.2]])
    susp = np.array([[0, 0], [1, 0], [0, 0]], dtype=np.int8)
    rets = d4.compute_daily_returns(close, susp)
    assert np.isnan(rets[1, 0]) and np.isnan(rets[2, 0])
    assert rets[1, 1] == pytest.approx(0.10)
    assert rets[2, 1] == pytest.approx(0.10)

    # 120 天全正收益 -> 下跌日 0 < 20，触发回退取最低 30 天
    pos_ret = np.linspace(0.001, 0.120, 120)[:, None] * np.ones((1, 5))
    mask, _, used_fb = d4.select_downside_days(pos_ret, min_down_days=20, fallback_days=30)
    assert used_fb is True
    assert int(mask.sum()) == 30
    assert mask[:30].all()

    # 相同分组下标签去均值等价性应精确为 1.0
    rng = np.random.default_rng(123)
    idx = [f"S{i:03d}" for i in range(200)]
    raw_r = pd.Series(rng.normal(0.0, 0.08, size=200), index=idx)
    grp = pd.Series([f"G{i % 10}" for i in range(200)], index=idx)
    eq = d4.compute_label_neutralization_metrics(raw_r, grp, grp, top_k=120)
    assert eq["spearman_r"] == pytest.approx(1.0, abs=1e-12)
    assert eq["sign_agree"] == pytest.approx(1.0, abs=1e-12)
    assert eq["top120_overlap"] == pytest.approx(1.0, abs=1e-12)
