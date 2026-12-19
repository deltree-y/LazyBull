"""D2 隔夜/日内微观结构分解诊断工具定向测试（纯合成数据）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v2_p7.diag_d2_overnight_intraday import (  # noqa: E402
    MarketGrid,
    compute_feature_and_control_matrices,
    decompose_daily_returns,
    determine_train_sign,
    ols_rank_residual,
    pct_rank,
)


def _make_grid(
    n_days: int,
    n_stocks: int,
    open_adj: np.ndarray,
    close_adj: np.ndarray,
    suspended: np.ndarray | None = None,
    amount: np.ndarray | None = None,
) -> MarketGrid:
    """构造最小合成 MarketGrid。"""
    dates = [f"202001{i + 1:02d}" for i in range(n_days)]
    codes = [f"00000{j + 1}.SZ" for j in range(n_stocks)]
    if suspended is None:
        suspended = np.zeros((n_days, n_stocks), dtype=np.int8)
    if amount is None:
        amount = np.full((n_days, n_stocks), 1000.0, dtype=np.float64)
    return MarketGrid(
        dates=dates,
        date_to_idx={d: i for i, d in enumerate(dates)},
        codes=codes,
        code_to_idx={c: i for i, c in enumerate(codes)},
        open_adj=open_adj.astype(np.float64),
        close_adj=close_adj.astype(np.float64),
        amount=amount.astype(np.float64),
        suspended=suspended.astype(np.int8),
        limit_up=np.zeros((n_days, n_stocks), dtype=np.int8),
        limit_down=np.zeros((n_days, n_stocks), dtype=np.int8),
        total_mv=np.full((n_days, n_stocks), 1e6, dtype=np.float64),
        turn_eff=np.full((n_days, n_stocks), 2.0, dtype=np.float64),
    )


def test_ex_dividend_adj_factor_jump_identity() -> None:
    """1. 除权日 adj_factor 跳变时，复权价分解的隔夜与日内乘积精确还原复权日收益。"""
    # 模拟 10 送 10 除权：原始价减半、复权因子翻倍，复权价连续
    raw_open = np.array([[10.0], [10.2], [5.2], [5.3]])
    raw_close = np.array([[10.0], [10.0], [5.5], [5.4]])
    adj_factor = np.array([[1.0], [1.0], [2.0], [2.0]])
    grid = _make_grid(4, 1, raw_open * adj_factor, raw_close * adj_factor)

    r_ov, r_intra, r_cc, max_err = decompose_daily_returns(grid)
    assert max_err < 1e-9
    # 第 2 日（索引 2）为除权日：open_adj=10.4, close_prev_adj=10.0 -> r_ov=+4%
    assert np.isclose(r_ov[2, 0], 0.04, atol=1e-12)
    # close_adj=11.0, open_adj=10.4 -> r_intra=11.0/10.4 - 1
    assert np.isclose(r_intra[2, 0], 11.0 / 10.4 - 1.0, atol=1e-12)
    # (1 + r_ov) * (1 + r_intra) == 1 + r_cc == 1.10
    assert np.isclose((1.0 + r_ov[2, 0]) * (1.0 + r_intra[2, 0]), 1.0 + r_cc[2, 0], atol=1e-12)
    assert np.isclose(r_cc[2, 0], 0.10, atol=1e-12)


def test_suspended_day_and_resume_no_cross_suspension_fill() -> None:
    """2. 停牌日收益置 NaN（不填 0），且停牌缺行复牌首日不跨停牌期误拿停牌前日作 t-1。"""
    # 第 0 天正常；第 1 天停牌且有价格；第 2 天停牌且缺行（NaN）；第 3 天复牌
    open_adj = np.array([[10.0], [10.0], [np.nan], [11.0], [11.2]])
    close_adj = np.array([[10.0], [10.0], [np.nan], [11.5], [11.6]])
    suspended = np.array([[0], [1], [1], [0], [0]], dtype=np.int8)
    grid = _make_grid(5, 1, open_adj, close_adj, suspended=suspended)

    r_ov, r_intra, r_cc, max_err = decompose_daily_returns(grid)
    assert max_err < 1e-9
    # 第 0 天无前日 -> NaN
    assert np.isnan(r_ov[0, 0]) and np.isnan(r_intra[0, 0])
    # 第 1 天停牌 -> 一律 NaN，严禁填 0
    assert np.isnan(r_ov[1, 0]) and np.isnan(r_intra[1, 0]) and np.isnan(r_cc[1, 0])
    # 第 2 天停牌缺行 -> NaN
    assert np.isnan(r_ov[2, 0])
    # 第 3 天复牌，因紧邻上一开市日（第 2 天）缺行，严禁跨停牌期拿第 0/1 天作前收 -> NaN
    assert np.isnan(r_ov[3, 0]) and np.isnan(r_intra[3, 0]) and np.isnan(r_cc[3, 0])
    # 第 4 天紧邻第 3 天均有正常行情 -> 有效
    assert np.isclose(r_ov[4, 0], 11.2 / 11.5 - 1.0, atol=1e-12)


def test_ols_rank_residual_orthogonality() -> None:
    """3. 截面秩残差 OLS 正交化后与各控制变量百分位秩相关近似为 0。"""
    rng = np.random.default_rng(123)
    n = 500
    c1 = rng.normal(size=n)
    c2 = rng.normal(size=n)
    c3 = rng.normal(size=n)
    c4 = rng.normal(size=n)
    controls = np.column_stack([c1, c2, c3, c4])
    x = 0.6 * c1 - 0.4 * c2 + 0.3 * c3 + rng.normal(scale=0.5, size=n)

    resid = ols_rank_residual(x, controls)
    for j in range(controls.shape[1]):
        corr = float(np.corrcoef(resid, pct_rank(controls[:, j]))[0, 1])
        assert abs(corr) < 1e-12


def test_train_sign_no_future_leakage() -> None:
    """4. 前段定号严格只使用 <= 20211231 观测，不受后段极值翻转影响。"""
    dates = ["20190501", "20200501", "20211230", "20220104", "20230601", "20250601"]
    ic_a = np.array([0.02, 0.03, 0.01, -0.50, -0.50, -0.50])
    ic_b = np.array([0.02, 0.03, 0.01, +0.50, +0.50, +0.50])

    sign_a, mean_a = determine_train_sign(dates, ic_a)
    sign_b, mean_b = determine_train_sign(dates, ic_b)
    assert sign_a == 1 and sign_b == 1
    assert np.isclose(mean_a, mean_b, atol=1e-12)
    assert np.isclose(mean_a, 0.02, atol=1e-12)


def test_rolling_window_min_obs_and_support_ratio() -> None:
    """补充验证：20 日窗口有效观测不足 16 天置 NaN，且低开高走成交额占比计算精确。"""
    n_days = 22
    open_adj = np.full((n_days, 2), 10.0)
    close_adj = np.full((n_days, 2), 10.0)
    amount = np.full((n_days, 2), 100.0)
    suspended = np.zeros((n_days, 2), dtype=np.int8)

    # 股票 0：第 1..21 天全有效，其中前 5 天低开高走（open=9.8, close=10.0），其余平开平收
    for t in range(1, 6):
        open_adj[t, 0] = 9.8
        close_adj[t, 0] = 10.0
    # 股票 1：第 1..6 天停牌（20 日窗内仅 15 个有效观测 < 16）
    suspended[1:7, 1] = 1

    grid = _make_grid(n_days, 2, open_adj, close_adj, suspended=suspended, amount=amount)
    feats, _, max_err = compute_feature_and_control_matrices(grid)
    assert max_err < 1e-9
    # 第 20 天（索引 20），窗口覆盖 1..20 共 20 天
    assert np.isclose(feats["intraday_support_20"][20, 0], 5.0 / 20.0, atol=1e-12)
    assert np.isnan(feats["ov_ret_20"][20, 1])
    assert np.isnan(feats["intraday_support_20"][20, 1])
