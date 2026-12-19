"""A2.6 隔夜与日内收益分解特征族及配对裁决逻辑定向测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a26_common import ADDED_COLUMNS, NEW_RAW
from scripts.v2_p7.a26_features import (
    compute_daily_decomp,
    compute_rolling_raw,
    standardize_mother_section,
)
from scripts.v2_p7.a26_matrices import attach_added_columns
from scripts.v2_p7.a26_readout import decide_a26, paired_block_bootstrap
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha
from scripts.v2_p7.a_v2_step0_r3_fit import keys_sha


def _synthetic_panels(n_days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = [f"202401{i + 1:02d}" for i in range(n_days)]
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    open_data = np.full((n_days, 3), 10.0, dtype="float64")
    close_data = np.full((n_days, 3), 10.0, dtype="float64")
    susp_data = np.zeros((n_days, 3), dtype="int8")

    # 000001.SZ: 每日隔夜 +1%，日内 +2%
    for t in range(1, n_days):
        open_data[t, 0] = close_data[t - 1, 0] * 1.01
        close_data[t, 0] = open_data[t, 0] * 1.02

    # 000002.SZ: 第 10 天停牌，第 11 天复牌但跳空 +10%（前一日停牌记录缺失或价格不变，且第 10 天置 NaN）
    for t in range(1, n_days):
        open_data[t, 1] = close_data[t - 1, 1] * 1.005
        close_data[t, 1] = open_data[t, 1] * 0.995
    susp_data[10, 1] = 1
    open_data[10, 1] = close_data[9, 1]
    close_data[10, 1] = close_data[9, 1]

    # 000003.SZ: 大量停牌（仅 5 天有效，用于验证 min_periods=8/16 置 NaN）
    susp_data[:, 2] = 1
    susp_data[1:6, 2] = 0
    for t in range(1, 6):
        open_data[t, 2] = 10.1
        close_data[t, 2] = 10.2

    open_df = pd.DataFrame(open_data, index=dates, columns=codes)
    close_df = pd.DataFrame(close_data, index=dates, columns=codes)
    susp_df = pd.DataFrame(susp_data, index=dates, columns=codes)
    return open_df, close_df, susp_df


def test_daily_decomp_and_rolling_raw_no_lookahead_and_suspension():
    open_df, close_df, susp_df = _synthetic_panels(30)
    r_ov, r_intra = compute_daily_decomp(open_df, close_df, susp_df)

    # 首日无上一交易日，必为 NaN
    assert r_ov.iloc[0].isna().all()
    assert r_intra.iloc[0].isna().all()

    # 停牌日严格为 NaN（严禁填 0）
    assert np.isnan(r_ov.iloc[10, 1])
    assert np.isnan(r_intra.iloc[10, 1])

    # 000001.SZ 单日精确分解
    assert r_ov.iloc[1, 0] == pytest.approx(0.01, rel=1e-12)
    assert r_intra.iloc[1, 0] == pytest.approx(0.02, rel=1e-12)

    raw = compute_rolling_raw(r_ov, r_intra)
    assert list(raw.keys()) == NEW_RAW

    # 000001.SZ 第 20 行（含前 20 日中 19 个有效日，>=16）应精确等于复利
    expected_ov_20 = (1.01**19) - 1.0
    expected_intra_20 = (1.02**19) - 1.0
    expected_intra_10 = (1.02**10) - 1.0
    assert raw["ov_ret_20"].iloc[19, 0] == pytest.approx(expected_ov_20, rel=1e-10)
    assert raw["intra_minus_ov_20"].iloc[19, 0] == pytest.approx(
        expected_intra_20 - expected_ov_20, rel=1e-10
    )
    assert raw["intra_ret_10"].iloc[19, 0] == pytest.approx(expected_intra_10, rel=1e-10)

    # 000003.SZ 有效日 < 8，10日与20日窗均必须为 NaN
    assert raw["intra_ret_10"].iloc[19, 2] != raw["intra_ret_10"].iloc[19, 2]
    assert raw["ov_ret_20"].iloc[19, 2] != raw["ov_ret_20"].iloc[19, 2]

    # 无前视检验：篡改未来日（t=25..29）价格，t=20 之前的所有特征逐位不变
    open_mod = open_df.copy()
    close_mod = close_df.copy()
    open_mod.iloc[25:] *= 2.5
    close_mod.iloc[25:] *= 0.4
    r_ov2, r_intra2 = compute_daily_decomp(open_mod, close_mod, susp_df)
    raw2 = compute_rolling_raw(r_ov2, r_intra2)
    for col in NEW_RAW:
        pd.testing.assert_frame_equal(raw[col].iloc[:25], raw2[col].iloc[:25], check_exact=True)


def test_standardize_mother_section_outputs_six_finite_columns():
    rng = np.random.default_rng(42)
    n = 60
    codes = pd.Index([f"{i:06d}.SZ" for i in range(1, n + 1)], name="ts_code")
    daily = pd.DataFrame({"tradable": np.ones(n, dtype="int8")}, index=codes)
    daily.iloc[-3:, 0] = 0
    basic = pd.DataFrame({"total_mv": np.exp(rng.uniform(12.0, 17.0, n))}, index=codes)
    raw_day = pd.DataFrame(
        {
            "intra_minus_ov_20": rng.normal(0.0, 0.05, n),
            "intra_ret_10": rng.normal(0.0, 0.03, n),
            "ov_ret_20": rng.normal(0.0, 0.04, n),
        },
        index=codes,
    )
    raw_day.iloc[0, 0] = np.nan
    ind = pd.DataFrame(
        {
            "sw_industry_code": [f"2021:L2_{i % 3}" for i in range(n)],
            "sw_l1_code": [f"2021:L1_{i % 2}" for i in range(n)],
        },
        index=codes,
    )
    out = standardize_mother_section(raw_day, daily, basic, ind)
    assert list(out.columns) == ADDED_COLUMNS
    assert out.index.equals(codes)
    arr = out.to_numpy(dtype=float)
    assert not np.isinf(arr).any()
    assert out["zscore_intra_minus_ov_20"].notna().sum() == n - 1
    assert out["zscore_intra_minus_ov_20_sz"].notna().sum() == n - 1


def test_attach_added_columns_preserves_original_column_digests():
    frame = pd.DataFrame(
        {
            "trade_date": ["20240102", "20240102", "20240103"],
            "ts_code": ["000001.SZ", "000002.SZ", "000001.SZ"],
            "feat_a": [1.25, -0.5, np.nan],
            "feat_b": [0.1, 0.2, 0.3],
            "_label": [0.02, -0.01, 0.03],
            "_weight": [1.0, 1.0, 0.9],
        }
    )
    added = pd.DataFrame(
        {
            "trade_date": ["20240102", "20240103"],
            "ts_code": ["000001.SZ", "000001.SZ"],
            **{
                col: [float(i + 1) * 0.1, float(i + 1) * -0.2]
                for i, col in enumerate(ADDED_COLUMNS)
            },
        }
    )
    orig_keys = keys_sha(frame)
    orig_a = matrix_sha(frame["feat_a"])
    orig_b = matrix_sha(frame["feat_b"])

    joined, stats = attach_added_columns(
        frame, added, ["feat_a", "feat_b"], has_label=True, has_weight=True
    )
    assert len(joined) == len(frame)
    assert keys_sha(joined) == orig_keys
    assert matrix_sha(joined["feat_a"]) == orig_a
    assert matrix_sha(joined["feat_b"]) == orig_b
    assert stats["unchanged_columns_count"] == 2
    assert stats["added_non_null"][ADDED_COLUMNS[0]] == 2
    assert np.isnan(joined.loc[1, ADDED_COLUMNS[0]])


def test_paired_block_bootstrap_and_decide_a26():
    dates = pd.bdate_range("2020-01-02", periods=260).strftime("%Y%m%d")
    base_nav = pd.DataFrame(
        {"trade_date": dates, "total_value": 1_000_000.0 * (1.0005 ** np.arange(len(dates)))}
    )
    cand_nav = pd.DataFrame(
        {"trade_date": dates, "total_value": 1_000_000.0 * (1.0010 ** np.arange(len(dates)))}
    )
    ci = paired_block_bootstrap(base_nav, cand_nav, block_days=20, repeats=200, seed=42)
    assert ci["natural_cagr_change"]["p05"] > 0.0

    annual_pass = [{"return_change": 0.01} for _ in range(5)] + [
        {"return_change": -0.01} for _ in range(3)
    ]
    main_ok = {"natural_cagr_change": 0.01, "mdd_narrow": -0.002}
    res = decide_a26(
        main_ok,
        annual_pass,
        ci,
        ci,
        {"available": True, "return": 0.20},
        0.25,
    )
    assert res["adopted"] is True
    assert res["decision"] == "ADOPT_A26"

    # 若主窗自然日年化提升不足 +0.75 pp 且回撤未收窄 >= 1.50 pp，必须拒绝
    main_fail = {"natural_cagr_change": 0.005, "mdd_narrow": 0.005}
    res_fail = decide_a26(
        main_fail,
        annual_pass,
        ci,
        ci,
        {"available": True, "return": 0.20},
        0.25,
    )
    assert res_fail["adopted"] is False
    assert res_fail["decision"] == "KEEP_A20"
