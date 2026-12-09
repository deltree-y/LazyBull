"""A2.0 资格池归因的合成截面和交易日近邻测试。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a20_pool_layers import STATE_COLUMNS, composition_effects, similar_dates


def stocks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "industry": ["甲", "甲", "乙", "未知"],
            "size": ["小", "小", "大", "大"],
            "beta_band": ["同档"] * 4,
            "fee_return": [-0.2, 0.0, 0.2, 0.4],
        }
    )


def test_reweighting_splits_overlapping_exposures_and_retains_within_group_selection():
    pool = stocks()
    pool["industry"] = pool["size"]
    effects = composition_effects(pool, pd.Series([True, False, False, False]))
    assert effects == pytest.approx(
        {"industry": -0.1, "size": -0.1, "beta_band": 0, "within": -0.1, "difference": -0.3}
    )


def test_unknown_is_a_real_group_and_no_filter_has_zero_effect():
    pool = stocks()
    effects = composition_effects(pool, pd.Series([False, False, False, True]))
    allocated = sum(effects[k] for k in ("industry", "size", "beta_band", "within"))
    assert allocated == pytest.approx(0.3)
    assert effects["within"] == pytest.approx(0.0)
    assert all(abs(v) < 1e-12 for v in composition_effects(pool, pd.Series([True] * 4)).values())


@pytest.mark.parametrize("problem", ["empty", "alignment", "group", "return"])
def test_composition_rejects_invalid_samples(problem: str):
    pool = stocks()
    mask = pd.Series([True] * 4)
    if problem == "empty":
        mask[:] = False
    if problem == "alignment":
        mask = mask[::-1]
    if problem == "group":
        pool.loc[0, "size"] = None
    if problem == "return":
        pool.loc[0, "fee_return"] = np.nan
    with pytest.raises(ValueError):
        composition_effects(pool, mask)


def test_nearest_dates_only_use_frozen_coordinates_break_ties_and_space_the_days():
    data = pd.DataFrame(
        {
            "day": ["a", "b", "c", "d"],
            "position": [1, 15, 22, 55],
            "ret20": [0, 0, 1, 2],
            "vol20": [1] * 4,
            "breadth20": [0, 2, 3, 4],
            "later_return": [1, 9, 0, 0],
        }
    )
    scale = pd.Series([1.0, 1.0, 0.0], index=STATE_COLUMNS)
    choice = similar_dates(data, data.iloc[0], scale)
    assert choice.day.tolist() == ["a", "c", "d"]
    assert choice.distance.tolist() == [0, 1, 2]
    assert similar_dates(data.iloc[:0], data.iloc[0], scale).empty
    assert similar_dates(data, data.iloc[0], scale * 0).day.tolist() == ["a", "c", "d"]


def test_nearest_rejects_duplicate_dates_and_missing_coordinates():
    data = pd.DataFrame(
        {
            "day": ["a", "a"],
            "position": [2, 3],
            "ret20": [1.0, 2.0],
            "vol20": [1.0, 1.0],
            "breadth20": [0.4, 0.5],
        }
    )
    scale = pd.Series(1, index=STATE_COLUMNS)
    with pytest.raises(ValueError):
        similar_dates(data, data.iloc[0], scale)
    data.loc[1, ["day", "ret20"]] = ["b", np.nan]
    with pytest.raises(ValueError):
        similar_dates(data, data.iloc[0], scale)
