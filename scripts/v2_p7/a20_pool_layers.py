"""A2.0 资格池的分组权重归因和历史同状态日期选择。"""

from itertools import combinations

import numpy as np
import pandas as pd

EXPOSURES = ("industry", "size", "beta_band")
STATE_COLUMNS = ("ret20", "vol20", "breadth20")


def composition_effects(parent: pd.DataFrame, retained: pd.Series) -> dict[str, float]:
    """在包含缺证分组的母池上，把等权收益差拆为三类权重效应与组内换股。"""
    if not parent.index.equals(retained.index) or not retained.any() or retained.isna().any():
        raise ValueError("子池与母池必须逐行对齐且至少保留一只股票")
    if parent[list(EXPOSURES)].isna().any().any():
        raise ValueError("行业、市值与贝塔的缺失值须显式归组")
    values = parent["fee_return"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("篮子收益须逐股可估值")
    use = retained.to_numpy(dtype=bool)
    means = {(): float(values.mean())}
    for count in range(1, len(EXPOSURES) + 1):
        for subset in combinations(EXPOSURES, count):
            groups = parent.groupby(list(subset), sort=False, observed=True).ngroup().to_numpy()
            group_returns = np.bincount(groups, weights=values) / np.bincount(groups)
            means[subset] = float(group_returns[groups[use]].mean())
    # 三项因子加入顺序的六种排列中，前置集合大小为 0、1、2 的边际权重。
    weights = (1 / 3, 1 / 6, 1 / 3)
    results = {}
    for dimension in EXPOSURES:
        marginal = 0.0
        for subset, start in means.items():
            if dimension in subset:
                continue
            after = tuple(d for d in EXPOSURES if d in subset or d == dimension)
            marginal += weights[len(subset)] * (means[after] - start)
        results[dimension] = marginal
    child = float(values[use].mean())
    results["within"] = child - means[EXPOSURES]
    results["difference"] = child - means[()]
    return results


def similar_dates(
    candidates: pd.DataFrame, target: pd.Series, scale: pd.Series, count: int = 5, spacing: int = 21
) -> pd.DataFrame:
    """按事前市场状态的标准化距离取近邻，在同组内间隔给定交易日数。"""
    if count <= 0 or spacing <= 0 or candidates["day"].duplicated().any():
        raise ValueError("近邻数量与间距须为正，候选日期须唯一")
    columns = list(STATE_COLUMNS)
    if not np.isfinite(scale[columns]).all() or (scale[columns] < 0).any():
        raise ValueError("分位距须为有限非负数")
    active = [c for c in columns if scale[c] > 0]
    point = target[columns].astype(float)
    if not np.isfinite(candidates[columns]).all().all() or not np.isfinite(point).all():
        raise ValueError("市场状态存在缺失值")
    offsets = candidates[active].subtract(point[active]).divide(scale[active])
    ordered = candidates.assign(distance=np.sqrt((offsets**2).sum(axis=1))).sort_values(
        ["distance", "day"], kind="stable"
    )
    selected, positions = [], []
    for row in ordered.itertuples():
        if all(abs(row.position - old) >= spacing for old in positions):
            selected.append(row.Index)
            positions.append(row.position)
            if len(selected) == count:
                break
    return ordered.loc[selected].reset_index(drop=True)
