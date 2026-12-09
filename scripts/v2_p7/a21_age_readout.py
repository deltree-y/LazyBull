"""按 A2.1 预登记的四组共同样本计算老化差、区间和资格裁决。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a21_age_sources import END, MAIN_END, OUT, check_pin, frozen, read_json, sha, write_json
from scripts.v2_p7.t6.noise import _stationary_index

AGES = ["0-30", "31-90", "91-180", ">180"]
LEVEL_KEYS = ["trade_date", "sector", "cap_band", "field_quarter"]
MATCH_KEYS = ["trade_date", "sector", "cap_band", "report_period", "report_bin"]
CELLS = ["fresh_high", "fresh_low", "old_high", "old_low"]
VERSION = ["ts_code", "field_period", "field_release"]


def age_bins(values: pd.Series) -> pd.Series:
    return pd.cut(values.astype(float), [-np.inf, 30, 90, 180, np.inf], labels=AGES)


def classify(frame: pd.DataFrame) -> pd.DataFrame:
    """在读取标签前，按当日可见字段和财季在同业同市值格内排名。"""
    data = frame.copy()
    data["field_bin"] = age_bins(data.field_age)
    data["report_bin"] = age_bins(data.report_age)
    data["gap"] = data.field_age - data.report_age
    capital = data.total_mv_wan.where(data.total_mv_wan.gt(0)) / 10000
    data["cap_band"] = pd.cut(capital, [0, 50, 200, 1000, np.inf], right=False,
                              labels=["<50", "50-<200", "200-<1000", ">=1000"])
    data["field_quarter"] = data.field_period.mod(10000).floordiv(100)
    data["field_quarter"] = data.field_quarter.where(data.field_quarter.isin([3, 6, 9, 12]))
    data["inv_turn"] = data.inv_turn.where(np.isfinite(data.inv_turn))
    groups = data.groupby(LEVEL_KEYS, observed=True, sort=False)["inv_turn"]
    n = groups.transform("count")
    position = (groups.rank(method="average") - 0.5) / n.where(n.ge(6))
    data["level"] = pd.Series(pd.NA, index=data.index, dtype="string")
    data.loc[position.le(1 / 3), "level"] = "low"
    data.loc[position.ge(2 / 3), "level"] = "high"
    return data


def source_counts(frame: pd.DataFrame) -> dict:
    good = frame.loc[frame.gap.notna() & frame.inv_turn.notna()]
    material = good.loc[good.gap.abs().ge(30)]
    return {
        "days": frame.trade_date.nunique(), "eligible_rows": len(frame),
        "ranked_rows": int(frame["rank"].count()), "companies": frame.ts_code.nunique(),
        "both_known": len(good), "missing_inv": int(frame.inv_turn.isna().sum()),
        "missing_table_age": int(frame.report_age.isna().sum()),
        "same": int(good.gap.eq(0).sum()), "field_older": int(good.gap.gt(0).sum()),
        "field_younger": int(good.gap.lt(0).sum()), "gap_abs_ge30": len(material),
        "material_older": int(material.gap.gt(0).sum()), "material_younger": int(material.gap.lt(0).sum()),
        "material_top20": int(material["rank"].le(20).sum()),
        "material_companies": material.ts_code.nunique(),
        "material_reports": len(material[VERSION[:2]].drop_duplicates()),
        "material_versions": len(material[VERSION].drop_duplicates()),
        "material_years": material.trade_date.str[:4].nunique(),
        "reports": len(good[VERSION[:2]].drop_duplicates()), "versions": len(good[VERSION].drop_duplicates()),
        "field_over180": int(good.field_age.gt(180).sum()),
        "over180_table_le30": int((good.field_age.gt(180) & good.report_age.le(30)).sum()),
    }


def matched(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每个单元只用四组同时存在的样本，返回均值、权重及贡献的逐股键。"""
    valid = data.neutral_return.notna() & data.level.notna() & data.report_bin.notna()
    keep = valid & (data.field_age.le(30) | data.field_age.gt(90))
    rows = data.loc[keep, [*MATCH_KEYS, *VERSION, "field_age", "level", "neutral_return"]].copy()
    rows["cell"] = np.where(rows.field_age.le(30), "fresh_", "old_") + rows.level
    groups = rows.groupby([*MATCH_KEYS, "cell"], observed=True)["neutral_return"]
    means = groups.mean().unstack("cell").reindex(columns=CELLS)
    counts = groups.size().unstack("cell").reindex(columns=CELLS)
    complete = means.notna().all(axis=1)
    cells = means.loc[complete].copy()
    cells["weight"] = counts.loc[complete].min(axis=1)
    for field in CELLS:
        cells[f"n_{field}"] = counts.loc[complete, field].astype("int32")
    cells["fresh_spread"] = cells.fresh_high - cells.fresh_low
    cells["old_spread"] = cells.old_high - cells.old_low
    cells["diff"] = cells.fresh_spread - cells.old_spread
    cells = cells.reset_index()
    members = rows.merge(cells[MATCH_KEYS], on=MATCH_KEYS, how="inner", validate="many_to_one")
    return cells, members


def daily_spreads(cells: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    metrics = ["fresh_spread", "old_spread", "diff"]
    weights = cells.groupby("trade_date").weight.sum()
    total = cells[metrics].mul(cells.weight, axis=0).groupby(cells.trade_date).sum()
    daily = total.div(weights, axis=0).reindex(dates)
    daily["weight"] = weights.reindex(dates, fill_value=0)
    daily["matched_groups"] = cells.groupby("trade_date").size().reindex(dates, fill_value=0)
    return daily.rename_axis("trade_date")


def interval(series: pd.Series) -> dict:
    values = series.to_numpy(dtype=float)
    valid = np.isfinite(values)
    blocks = len(np.unique(np.flatnonzero(valid) // 21))
    result = {"dates": len(values), "supported_days": int(valid.sum()), "blocks_with_support": blocks,
              "mean": float(values[valid].mean()) if valid.any() else None,
              "ci90": None, "draws": 0}
    if blocks < 10:
        return result
    rng = np.random.default_rng(20261208)
    draws = values[_stationary_index(rng=rng, size=2000, days=len(values), block=21)]
    counts = np.isfinite(draws).sum(axis=1)
    estimates = np.nansum(draws, axis=1)[counts > 0] / counts[counts > 0]
    result.update(ci90=np.quantile(estimates, [0.05, 0.95]).tolist(), draws=len(estimates))
    return result


def descriptive(data: pd.DataFrame) -> pd.DataFrame:
    rows = data.loc[data.level.notna() & data.neutral_return.notna()]
    means = rows.groupby(["trade_date", "field_bin", "level"], observed=True).neutral_return.mean()
    daily = means.unstack("level").reindex(columns=["high", "low"]).dropna()
    daily["high_minus_low"] = daily.high - daily.low
    return daily.groupby("field_bin", observed=True).agg(
        high=("high", "mean"), low=("low", "mean"), high_minus_low=("high_minus_low", "mean"),
        days=("high_minus_low", "count")).reset_index()


def analyse_window(frame: pd.DataFrame, left: str, end: str, name: str) -> dict:
    data = frame.loc[frame.trade_date.between(left, end)]
    source = source_counts(data)
    dates = sorted(data.trade_date.unique())
    matured = data.loc[data.maturity.le(end) & data.maturity_status.eq("mature")]
    cells, members = matched(matured)
    daily = daily_spreads(cells, dates)
    effect = interval(daily["diff"])
    source_gate = bool(source["material_reports"] >= 100 and source["material_years"] >= 3)
    economic_gate = bool(effect["ci90"] is not None and effect["ci90"][0] > 0 and effect["mean"] > 0)
    descriptive(matured).to_csv(OUT / f"{name}_age_spreads.csv", index=False)
    cells.to_parquet(OUT / f"{name}_matched_cells.parquet", index=False)
    members.to_parquet(OUT / f"{name}_matched_members.parquet", index=False)
    daily.to_csv(OUT / f"{name}_daily.csv")
    buckets = data.groupby(["report_bin", "field_bin"], observed=True).size().rename("rows")
    buckets.to_csv(OUT / f"{name}_age_grid.csv")
    by_year = daily.groupby(daily.index.str[:4])["diff"].agg(["mean", "count"])
    by_year.to_csv(OUT / f"{name}_year_effect.csv")
    contributed = {}
    for cell in CELLS:
        subset = members.loc[members.cell.eq(cell)]
        contributed[cell] = {"rows": len(subset), "companies": subset.ts_code.nunique(),
                             "reports": len(subset[VERSION[:2]].drop_duplicates()),
                             "versions": len(subset[VERSION].drop_duplicates())}
    return {"start": left, "end": end, "source": source, "mature_rows": len(matured),
            "censored_rows": int(data.maturity.gt(end).sum()),
            "missing_endpoint_rows": int((data.maturity.le(end) & data.maturity_status.ne("mature")).sum()),
            "unknown_sector": int(data.sector.isna().sum()), "unknown_size": int(data.cap_band.isna().sum()),
            "rank_extremes": int(data.level.notna().sum()), "matched_cells": len(cells),
            "members": contributed, "effect": effect,
            "fresh_spread": float(daily.fresh_spread.mean()) if daily.fresh_spread.notna().any() else None,
            "old_spread": float(daily.old_spread.mean()) if daily.old_spread.notna().any() else None,
            "source_gate": source_gate, "age_gate": economic_gate}


def run() -> None:
    frozen()
    receipt = read_json(OUT / "panel_receipt.json")
    frames = []
    for filename, details in sorted(receipt["panel"].items()):
        path = OUT / "panel" / filename
        check_pin(path, details["sha256"])
        frames.append(classify(pd.read_parquet(path)))
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(["ts_code", "trade_date"]).any():
        raise ValueError("A2.1 样本主键重复")
    first = frame.trade_date.min()
    main = analyse_window(frame, first, MAIN_END, "primary")
    extended = analyse_window(frame, first, END, "extended")
    later = analyse_window(frame, min(frame.trade_date[frame.trade_date.gt(MAIN_END)]), END, "later")
    annual = []
    for year, group in frame.groupby(frame.trade_date.str[:4]):
        annual.append({"year": year, **source_counts(group)})
    pd.DataFrame(annual).to_csv(OUT / "source_by_year.csv", index=False)
    differences = frame.loc[frame.gap.fillna(0).ne(0)].sort_values(["trade_date", "ts_code"])
    differences.drop_duplicates([*VERSION, "report_release"]).drop(
        columns=["maturity", "maturity_status", "neutral_return"]).to_parquet(
            OUT / "disagreement_versions.parquet", index=False)
    decision = {"control": "A2.0", "candidate": "A2.1", "primary": main, "extended": extended,
                "after_primary": later, "retrain": main["source_gate"] and main["age_gate"],
                "panel_receipt_sha256": sha(OUT / "panel_receipt.json"),
                "method_sha256": sha(Path(__file__))}
    write_json(OUT / "decision.json", decision)


if __name__ == "__main__":
    run()
