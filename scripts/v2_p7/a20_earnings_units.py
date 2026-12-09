"""用结构化快报和当时可见的同期利润表核对原始字段量纲。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a20_earnings_events import VERSION, dependency, integer, raw, versions
from scripts.v2_p7.a20_earnings_source import EX, OUT, ROOT, api_table, sha, write_json


def agreement(actual: pd.Series, comparator: pd.Series, *, currency: bool) -> dict:
    both = actual.notna() & comparator.notna()
    diff = (actual[both] - comparator[both]).abs()
    tolerance = np.maximum(1.0, 0.001 * comparator[both].abs()) if currency else 0.1
    return {
        "comparable": int(both.sum()),
        "agree": int(diff.le(tolerance).sum()),
        "median_abs_difference": float(diff.median()) if len(diff) else None,
    }


def prior_reports() -> tuple[pd.DataFrame, dict]:
    pins, batches = {}, []
    for p in sorted((ROOT / "data/raw/income").glob("*.parquet")):
        pins[p.name] = sha(p)
        x = pd.read_parquet(p)
        batches.append(x.loc[x.report_type.astype(str).eq("1")])
    x = pd.concat(batches, ignore_index=True)
    actual = pd.read_parquet(OUT / "formal_dates.parquet").rename(columns={"period": "end_date"})
    x = x.assign(end_date=integer(x.end_date)).merge(
        actual, on=["ts_code", "end_date"], how="inner", validate="many_to_one"
    )
    dates = pd.concat([integer(x.ann_date), integer(x.f_ann_date), integer(x.formal)], axis=1)
    x["ann_date"] = dates.max(axis=1)
    valid, _ = versions(x, ["n_income_attr_p"])
    return valid, pins


def audit() -> None:
    api = api_table("express_vip")
    keep = [n for n in api if n not in ("ts_code", "ann_date", "end_date", "update_flag")]
    api[keep] = api[keep].apply(pd.to_numeric, errors="raise")
    new, revisions = versions(api, keep)
    old = pd.read_parquet(OUT / "express_versions.parquet")
    joined = old.merge(
        new.drop(columns=["conflict", "update_flag"]),
        on=VERSION,
        how="outer",
        indicator=True,
        suffixes=("_raw", ""),
        validate="one_to_one",
    )
    common = joined.loc[joined._merge.eq("both")].copy()
    raw_diff = {
        n: int((~np.isclose(common[n + "_raw"], common[n], rtol=0, atol=0, equal_nan=True)).sum())
        for n in ("revenue", "yoy_net_profit", "diluted_roe")
    }
    old_income, _ = versions(raw("express", ["n_income"]), ["n_income"])
    matched = common.merge(
        old_income[VERSION + ["n_income"]], on=VERSION, validate="one_to_one", suffixes=("", "_raw")
    )
    raw_diff["n_income"] = int(
        (~np.isclose(matched.n_income_raw, matched.n_income, rtol=0, atol=0, equal_nan=True)).sum()
    )
    formal, pins = prior_reports()
    # 当日先后未知，要求上一年同期对照资料在本次快报公告日之前已经公开。
    for previous, col, dest in (
        (new, "n_income", "prior_express_income"),
        (formal, "n_income_attr_p", "prior_formal_income"),
    ):
        common = dependency(
            common.assign(prior=common.period - 10000),
            previous,
            "prior",
            col,
            dest,
            allow_same_day=False,
        )
    valid = common.yoy_net_profit.where(common.yoy_net_profit.abs().gt(1e-6))
    common["implied_growth_pct"] = (common.n_income - valid) / valid.abs() * 100
    denominator = common.or_last_year.where(common.or_last_year.abs().gt(1e-6))
    common["reported_base_growth_pct"] = (common.revenue - denominator) / denominator.abs() * 100
    groups = {}
    for name, x in (("all", common), ("2025FY", common.loc[common.period.eq(20251231)])):
        vals = x.yoy_net_profit.dropna()
        groups[name] = {
            "versions": len(x),
            "present": {n: int(x[n].count()) for n in keep},
            "profit_field_median": float(vals.median()),
            "absolute_above_1000": int(vals.abs().gt(1000).sum()),
            "income_comparison": {
                n: agreement(x.yoy_net_profit, x[n], currency=True)
                for n in ("prior_formal_income", "prior_express_income", "np_last_year")
            },
            "growth_comparison": agreement(x.implied_growth_pct, x.yoy_dedu_np, currency=False),
            "raw_profit_as_percent_vs_pct": agreement(
                x.yoy_net_profit, x.yoy_dedu_np, currency=False
            ),
            "revenue_growth_vs_reported_base": agreement(
                x[EX[0]], x.reported_base_growth_pct, currency=False
            ),
            "revenue_growth_vs_reported_pct": agreement(x[EX[0]], x.yoy_sales, currency=False),
            "revenue_denominator": agreement(x.prior_revenue, x.or_last_year, currency=True),
        }
    common.sort_values(VERSION).to_parquet(
        OUT / "express_unit_comparison.parquet", index=False, compression="zstd"
    )
    new_keys = joined.loc[joined._merge.eq("right_only"), VERSION].to_dict("records")
    write_json(
        OUT / "units.json",
        {
            "raw_vs_api": joined._merge.value_counts().to_dict(),
            "exact_raw_diff": raw_diff,
            "api_only_versions": new_keys,
            "api_versions": revisions,
            "groups": groups,
            "income_sha256": pins,
            "comparison_sha256": sha(OUT / "express_unit_comparison.parquet"),
        },
    )


if __name__ == "__main__":
    audit()
