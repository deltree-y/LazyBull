"""按模型实收列、原榜与同报告期披露时钟统计股票日及去重报告。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from scripts.v2_p7.a20_earnings_events import KEY, latest
from scripts.v2_p7.a20_earnings_lookup import serial
from scripts.v2_p7.a20_earnings_source import (
    FIELDS,
    OUT,
    ROOT,
    check_pin,
    read_json,
    sha,
    write_json,
)

WINDOWS = {
    "main": (20181126, 20251212),
    "extended": (20181126, 20261029),
    "fixed_2026": (20251231, 20261029),
}


def quantile(values: ArrayLike, p: float = 0.5) -> float | None:
    x = pd.Series(values).dropna()
    return float(x.quantile(p)) if len(x) else None


def next_open(dates: ArrayLike, calendar: np.ndarray) -> np.ndarray:
    v = np.asarray(dates, dtype=float)
    idx = calendar.searchsorted(np.nan_to_num(v, nan=99999999), side="right")
    return np.append(calendar.astype(float), np.nan)[idx]


def report_clock(family: str, calendar: np.ndarray) -> pd.DataFrame:
    ev = latest(pd.read_parquet(OUT / f"{family}_versions.parquet"))
    cols = [*KEY, "pub", "formal", "first_express"]
    by_report = ev[cols].sort_values("pub").drop_duplicates(KEY).sort_values(KEY).copy()
    next_pub = by_report.groupby("ts_code").pub.shift(-1)
    by_report["next_family_visible"] = next_open(next_pub, calendar)
    by_report["own_visible"] = next_open(by_report.pub, calendar)
    first = by_report.formal
    if family == "forecast":
        first = pd.concat([first, by_report.first_express], axis=1).min(axis=1)
    by_report["replacement_visible"] = next_open(first, calendar)
    return by_report


def episode_stats(
    exposed: pd.DataFrame, family: str, scope: str, clock: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    rename = {family + "_period": "period", family + "_days_after": "days_after"}
    used = exposed[["ts_code", "date", *rename]].rename(columns=rename)
    episodes = (
        used.groupby(KEY, sort=False)
        .agg(
            first_signal=("date", "min"),
            last_signal=("date", "max"),
            ranked_days=("date", "size"),
            last_days_after=("days_after", "max"),
        )
        .reset_index()
    )
    episodes = episodes.merge(clock, on=KEY, how="left", validate="one_to_one")
    assert episodes.replacement_visible.notna().all()
    lo, hi = WINDOWS[scope]
    start = episodes[["own_visible", "replacement_visible"]].max(axis=1)
    finish = episodes.next_family_visible
    right = finish.isna() | finish.gt(hi)
    episodes["left_truncated"] = start.lt(lo)
    episodes["right_censored"] = right
    hi_serial = serial(np.array([hi]))[0]
    episodes["clock_days_to_next_or_cut"] = np.where(right, hi_serial + 1, serial(finish)) - serial(
        start
    )
    episodes["observed_span"] = serial(episodes.last_signal) - serial(episodes.first_signal) + 1
    assert episodes.clock_days_to_next_or_cut.ge(episodes.observed_span).all()
    episodes["scope"], episodes["family"] = scope, family
    complete = episodes.loc[~right]
    return episodes, {
        "reports": len(episodes),
        "companies": episodes.ts_code.nunique(),
        "completed": len(complete),
        "right_censored": int(right.sum()),
        "left_truncated": int(episodes.left_truncated.sum()),
        "completed_clock_days_median": quantile(complete.clock_days_to_next_or_cut),
        "completed_clock_days_p90": quantile(complete.clock_days_to_next_or_cut, 0.9),
        "censored_clock_days_lower_median": quantile(
            episodes.loc[right, "clock_days_to_next_or_cut"]
        ),
        "observed_span_median": quantile(episodes.observed_span),
        "ranked_days_median": quantile(episodes.ranked_days),
    }


def summarize(
    x: pd.DataFrame, family: str, fields: list[str], mask: ArrayLike, label: str
) -> tuple[dict, list[dict], pd.DataFrame]:
    rows = x.loc[mask]
    values = rows[fields]
    effective = values.notna().any(axis=1)
    subset = rows.loc[effective]
    superseded = subset[family + "_successor"].notna()
    z = subset.loc[superseded]
    after, age, weight = (z[family + "_" + n] for n in ("days_after", "age", "weight"))
    successor, pub = z[family + "_successor"], z[family + "_pub"]
    info = {
        "family": family,
        "tier": label,
        "population": len(rows),
        "finite": len(subset),
        "superseded": len(z),
        "nonzero_when_superseded": int(z[fields].fillna(0).ne(0).any(axis=1).sum()),
        "statuses": subset[family + "_status"].value_counts().to_dict(),
        "known_source_without_formal_date": int(subset[family + "_formal"].isna().sum()),
        "newer_period_only": int(subset[family + "_newer_period_only"].sum()),
        "old_report_issued_after_first_replacement": int(pub.gt(successor).sum()),
        "old_report_issued_same_date_as_first_replacement": int(pub.eq(successor).sum()),
        "fast_and_formal_same_day_visible": int(
            (
                z[family + "_first_express"].eq(z[family + "_formal"])
                & z[family + "_formal"].lt(z.date)
            ).sum()
        ),
        "days_after_median": quantile(after),
        "days_after_p90": quantile(after, 0.9),
        "age_median": quantile(age),
        "age_p90": quantile(age, 0.9),
        "weight_median": quantile(weight),
        "weight_ge_half": int(weight.ge(0.5).sum()),
        "after_gt_90": int(after.gt(90).sum()),
        "after_gt_180": int(after.gt(180).sum()),
        "after_gt_365": int(after.gt(365).sum()),
        "all_states": rows[family + "_status"].value_counts().to_dict(),
    }
    by_column = []
    for n in fields:
        ok = subset[n].notna()
        by_column.append(
            {
                "column": n,
                "population": len(rows),
                "valid": int(ok.sum()),
                "superseded": int((ok & superseded).sum()),
                "nonzero_superseded": int((ok & superseded & subset[n].ne(0)).sum()),
            }
        )
    return info, by_column, z


def audit() -> None:
    receipt = read_json(OUT / "panel_receipt.json")
    calendar = pd.read_parquet(ROOT / "data/clean/trade_cal.parquet")
    days = np.sort(calendar.loc[calendar.is_open.astype(int).eq(1)].cal_date.astype(int).unique())
    data = OUT / "panel"
    paths = {n: data / n for n in receipt["years"]}
    for n, p in paths.items():
        check_pin(p, receipt["years"][n]["sha256"])
    annual = data / "yearend_2025.parquet"
    check_pin(annual, receipt["fixed_snapshots"]["sha256"])
    all_episodes, totals, field_rows, bounds = [], [], [], {}
    for family, fields in FIELDS.items():
        clock = report_clock(family, days)
        cols = [
            "ts_code",
            "date",
            "model_group",
            "rank",
            *fields,
            *[
                family + "_" + key
                for key in (
                    "pub",
                    "period",
                    "formal",
                    "first_express",
                    "status",
                    "days_after",
                    "successor",
                    "newer_period_only",
                    "age",
                    "weight",
                )
            ],
        ]
        roll = pd.concat(
            [pd.read_parquet(p, columns=cols) for p in paths.values()], ignore_index=True
        )
        fixed = pd.read_parquet(annual, columns=cols)
        for scope, (lo, hi) in WINDOWS.items():
            frame = fixed if scope == "fixed_2026" else roll
            x = frame.loc[frame.date.between(lo, hi)].copy()
            for n in fields:
                used = [g for g, m in receipt["models"].items() if n in m["fields"]]
                x.loc[~x.model_group.isin(used), n] = np.nan
            ranked = x["rank"].notna()
            bounds[scope] = {
                "eligible": len(x),
                "ranked": int(ranked.sum()),
                "eligible_days": x.date.nunique(),
                "ranked_days": x.loc[ranked, "date"].nunique(),
                "top20": int(x["rank"].le(20).sum()),
            }
            for tier, mask in (
                ("eligible", np.ones(len(x), dtype=bool)),
                ("ranked", ranked),
                ("top20", x["rank"].le(20).fillna(False)),
            ):
                row, by_col, old = summarize(x, family, fields, mask, tier)
                if tier == "ranked":
                    episodes, sample = episode_stats(old, family, scope, clock)
                    all_episodes.append(episodes)
                    row["episodes"] = sample
                row["scope"] = scope
                totals.append(row)
                field_rows.extend([{**g, "tier": tier, "scope": scope} for g in by_col])
    events = OUT / "carry_by_report.parquet"
    columns = OUT / "field_coverage.csv"
    pd.concat(all_episodes, ignore_index=True).to_parquet(events, index=False, compression="zstd")
    pd.DataFrame(field_rows).to_csv(columns, index=False, encoding="utf-8-sig")
    write_json(
        OUT / "exposure.json",
        {
            "bounds": bounds,
            "totals": totals,
            "reports_sha256": sha(events),
            "fields_sha256": sha(columns),
        },
    )


if __name__ == "__main__":
    audit()
