"""从签名公告投影和资格名单逐证券日核对两类时钟，保留无榜日与固定模型。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a20_earnings_lookup import EarningsSources, supersession
from scripts.v2_p7.a20_earnings_matrix import add, compare, models, precision
from scripts.v2_p7.a20_earnings_source import (
    BASE,
    EX,
    FC,
    FIELDS,
    OUT,
    POOL,
    R3,
    YEAR,
    check_pin,
    frozen,
    read_json,
    sha,
    write_json,
)
from scripts.v2_p7.a21_age_sources import qualification
from scripts.v2_p7.a_v2_step0_r3_inputs import frame_path
from src.lazybull.v2.common.freshness import apply_event_freshness_decay


def clocks() -> tuple[dict, dict, pd.DataFrame]:
    dates = {}
    for segment in read_json(BASE / "input_inventory.json")["segments"]:
        where = BASE / "scores/maintenance/rolling" / segment["segment"]
        rec = read_json(where / "receipt.json")
        check_pin(BASE / "models/maintenance" / rec["group"] / "receipt.json", rec["models_sha256"])
        assert set(rec["dates"]).isdisjoint(dates) and rec["dates"] == segment["dates"]
        dates.update({d: (rec["group"], pin) for d, pin in rec["day_sources"].items()})
    pin = read_json(YEAR / "scores/receipt.json")
    check_pin(YEAR / "fit/receipt.json", pin["models_sha256"])
    check_pin(YEAR / "scores/full.parquet", pin["files"]["full.parquet"])
    fixed = pd.read_parquet(YEAR / "scores/full.parquet", columns=["trade_date", "ts_code", "rank"])
    assert not fixed.duplicated(["trade_date", "ts_code"]).any() and pin["asof"] == "20251231"
    for day, value in pin["day_sources"].items():
        for key in ("announcements", "eligible_rows", "qualification"):
            assert value[key] == dates[day][1][key]
    return dates, pin, fixed


def as_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.year * 10000 + series.dt.month * 100 + series.dt.day
    return pd.to_numeric(series, errors="raise")


def build() -> None:
    frozen()
    dates, fixed, fixed_ranks = clocks()
    original_ranks, rank_pins = qualification()
    inputs, models_used = EarningsSources(), models()
    assert {v["half_life"] for v in models_used.values()} == {120.0}
    rec = read_json(POOL / "panel_receipt.json")
    target = OUT / "panel"
    target.mkdir(exist_ok=True)
    receipt = {
        "models": models_used,
        "years": {},
        "fixed_snapshots": {},
        "rank_file_hashes": rank_pins,
        "pool": sha(POOL / "panel_receipt.json"),
    }
    rename = {
        a + "_" + b: a + "_" + c
        for a in FIELDS
        for b, c in (
            ("release", "pub"),
            ("first", "first"),
            ("end_date", "period"),
            ("ambiguity", "conflict"),
            ("freshness_days", "age"),
        )
    }
    fixed_parts = []
    fixed_checks = {}
    for name, p in rec["panel"].items():
        path = POOL / "panel" / name
        check_pin(path, p["sha256"])
        pool = pd.read_parquet(path, columns=["trade_date", "ts_code", "rank"])
        pool = pool.sort_values(["trade_date", "ts_code"], kind="stable").reset_index(drop=True)
        pool["date"] = pool.trade_date.astype("int32")
        pool["model_group"] = pool.trade_date.map({d: v[0] for d, v in dates.items()})
        assert pool.model_group.notna().all()
        frames = []
        for day, group in pool.groupby("trade_date", sort=False):
            pin = dates[day][1]
            pd.testing.assert_series_equal(
                group.set_index("ts_code")["rank"].astype("Int32"),
                original_ranks[day],
                check_exact=True,
            )
            src = frame_path(R3, day)
            check_pin(src, pin["announcements"])
            raw = pd.read_parquet(src, columns=["ts_code", *FC, *EX, *rename]).set_index("ts_code")
            assert (
                raw.index.is_unique
                and group.ts_code.isin(raw.index).all()
                and len(group) == pin["eligible_rows"]
            )
            frames.append(raw.loc[group.ts_code].reset_index(drop=True))
        archive = pd.concat(frames, ignore_index=True)
        independent = inputs.query(pool, details=True)
        out = pd.concat([pool, independent], axis=1)
        out = pd.concat([out, *[supersession(out, f) for f in FIELDS]], axis=1)
        comparisons, rounding = {}, {}
        for k, v in rename.items():
            comparisons[k] = compare(as_number(archive[k]), out[v])
        for n in FC + EX:
            comparisons["source_" + n] = compare(archive[n], out["raw_" + n])
        corrected, _ = apply_event_freshness_decay(
            archive, [f + "_freshness_days" for f in FIELDS], 120.0
        )
        for n in FC + EX:
            selected = (
                out.model_group.isin([g for g, spec in models_used.items() if n in spec["fields"]])
                & out["rank"].notna()
            )
            comparisons["model_" + n] = compare(corrected.loc[selected, n], out.loc[selected, n])
            rounding[n] = precision(
                corrected.loc[selected, n],
                out.loc[selected, n],
                out.loc[selected, "raw_" + n],
                out.loc[selected, n.split("_")[0] + "_age"],
                120.0,
            )
        keep = out.trade_date.isin(fixed["dates"])
        if keep.any():
            annual = (
                out.loc[keep]
                .drop(columns="rank")
                .merge(fixed_ranks, on=["trade_date", "ts_code"], how="left", validate="one_to_one")
            )
            annual["model_group"] = "yearend_2025"
            pd.testing.assert_frame_equal(
                annual[["trade_date", "ts_code"]],
                out.loc[keep, ["trade_date", "ts_code"]].reset_index(drop=True),
            )
            receiving = annual["rank"].notna()
            actual_fixed = corrected.loc[keep].reset_index(drop=True)
            for n in models_used["yearend_2025"]["fields"]:
                add(
                    fixed_checks,
                    n,
                    compare(actual_fixed.loc[receiving, n], annual.loc[receiving, n]),
                )
            fixed_parts.append(annual)
        out.to_parquet(target / name, index=False, compression="zstd")
        receipt["years"][name] = {
            "rows": len(out),
            "days": out.date.nunique(),
            "sha256": sha(target / name),
            "comparisons": comparisons,
            "precision": rounding,
        }
    annual = pd.concat(fixed_parts, ignore_index=True)
    assert annual["rank"].count() == len(fixed_ranks)
    assert annual.groupby("trade_date").size().to_dict() == {
        d: v["eligible_rows"] for d, v in fixed["day_sources"].items()
    }
    annual.to_parquet(target / "yearend_2025.parquet", index=False, compression="zstd")
    receipt["fixed_snapshots"] = {
        "sha256": sha(target / "yearend_2025.parquet"),
        "days": annual.date.nunique(),
        "eligible": len(annual),
        "ranked": int(annual["rank"].count()),
        "comparisons": fixed_checks,
    }
    write_json(OUT / "panel_receipt.json", receipt)


if __name__ == "__main__":
    build()
