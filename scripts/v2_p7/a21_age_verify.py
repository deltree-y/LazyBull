"""从财报行、A2.0 样本外标签和各格原股独立复核 A2.1。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a21_age_sources import BASE, OUT, ROOT, check_pin, frozen, read_json, sha, write_json


def raw_disclosures() -> list[dict]:
    cols = ["ts_code", "end_date", "ann_date", "update_flag", "inv_turn"]
    paths = sorted((ROOT / "data/raw/fina_indicator").glob("*.parquet"))
    rows = pd.concat([pd.read_parquet(p, columns=cols) for p in paths], ignore_index=True)
    raw_cal = pd.read_parquet(ROOT / "data/raw/trade_cal.parquet")
    opened = sorted(raw_cal.loc[raw_cal.exchange.eq("SSE") & raw_cal.is_open.eq(1), "cal_date"].unique())
    dates = np.array(opened)
    results = []
    for day in ("20190430", "20240430", "20261029"):
        pan = pd.read_parquet(OUT / f"panel/{day[:4]}.parquet", filters=[("trade_date", "=", day)])
        pan = pan.set_index("ts_code")
        part = rows.loc[rows.ann_date.lt(day) & rows.ts_code.isin(pan.index)].dropna(
            subset=["ts_code", "end_date", "ann_date"]).copy()
        keys = ["ts_code", "end_date", "ann_date"]
        part["priority"] = part.update_flag.astype(str).eq("1").astype(int)
        latest_flag = part.groupby(keys, sort=False).priority.transform("max")
        part = part.loc[part.priority.eq(latest_flag)]
        grouped = part.groupby(keys, sort=False).inv_turn
        tied = pd.concat([grouped.first().rename("inv_turn"),
                          grouped.nunique(dropna=False).rename("n")], axis=1).reset_index()
        tied.loc[tied.n.ne(1), "inv_turn"] = np.nan
        ordered = tied.sort_values(keys, kind="stable")
        table = ordered.drop_duplicates("ts_code", keep="last").set_index("ts_code").reindex(pan.index)
        field = ordered.dropna(subset="inv_turn").drop_duplicates("ts_code", keep="last").set_index(
            "ts_code").reindex(pan.index)
        np.testing.assert_allclose(pan.inv_turn, field.inv_turn, equal_nan=True, atol=0, rtol=0)
        for name, ref in (("field", field), ("report", table)):
            common = ref.ann_date.notna()
            release = ref.loc[common, "ann_date"]
            first = dates[np.searchsorted(dates, release, side="right")]
            age = (pd.Timestamp(day) - pd.to_datetime(release, format="%Y%m%d")).dt.days
            for suffix, values in (("period", ref.loc[common, "end_date"]), ("release", release),
                                   ("first", first), ("age", age)):
                col = pan[f"{name}_{suffix}"]
                if not np.array_equal(col.notna(), common):
                    raise ValueError(f"{day} {name}_{suffix} 参考与研究样本缺失不一致")
                np.testing.assert_array_equal(col.loc[common].astype(int), np.asarray(values, dtype=int))
        old = pan.field_age.gt(180)
        results.append({"date": day, "companies": len(pan), "finite_field": int(field.inv_turn.count()),
                        "field_age_median": float(pan.field_age.median()), "field_over180": int(old.sum()),
                        "over180_same_age": int((old & pan.field_age.eq(pan.report_age)).sum()),
                        "over180_report_le30": int((old & pan.report_age.le(30)).sum()),
                        "different_ages": int(pan.field_age.ne(pan.report_age).sum())})
    return results


def oos_labels() -> list[dict]:
    keys = ["trade_date", "ts_code"]
    parts = [pd.read_parquet(p, columns=[*keys, "neutral_return"]) for p in sorted((OUT / "panel").glob("*.parquet"))]
    panel = pd.concat(parts, ignore_index=True).dropna(subset="neutral_return").set_index(keys)
    result = []
    groups = sorted((BASE / "oos").iterdir())
    if [p.name for p in groups] != [f"split{i:02d}" for i in range(14)]:
        raise ValueError("A2.0 样本外标签分组数量或标识异常")
    for folder in groups:
        path = folder / "full.parquet"
        proof = read_json(folder / "receipt.json")
        check_pin(path, proof["files"][path.name])
        data = pd.read_parquet(path, columns=[*keys, "_label"]).set_index(keys)
        if not data.index.is_unique:
            raise ValueError(f"{folder} A2.0 样本外标签键重复")
        both = data.join(panel, how="inner")
        if both.empty:
            raise ValueError(f"{folder} 没有可复核的样本外标签")
        np.testing.assert_allclose(both.neutral_return, both._label, rtol=3e-6, atol=1e-7)
        result.append({"group": folder.name, "rows": len(both), "hash": sha(path),
                       "max_abs": float((both.neutral_return-both._label).abs().max())})
    return result


def four_cells(name: str, expected: dict) -> dict:
    members = pd.read_parquet(OUT / f"{name}_matched_members.parquet")
    cols = ["trade_date", "sector", "cap_band", "report_period", "report_bin"]
    days: dict[str, list] = {}
    for key, group in members.groupby(cols, observed=True, sort=False):
        mean = group.groupby("cell").neutral_return.mean()
        count = group.cell.value_counts()
        if set(mean.index) != {"fresh_high", "fresh_low", "old_high", "old_low"}:
            raise ValueError(f"{name} {key} 四组有缺")
        effect = mean["fresh_high"] - mean["fresh_low"] - mean["old_high"] + mean["old_low"]
        days.setdefault(key[0], []).append((float(effect), int(count.min())))
    observed = {day: np.average([effect for effect, _ in rows], weights=[w for _, w in rows])
                for day, rows in days.items()}
    daily = pd.read_csv(OUT / f"{name}_daily.csv", dtype={"trade_date": str}).set_index("trade_date")
    series = pd.Series(observed, dtype=float).reindex(daily.index)
    np.testing.assert_allclose(series, daily["diff"], atol=1e-14, equal_nan=True)
    mean = expected["effect"]["mean"]
    if mean is None:
        assert series.isna().all()
    else:
        np.testing.assert_allclose(series.mean(), mean, atol=1e-14)
    old = members.loc[members.cell.str.startswith("old")]
    return {"actual_days": len(days), "actual_rows": len(members), "daily_grid": len(daily),
            "sectors": sorted(members.sector.unique().tolist()),
            "cap_bands": sorted(members.cap_band.dropna().unique().tolist()),
            "companies": members.ts_code.nunique(), "old_companies": old.ts_code.nunique(),
            "old_reports": len(old[["ts_code", "field_period"]].drop_duplicates())}


def run() -> None:
    frozen()
    decision = read_json(OUT / "decision.json")
    receipt = read_json(OUT / "panel_receipt.json")
    check_pin(OUT / "panel_receipt.json", decision["panel_receipt_sha256"])
    source_module = Path(__file__).with_name("a21_age_sources.py")
    if sha(source_module) != receipt["code"]["a21_age_sources.py"]:
        check_pin(OUT / "age_sources_at_panel_build.py", receipt["code"]["a21_age_sources.py"])
    for name, entry in receipt["panel"].items():
        check_pin(OUT / "panel" / name, entry["sha256"])
    checks = {name: four_cells(name, decision[key]) for name, key in (
        ("primary", "primary"), ("extended", "extended"), ("later", "after_primary"))}
    source = raw_disclosures()
    economic = oos_labels()
    market = read_json(OUT / "market_receipt.json")
    check_pin(OUT / "market_context.csv", market["table"])
    check_pin(OUT / "market_exposure.parquet", market["observations"])
    check_pin(OUT / "USDCNH_FXCM.parquet", market["fx_pin"])
    for name, digest in read_json(OUT / "inventory_receipt.json")["outputs"].items():
        check_pin(OUT / name, digest)
    names = sorted(p.name for p in OUT.iterdir() if p.is_file() and p.name != "verification.json")
    data = {"control": "A2.0", "candidate": "A2.1", "decision": sha(OUT / "decision.json"),
            "raw_rows": source, "oos_labels": economic, "matched": checks,
            "inventory": sha(OUT / "inventory_receipt.json"), "market": sha(OUT / "market_receipt.json"),
            "program": sha(Path(__file__)), "artifacts": {name: sha(OUT / name) for name in names}}
    write_json(OUT / "verification.json", data)


if __name__ == "__main__":
    run()
