"""用逐股原始标签重算两端差，并汇总结构化报表的覆盖、报告年龄和分布。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a22_ar_clock import MAIN_END
from scripts.v2_p7.a22_ar_source import BASE, OUT, check_pin, read_json, sha, write_json
from scripts.v2_p7.a23_ar_cutoff import DAYS
from scripts.v2_p7.a23_ar_filed import DEST, FEATURE, frozen_filed
from scripts.v2_p7.a23_ar_readout import KEYS, PEERS


def age_on(frame: pd.DataFrame) -> pd.Series:
    def timestamps(series: pd.Series) -> pd.Series:
        dates = series.dropna().unique().astype(int)
        lookup = pd.Series(pd.to_datetime(dates.astype(str), format="%Y%m%d"), index=dates)
        return series.map(lookup)
    return (timestamps(frame.date)-timestamps(frame.publication)).dt.days


def profile() -> pd.DataFrame:
    frames, labels = [], []
    pins = read_json(BASE / "panel_receipt.json")["panel"]
    for name, meta in read_json(DEST / "panel_receipt.json")["panel"].items():
        p = DEST / "panel" / name
        check_pin(p, meta["sha256"])
        data = pd.read_parquet(p, columns=[*KEYS, "sector", "period", "publication", "status", FEATURE])
        data["age"] = age_on(data)
        frames.append(data)
        old = BASE / "panel" / name
        check_pin(old, pins[name]["sha256"])
        lab = pd.read_parquet(old, columns=["trade_date", "ts_code", "maturity", "maturity_status", "neutral_return"])
        lab["date"] = lab.pop("trade_date").astype("int32")
        labels.append(lab)
    frame = pd.concat(frames, ignore_index=True)
    main = frame.loc[frame.date.le(MAIN_END)]
    status = main.groupby("status").size().rename("stock_days")
    status.to_csv(DEST / "primary_status.csv")
    sector = main.groupby("sector", dropna=False).agg(eligible=("ts_code", "size"), valid=(FEATURE, "count"))
    sector.assign(coverage=sector.valid/sector.eligible).to_csv(DEST / "primary_industry_coverage.csv")
    cols = ["sample", "eligible", "valid", "age_p10", "age_median", "age_p90", "signal_p01", "signal_median", "signal_p99"]
    rows = []
    for sample, subset in [("primary", main), *((str(d), frame.loc[frame.date.eq(d)]) for d in DAYS)]:
        good = subset.loc[subset[FEATURE].notna()]
        rows.append([sample, len(subset), len(good), *good.age.quantile([.1, .5, .9]).tolist(),
                     *good[FEATURE].quantile([.01, .5, .99]).tolist()])
    pd.DataFrame(rows, columns=cols).to_csv(DEST / "feature_profile.csv", index=False)
    return pd.concat(labels, ignore_index=True).set_index(KEYS)


def from_members(folder: str, result: dict, truth: pd.DataFrame) -> dict:
    base = DEST / "economic" / folder
    members = pd.read_parquet(base / "members.parquet")
    reference = truth.reindex(pd.MultiIndex.from_frame(members[KEYS]))
    if members.duplicated(KEYS).any() or not reference.maturity_status.eq("mature").all():
        raise ValueError(f"{folder} 逐股配对键或成熟标签异常")
    if not pd.to_numeric(reference.maturity).le(result["end"]).all():
        raise ValueError(f"{folder} 使用了窗后成熟的标签")
    np.testing.assert_array_equal(members.neutral_return, reference.neutral_return)
    sides = members.groupby([*PEERS, "side"], observed=True).neutral_return.agg(["count", "sum"])
    high, low = (sides.xs(side, level="side") for side in ("high", "low"))
    gap = high["sum"]/high["count"] - low["sum"]/low["count"]
    weights = np.minimum(high["count"], low["count"])
    independent = (gap*weights).groupby(level="date").sum()/weights.groupby(level="date").sum()
    daily = pd.read_csv(base / "daily.csv", index_col="date").spread
    np.testing.assert_allclose(independent.reindex(daily.index), daily, rtol=0, atol=2e-14, equal_nan=True)
    np.testing.assert_allclose(independent.mean(), result["effect"]["mean"], rtol=0, atol=2e-14)
    if len(high) != result["groups"] or len(daily) != result["days"] or len(independent) != result["effect"]["supported"]:
        raise ValueError(f"{folder} 格数或交易日分母不一致")
    return {"rows": len(members), "groups": len(high), "supported_days": len(independent),
            "largest_daily_difference": float((independent-daily).abs().max()),
            "files": {p.name: sha(p) for p in sorted(base.iterdir()) if p.is_file()}}


def run() -> None:
    frozen_filed()
    decision = read_json(DEST / "decision.json")
    check_pin(DEST / "cutoff_verification.json", decision["cutoff_sha256"])
    labels = profile()
    names = ["primary", "extended", "after_primary", "historical_drawdown"]
    windows = [(name, decision[name]) for name in names] + [(f"fixed_{d['year']}", d) for d in decision["fixed"]]
    verified = {name: from_members(name, data, labels) for name, data in windows}
    write_json(DEST / "verification.json", {"candidate": "A2.3", "verified": verified,
        "profiles": {n: sha(DEST / n) for n in ("primary_status.csv", "primary_industry_coverage.csv", "feature_profile.csv")},
        "decision_sha256": sha(DEST / "decision.json"), "source_only_replay_sha256": sha(OUT / "structured_replay.json"),
        "method_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    run()
