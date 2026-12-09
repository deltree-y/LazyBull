"""A2.3 的配对因子筛查。先按信号日原排名和公开报表分组，再接入已成熟行业超额收益。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a21_age_sources import BASE as SCORES, YEAR
from scripts.v2_p7.a22_ar_clock import END, MAIN_END
from scripts.v2_p7.a22_ar_source import BASE, OUT, check_pin, read_json, sha, write_json
from scripts.v2_p7.a23_ar_filed import DEST, FEATURE, frozen_filed
from scripts.v2_p7.t6.noise import _stationary_index

KEYS = ["date", "ts_code"]
PEERS = ["date", "sector", "cap_band", "period", "score_third"]
FIELDS = [*KEYS, "rank", "sector", "total_mv_wan", "period", "publication", "status", FEATURE]
PRIMARY = 20181126


def classify(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    size = data.total_mv_wan.where(data.total_mv_wan.gt(0)) / 10000
    data["cap_band"] = pd.cut(size, [0, 50, 200, 1000, np.inf], right=False,
                              labels=["<50", "50-<200", "200-<1000", ">=1000"])
    ranked = data.groupby("date", sort=False)["rank"].transform("count")
    rank_position = (data["rank"] - .5) / ranked.where(ranked.gt(0))
    data["score_third"] = pd.cut(rank_position.astype(float), [0, 1/3, 2/3, 1], labels=[1, 2, 3])
    groups = data.groupby(PEERS, observed=True, sort=False)[FEATURE]
    count = groups.transform("count")
    pos = (groups.rank(method="average") - .5) / count.where(count.ge(6))
    data["side"] = pd.Categorical(np.select([pos.le(1/3), pos.ge(2/3)], ["low", "high"], default="middle"),
                                  categories=["low", "high", "middle"])
    return data


def attach(scored: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    joined = scored.merge(labels, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("信号与 A2.0 收益端的证券日键不齐")
    return joined.drop(columns="_merge")


def matched(frame: pd.DataFrame, end: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = (frame.maturity_status.eq("mature") & frame.maturity.le(end)
             & np.isfinite(frame.neutral_return) & frame.side.isin(["low", "high"]))
    pool = frame.loc[valid, [*PEERS, "ts_code", "side", "neutral_return"]]
    if pool.empty:
        return pd.DataFrame(columns=[*PEERS, "high", "low", "n_high", "n_low", "weight", "spread"]), pool
    means = pool.groupby([*PEERS, "side"], observed=True).neutral_return.agg(["mean", "size"]).unstack("side")
    avg = means["mean"].reindex(columns=["high", "low"]).dropna()
    counts = means["size"].reindex(index=avg.index, columns=["high", "low"])
    cells = avg.assign(n_high=counts.high.astype(int), n_low=counts.low.astype(int),
                       weight=counts.min(axis=1).astype(int)).reset_index()
    cells["spread"] = cells.high - cells.low
    members = pool.merge(cells[PEERS], on=PEERS, validate="many_to_one")
    return cells, members


def daily_effect(cells: pd.DataFrame, dates: list[int]) -> pd.DataFrame:
    weight = cells.groupby("date").weight.sum()
    components = cells[["high", "low", "spread"]].mul(cells.weight, axis=0).groupby(cells.date).sum()
    day = components.div(weight, axis=0).reindex(dates).rename_axis("date")
    day["weight"] = weight.reindex(dates, fill_value=0)
    day["groups"] = cells.groupby("date").size().reindex(dates, fill_value=0)
    return day


def interval(series: pd.Series) -> dict:
    values = series.to_numpy(dtype=float)
    supported = np.isfinite(values)
    if not supported.any():
        return {"supported": 0, "mean": None, "ci90": None, "draws": 0}
    index = _stationary_index(rng=np.random.default_rng(20261208), size=2000, days=len(values), block=21)
    sampled = values[index]
    n = np.isfinite(sampled).sum(axis=1)
    estimates = np.nansum(sampled, axis=1)[n > 0] / n[n > 0]
    return {"supported": int(supported.sum()), "mean": float(values[supported].mean()),
            "ci90": np.quantile(estimates, [.05, .95]).tolist(), "draws": len(estimates)}


def window(frame: pd.DataFrame, start: int, end: int, name: str) -> dict:
    data = frame.loc[frame.date.between(start, end)]
    cells, members = matched(data, end)
    dest = DEST / "economic" / name
    dest.mkdir(parents=True, exist_ok=True)
    day = daily_effect(cells, sorted(data.date.unique()))
    cells.to_parquet(dest / "cells.parquet", index=False, compression="zstd")
    members.to_parquet(dest / "members.parquet", index=False, compression="zstd")
    day.to_csv(dest / "daily.csv")
    contribution = {}
    for side in ("high", "low"):
        part = members.loc[members.side.eq(side)]
        contribution[side] = {"stocks": part.ts_code.nunique(), "reports": len(part[["ts_code", "period"]].drop_duplicates()),
                              "stock_days": len(part)}
    return {"start": int(start), "end": int(end), "days": len(day), "eligible": len(data),
        "valid": int(data[FEATURE].count()), "unranked": int(data["rank"].isna().sum()),
        "unknown_sector": int(data.sector.isna().sum()), "unknown_size": int(data.cap_band.isna().sum()),
        "mature": int((data.maturity_status.eq("mature") & data.maturity.le(end)).sum()),
        "censored": int(data.maturity.gt(end).sum()), "missing_maturity": int(data.maturity.isna().sum()),
        "unusable_endpoint_within_window": int((data.maturity.le(end) & data.maturity_status.ne("mature")).sum()),
        "groups": len(cells), "contribution": contribution, "effect": interval(day.spread),
        "high_return": float(day.high.mean()) if day.high.notna().any() else None,
        "low_return": float(day.low.mean()) if day.low.notna().any() else None}


def fixed_window(row: dict, underlying: pd.DataFrame, labels: pd.DataFrame) -> dict:
    year = int(row["year"])
    folder = YEAR / "scores" if year == 2026 else SCORES / "scores/maintenance/fixed" / str(year)
    receipt = read_json(folder / "receipt.json")
    score_path = folder / "full.parquet"
    check_pin(score_path, receipt["files"][score_path.name])
    if year == 2026:
        check_pin(YEAR / "fit/receipt.json", receipt["models_sha256"])
        if receipt["asof"] != "20251231":
            raise ValueError("2026 固定窗必须使用 A2.0 年底重训版")
    dates = list(map(int, row["dates"]))
    scored = pd.read_parquet(score_path, columns=["trade_date", "ts_code", "rank"])
    scored["date"] = scored.pop("trade_date").astype("int32")
    original = underlying.loc[underlying.date.isin(dates)].drop(columns="rank")
    q = original.merge(scored, on=KEYS, how="left", validate="one_to_one")
    if q["rank"].count() != len(scored) or set(q.date) != set(dates):
        raise ValueError(f"{year} 固定评分与研究母体不符")
    data = attach(classify(q), labels.loc[labels.date.isin(dates)])
    result = window(data, dates[0], dates[-1], f"fixed_{year}")
    return {"year": year, "asof": receipt["asof"], "score_sha256": sha(score_path), **result}


def run() -> None:
    frozen_filed()
    cutoff = read_json(DEST / "cutoff_verification.json")
    check_pin(OUT / "structured_replay.json", cutoff["source_replay_sha256"])
    filed_pin = read_json(DEST / "panel_receipt.json")
    source_pass = bool(cutoff["cutoff_pass"] and filed_pin["coverage_pass"] and read_json(OUT / "source_gate.json")["formula_pass"])
    if not source_pass:
        raise ValueError("结构化财报时钟或来源尚未通过，不得作经济裁决")
    parts, targets = [], []
    earlier = read_json(BASE / "panel_receipt.json")["panel"]
    for name, pin in sorted(filed_pin["panel"].items()):
        path = DEST / "panel" / name
        check_pin(path, pin["sha256"])
        parts.append(pd.read_parquet(path, columns=FIELDS))
        old = BASE / "panel" / name
        check_pin(old, earlier[name]["sha256"])
        lab = pd.read_parquet(old, columns=["ts_code", "trade_date", "maturity", "maturity_status", "neutral_return"])
        lab["date"] = lab.pop("trade_date").astype("int32")
        lab["maturity"] = pd.to_numeric(lab.maturity, errors="coerce").astype("Int32")
        targets.append(lab)
    raw, labels = pd.concat(parts, ignore_index=True), pd.concat(targets, ignore_index=True)
    data = attach(classify(raw), labels)
    primary = window(data, PRIMARY, MAIN_END, "primary")
    extended = window(data, PRIMARY, END, "extended")
    after = window(data, int(data.loc[data.date.gt(MAIN_END), "date"].min()), END, "after_primary")
    stress = window(data, 20230508, 20240205, "historical_drawdown")
    annual = [fixed_window(row, raw, labels) for row in read_json(SCORES / "input_inventory.json")["annual"]]
    effect = primary["effect"]
    retrain = bool(effect["mean"] is not None and effect["mean"] > 0 and effect["ci90"][0] > 0)
    result = {"baseline": "A2.0", "candidate": "A2.3", "primary": primary, "extended": extended,
        "after_primary": after, "historical_drawdown": stress, "fixed": annual,
        "economic_gate": retrain, "retrain": source_pass and retrain,
        "cutoff_sha256": sha(DEST / "cutoff_verification.json"), "code_sha256": sha(Path(__file__))}
    write_json(DEST / "decision.json", result)


if __name__ == "__main__":
    run()
