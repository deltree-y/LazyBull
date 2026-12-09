"""A2.2 从公告事件生成逐股信号，并按真实可选股票审计各财季的可复算比例。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a22_ar_clock import KEY, MAIN_END, PRE_END, asof
from scripts.v2_p7.a22_ar_source import BASE, OUT, check_pin, frozen, read_json, sha, write_json

FINANCIAL_L1 = {"480000", "490000"}
VARIANTS = ["cumulative", "annualized", "total_revenue_ratio", "closing_ratio", "including_notes"]
MATCH = ["match_"+v for v in VARIANTS]


def first_reports(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.sort_values("date", kind="stable").drop_duplicates(KEY)


def formula_stats(first: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    groups = first.groupby(group, observed=True, sort=True)
    shares = groups[MATCH].mean()
    shares["reports"] = groups.size()
    shares["companies"] = groups.ts_code.nunique()
    return shares.reset_index()


def calibration(events: pd.DataFrame) -> tuple[dict[int, str], pd.DataFrame]:
    # 口径只用首个主窗信号之前已完整可见的资料选择，收益与主窗读数均不参与。
    warmup = events.loc[events.date.le(PRE_END) & events.reason.eq("comparable")]
    stats = formula_stats(first_reports(warmup), ["quarter"]).set_index("quarter")
    scales = {}
    for q in range(1, 5):
        row = stats.loc[q]
        scales[q] = "annualized" if row.match_cumulative < .8 <= row.match_annualized else "cumulative"
    stats["chosen"] = pd.Series(scales)
    return scales, stats.reset_index()


def signal_day(data: pd.DataFrame, roster: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """信号查询严格早于当日，再对当前已发布财季和上年同季分别取数。"""
    query = data.sort_values("date", kind="stable")
    current = pd.merge_asof(query, roster.rename(columns={"date": "period_released"}).sort_values(
        "period_released", kind="stable"), left_on="date", right_on="period_released", by="ts_code",
        direction="backward", allow_exact_matches=False)
    current["period"] = current.period.fillna(0).astype("int32")
    current["prior"] = current.period - 10000
    now = asof(current, events, "period", "now_", exact=False)
    fields = ["ts_code", "period", "date", "v_ar_turn", "reason", "value", "v_date", "qualified"]
    result = asof(now, events[fields], "prior", "prev_", exact=False)
    known = result.sector.notna()
    general = known & ~result.sector.str.split(":").str[-1].isin(FINANCIAL_L1)
    nr = result.now_reason.fillna("no_visible_period")
    pr = result.prev_reason.fillna("no_same_quarter_last_year")
    reason = pd.Series("valid", index=result.index, dtype="string")
    reason = reason.mask(~result.prev_qualified.eq(True), "previous_formula_mismatch")
    reason = reason.mask(pr.ne("comparable"), "previous_" + pr)
    reason = reason.mask(~result.now_qualified.eq(True), "current_formula_mismatch")
    reason = reason.mask(nr.ne("comparable"), "current_" + nr)
    reason = reason.mask(~general, "financial_sector").mask(~known, "unknown_sector")
    result["general_sector"] = general
    result["status"] = reason
    valid = reason.eq("valid")
    result["ar_turn_yoy_log"] = np.log(result.now_value.where(valid) / result.prev_value.where(valid))
    if not np.array_equal(np.isfinite(result.ar_turn_yoy_log), valid):
        raise ValueError("A2.2 特征有限值与来源状态不符")
    return result


def run() -> None:
    frozen()
    base_pin = read_json(BASE / "panel_receipt.json")
    events = pd.read_parquet(OUT / "report_events.parquet")
    latest = pd.read_parquet(OUT / "latest_report.parquet")
    scales, warmup = calibration(events)
    warmup.to_csv(OUT / "formula_before_primary.csv", index=False)
    use_annual = events.quarter.map(scales).eq("annualized")
    events["qualified"] = events.reason.eq("comparable") & events.match_cumulative.where(
        ~use_annual, events.match_annualized)
    events["value"] = events.v_ar_turn.where(events.qualified)
    cols = ["ts_code", "period", "date", "quarter", "qualified", "value", "reason", "v_ar_turn",
            "v_date", "i_date", "b_date", "o_date", "official", "cumulative", "annualized", *MATCH]
    slim = events[cols]
    results, daily, report_rows, statuses = {}, [], [], []
    output = OUT / "panel"
    output.mkdir(exist_ok=True)
    for filename, entry in sorted(base_pin["panel"].items()):
        path = BASE / "panel" / filename
        check_pin(path, entry["sha256"])
        eligible = pd.read_parquet(path, columns=["ts_code", "trade_date", "rank", "sector", "total_mv_wan"])
        eligible["date"] = eligible.pop("trade_date").astype("int32")
        eligible["ts_code"] = eligible.ts_code.astype("string")
        result = signal_day(eligible, latest, slim)
        if len(result) != len(eligible) or result.duplicated(["date", "ts_code"]).any():
            raise ValueError(f"{filename} 逐日可选证券键有变")
        if (result.now_date.ge(result.date) | result.prev_date.ge(result.date)).any():
            raise ValueError(f"{filename} 特征中出现同日或未来披露")
        groups = result.groupby("date", sort=False)
        counts = groups.agg(eligible=("ts_code", "size"), ranked=("rank", "count"),
                            valid=("ar_turn_yoy_log", "count"), general_known=("general_sector", "sum"))
        counts["coverage"] = counts.valid / counts.eligible
        daily.append(counts.reset_index())
        main = result.loc[result.date.le(MAIN_END)]
        statuses.append(result.groupby(["date", "status"], observed=True).size().rename("rows").reset_index())
        good = main.loc[main.general_sector & main.now_reason.eq("comparable"),
                        ["date", *KEY, "sector", "now_quarter", "now_v_ar_turn", "now_cumulative",
                         "now_annualized", *["now_"+col for col in MATCH]]]
        report_rows.append(first_reports(good).rename(columns=lambda col: col.removeprefix("now_")))
        p = output / filename
        result.to_parquet(p, index=False, compression="zstd")
        results[p.name] = {"rows": len(result), "sha256": sha(p)}
    days = pd.concat(daily, ignore_index=True)
    cases = first_reports(pd.concat(report_rows, ignore_index=True))
    chosen = cases.quarter.map(scales).eq("annualized")
    cases["match_chosen"] = cases.match_cumulative.where(~chosen, cases.match_annualized)
    cases.to_parquet(OUT / "first_comparable_main_reports.parquet", index=False, compression="zstd")
    for group, filename in ((["quarter"], "formula_main_by_quarter"), (["sector"], "formula_main_by_industry")):
        validation = formula_stats(cases, group)
        picked = cases.groupby(group, observed=True).match_chosen.mean().rename("chosen_match")
        validation = validation.merge(picked.reset_index(), on=group)
        validation.to_csv(OUT / f"{filename}.csv", index=False)
    by_q = cases.groupby("quarter").match_chosen.mean().reindex(range(1, 5))
    median = float(days.loc[days.date.le(MAIN_END)].coverage.median())
    days.to_csv(OUT / "daily_coverage.csv", index=False)
    pd.concat(statuses, ignore_index=True).to_parquet(OUT / "daily_status.parquet", index=False)
    write_json(OUT / "source_gate.json", {"baseline": "A2.0", "candidate": "A2.2",
               "calibration_cutoff": PRE_END, "scales": scales, "main_report_counts": len(cases),
               "main_quarter_match": {int(k): float(v) for k, v in by_q.items()},
               "formula_pass": bool(by_q.ge(.8).all()), "main_median_coverage": median,
               "coverage_pass": median >= .5, "panel": results, "disclosure_calendar": "next_SSE_open"})


if __name__ == "__main__":
    run()
