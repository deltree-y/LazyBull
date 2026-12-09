"""A2.2 的修订倒填诊断与新旧提取批次对账，全程只读财务数据。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a22_ar_clock import KEY, MAIN_END
from scripts.v2_p7.a22_ar_source import OUT, ROOT, check_pin, read_json, sha, write_json
from scripts.v2_p7.a22_ar_tables import table

PRECISION = 0.00005 + 1e-9


def later_matches(events: pd.DataFrame) -> pd.DataFrame:
    good = events.loc[events.reason.eq("comparable")].sort_values("date", kind="stable").copy()
    fields = ["date", "cumulative", "v_ar_turn", "v_date", "i_date", "b_date", "o_date",
              "i_revenue", "b_accounts_receiv", "o_accounts_receiv"]
    first = good.drop_duplicates(KEY)[[*KEY, *fields]]
    both = good[[*KEY, *fields]].merge(first, on=KEY, suffixes=("_later", "_first"), validate="many_to_one")
    # 四位小数是返回值精度。初版至少偏离两个舍入半单位，后版本在舍入精度内重现。
    initially_off = (both.cumulative_first-both.v_ar_turn_first).abs().gt(2*PRECISION)
    later_exact = (both.cumulative_later-both.v_ar_turn_later).abs().le(PRECISION)
    unchanged_vendor = both.v_ar_turn_later.eq(both.v_ar_turn_first) & both.v_date_later.eq(both.v_date_first)
    newer_amounts = both[["i_date_later", "b_date_later", "o_date_later"]].max(axis=1).gt(both.date_first)
    result = both.loc[initially_off & later_exact & unchanged_vendor & newer_amounts
                      & both.date_later.gt(both.date_first)].drop_duplicates(KEY).copy()
    result["inside_original_tolerance"] = (result.cumulative_first-result.v_ar_turn_first).abs().le(
        np.maximum(.01, result.v_ar_turn_first.abs()*.01))
    return result


def potential_exposure(cases: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    keys = [*KEY, "date_first", "date_later", "v_ar_turn_first"]
    eligible = cases.loc[cases.inside_original_tolerance, keys]
    matches = []
    for path in sorted((OUT / "panel").glob("*.parquet")):
        cols = ["date", "ts_code", "rank", "status", "period", "prior", "now_v_ar_turn", "prev_v_ar_turn"]
        part = pd.read_parquet(path, columns=cols)
        part = part.loc[part.status.eq("valid") & part.date.le(MAIN_END)]
        for term, per, val in (("current", "period", "now_v_ar_turn"), ("prior", "prior", "prev_v_ar_turn")):
            q = part[["ts_code", "date", "rank", per, val]].rename(columns={per: "period", val: "value"})
            overlap = q.merge(eligible, on=KEY, how="inner", validate="many_to_one")
            inside = overlap.date.gt(overlap.date_first) & overlap.date.le(overlap.date_later)
            matches.append(overlap.loc[inside & overlap.value.eq(overlap.v_ar_turn_first)].assign(term=term))
    rows = pd.concat(matches, ignore_index=True)
    keys = rows.drop_duplicates(["ts_code", "date"])
    return {"primary_unique_stock_days": len(keys), "companies": keys.ts_code.nunique(),
            "top20_stock_days": int(keys["rank"].le(20).sum()),
            "distinct_reports": len(rows[KEY].drop_duplicates())}, rows


def old_batch() -> dict:
    earlier = ROOT / "data/reports/v2_a_size_specialist_20261207/upstream"
    old = earlier / "receivables_samples.parquet"
    check_pin(old, read_json(earlier / "receipt.json")["artifact"])
    before = pd.read_parquet(old)
    now = table("fina_indicator_vip")
    cols = list(before.columns)
    now = now.loc[now.end_date.isin(before.end_date.unique()), cols].drop_duplicates()
    before = before.drop_duplicates()
    rows = before.merge(now, on=cols, how="outer", indicator=True, validate="one_to_one")
    return {"archive": sha(old), "old_rows": len(before), "current_rows": len(now),
            "same_rows": int(rows._merge.eq("both").sum()), "old_only": int(rows._merge.eq("left_only").sum()),
            "new_only": int(rows._merge.eq("right_only").sum())}


def local_keys() -> pd.DataFrame:
    records = []
    for local, remote in (("fina_indicator", "fina_indicator_vip"), ("income", "income_vip")):
        src = table(remote)
        src = src.loc[src.report_type.eq("1")] if "report_type" in src else src
        by_period = dict(tuple(src[["end_date", "ts_code"]].drop_duplicates().groupby("end_date")))
        for period, group in by_period.items():
            p = ROOT / "data/raw" / local / f"{period[:4]}-{period[4:6]}-{period[6:8]}.parquet"
            old = set(pd.read_parquet(p, columns=["ts_code"]).ts_code.dropna())
            current = set(group.ts_code)
            records.append({"family": local, "period": period, "local_companies": len(old),
                            "current_companies": len(current), "in_both": len(old & current),
                            "missing_from_current": len(old-current), "current_extra": len(current-old),
                            "local_sha256": sha(p)})
    return pd.DataFrame(records)


def run() -> None:
    events = pd.read_parquet(OUT / "report_events.parquet")
    cases = later_matches(events)
    casepath = OUT / "later_reconstruction_matches.parquet"
    cases.to_parquet(casepath, index=False)
    affected, hits = potential_exposure(cases)
    hits.to_parquet(OUT / "pre_revision_signal_cases.parquet", index=False, compression="zstd")
    coverage = local_keys()
    coverage.to_csv(OUT / "local_raw_overlap.csv", index=False)
    report = {"later_matches": len(cases), "companies": cases.ts_code.nunique(),
              "original_tolerance_would_accept": int(cases.inside_original_tolerance.sum()),
              "primary_exposure": affected, "three_period_batch": old_batch(),
              "min_local_company_coverage": float((coverage.in_both/coverage.local_companies).min()),
              "code": sha(Path(__file__))}
    write_json(OUT / "revision_receipt.json", report)


if __name__ == "__main__":
    run()
