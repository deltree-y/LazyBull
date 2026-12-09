"""在预定历史截面截断结构化报表，验证后来收到的资料会不会影响早期输入。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a22_ar_clock import dates_of_disclosure, source_events
from scripts.v2_p7.a22_ar_source import OUT, check_pin, read_json, sha, write_json
from scripts.v2_p7.a22_ar_structured_replay import AMENDMENT
from scripts.v2_p7.a22_ar_tables import table
from scripts.v2_p7.a23_ar_filed import DEST, FEATURE, frozen_filed, signal, timeline

DAYS = [20190430, 20240430, 20261029]


def cutoff_comparison(day: int, calendar: pd.DataFrame, income: pd.DataFrame,
                      balance: pd.DataFrame) -> dict:
    # 先删除在指定时点尚未披露的行，再重新判断类型 4 的后续同期证明和期初余额。
    actual, _ = dates_of_disclosure(calendar.loc[calendar.actual_date.lt(str(day))])
    def published(raw: pd.DataFrame) -> pd.DataFrame:
        dates = raw[["ann_date", "f_ann_date"]].fillna("").max(axis=1)
        return raw.loc[dates.lt(str(day))]
    inc, _ = source_events(published(income), actual, "income", ["revenue"])
    bs, _ = source_events(published(balance), actual, "balance", ["accounts_receiv", "total_assets"])
    events, latest = timeline(inc, bs, actual, end=day-1)
    data = pd.read_parquet(DEST / "panel" / f"{day//10000}.parquet", filters=[("date", "=", day)])
    rebuilt = signal(data[["ts_code", "date", "sector"]], latest, events).set_index("ts_code").sort_index()
    ref = data.set_index("ts_code").sort_index()
    same_value = np.isclose(rebuilt[FEATURE], ref[FEATURE], rtol=0, atol=0, equal_nan=True)
    diff = ~same_value | ref.period.ne(rebuilt.period) | ref.status.ne(rebuilt.status)
    if diff.any():
        audit = ref.loc[diff, ["period", "status", FEATURE]].join(
            rebuilt.loc[diff, ["period", "status", FEATURE]], rsuffix="_cutoff")
        audit.to_csv(DEST / f"cutoff_differences_{day}.csv")
    return {"day": day, "eligible": len(ref), "valid": int(ref[FEATURE].count()),
            "value_or_availability_differences": int((~same_value).sum()),
            "status_or_period_or_value_differences": int(diff.sum())}


def run() -> None:
    frozen_filed()
    proof = read_json(OUT / "structured_replay.json")
    check_pin(AMENDMENT, proof["amendment_sha256"])
    check_pin(DEST / "panel_receipt.json", proof["generated_sha256_equal"]["as_filed/panel_receipt.json"])
    c, i, b = (table(name) for name in ("disclosure_date", "income_vip", "balancesheet_vip"))
    cases = [cutoff_comparison(day, c, i, b) for day in DAYS]
    write_json(DEST / "cutoff_verification.json", {"sample": cases,
        "cutoff_pass": all(d["status_or_period_or_value_differences"] == 0 for d in cases),
        "source_replay_sha256": sha(OUT / "structured_replay.json"), "method_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    run()
