"""A2.3 的公开报表复算，输入仅包含实际披露日历、利润表和资产负债表。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a22_ar_clock import (END, EVENT, KEY, MAIN_END, QUARTERS, asof,
                                        dates_of_disclosure, registry, source_events)
from scripts.v2_p7.a22_ar_panel import FINANCIAL_L1
from scripts.v2_p7.a22_ar_source import BASE, OUT, ROOT, check_pin, frozen, read_json, sha, write_json
from scripts.v2_p7.a22_ar_tables import table

FEATURE = "as_filed_ar_turn_yoy_log"
DEST = OUT / "as_filed"


def frozen_filed() -> None:
    frozen()
    for path, digest in read_json(OUT / "as_filed_freeze.json")["sha256"].items():
        check_pin(ROOT / path, digest)


def statement_value(state: pd.DataFrame) -> pd.DataFrame:
    """每个事件只用当时已发布的金额，保存其公告日期和置缺原因。"""
    data = state.copy()
    average = (data.b_accounts_receiv + data.o_accounts_receiv) / 2
    amounts = data[["i_revenue", "b_accounts_receiv", "o_accounts_receiv", "b_total_assets"]]
    invalid_amount = amounts.isna().any(axis=1) | amounts.le(0).any(axis=1)
    conflict = data[["i_revenue_conflict", "b_accounts_receiv_conflict", "o_accounts_receiv_conflict",
                     "b_total_assets_conflict"]].eq(True).any(axis=1)
    value = (data.i_revenue / average.where(average.gt(0))).round(4)
    data["reason"] = np.select([
        data.official.isna() | data.official.gt(data.date),
        data[["i_date", "b_date", "o_date"]].isna().any(axis=1),
        data[["i_general", "b_general", "o_general"]].ne(1).any(axis=1), conflict, invalid_amount,
        average.lt(data.b_total_assets * .0001), value.le(0) | ~np.isfinite(value),
    ], ["missing_disclosure_calendar", "missing_statement", "non_general_or_type_missing",
        "statement_conflict", "amount_missing_or_nonpositive", "tiny_receivables", "rounds_to_zero"],
       default="valid")
    data["value"] = value.where(data.reason.eq("valid"))
    return data[[*EVENT, "official", "i_date", "b_date", "o_date", "reason", "value"]]


def timeline(income: pd.DataFrame, balance: pd.DataFrame, actual: pd.DataFrame,
             end: int = END) -> tuple[pd.DataFrame, pd.DataFrame]:
    first, latest = registry([income, balance], actual)
    december = balance.loc[balance.period.mod(10000).eq(1231), EVENT]
    openings = [december.assign(period=(december.period // 10000+1)*10000+q) for q in QUARTERS]
    dates = pd.concat([first.rename(columns={"published": "date"}), income[EVENT], balance[EVENT],
                       *openings], ignore_index=True).drop_duplicates()
    data = dates.merge(first, on=KEY, validate="many_to_one").merge(actual, on=KEY, how="left")
    data = data.loc[data.date.between(data.published, end)].copy()
    data["opening"] = (data.period // 10000 - 1)*10000 + 1231
    data = asof(data, income, "period", "i_")
    data = asof(data, balance, "period", "b_")
    data = asof(data, balance, "opening", "o_")
    return statement_value(data), latest.loc[latest.date.le(end)]


def signal(eligible: pd.DataFrame, latest: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    roster = latest.rename(columns={"date": "publication"}).sort_values("publication", kind="stable")
    frame = pd.merge_asof(eligible.sort_values("date", kind="stable"), roster,
                          left_on="date", right_on="publication", by="ts_code", allow_exact_matches=False)
    frame["period"] = frame.period.fillna(0).astype("int32")
    frame["prior"] = frame.period - 10000
    frame = asof(frame, events, "period", "now_", exact=False)
    frame = asof(frame, events, "prior", "prev_", exact=False)
    nonfinancial = frame.sector.notna() & ~frame.sector.str.split(":").str[-1].isin(FINANCIAL_L1)
    now = frame.now_reason.fillna("no_visible_period")
    prev = frame.prev_reason.fillna("no_same_quarter_last_year")
    frame["status"] = np.select([frame.sector.isna(), ~nonfinancial, now.ne("valid"), prev.ne("valid")],
        ["unknown_sector", "financial_sector", "current_" + now, "previous_" + prev], default="valid")
    frame[FEATURE] = np.log(frame.now_value.where(frame.status.eq("valid")) / frame.prev_value)
    if not np.array_equal(np.isfinite(frame[FEATURE]), frame.status.eq("valid")):
        raise ValueError("A2.3 两份公开报表与同比输入状态不符")
    return frame


def build() -> None:
    frozen_filed()
    DEST.mkdir(exist_ok=True)
    panel = DEST / "panel"
    panel.mkdir(exist_ok=True)
    actual, _ = dates_of_disclosure(table("disclosure_date"))
    income, _ = source_events(table("income_vip"), actual, "income", ["revenue"])
    balance, _ = source_events(table("balancesheet_vip"), actual, "balance", ["accounts_receiv", "total_assets"])
    events, latest = timeline(income, balance, actual)
    events.to_parquet(DEST / "report_events.parquet", index=False, compression="zstd")
    latest.to_parquet(DEST / "latest_report.parquet", index=False, compression="zstd")
    inputs = read_json(BASE / "panel_receipt.json")["panel"]
    files, daily, statuses = {}, [], []
    for name, meta in sorted(inputs.items()):
        path = BASE / "panel" / name
        check_pin(path, meta["sha256"])
        data = pd.read_parquet(path, columns=["ts_code", "trade_date", "rank", "sector", "total_mv_wan"])
        data["date"] = data.pop("trade_date").astype("int32")
        data["ts_code"] = data.ts_code.astype("string")
        rows = signal(data, latest, events)
        if len(rows) != len(data) or rows.duplicated(["ts_code", "date"]).any():
            raise ValueError(f"{name} A2.3 的原始可选名单键不一致")
        dates = [k for k in rows if k.endswith(("_date", "_official")) or k == "publication"]
        if rows[dates].ge(rows.date, axis=0).any().any():
            raise ValueError(f"{name} 出现尚未发布的报表")
        history = rows.groupby("date").agg(eligible=("ts_code", "size"), valid=(FEATURE, "count"))
        daily.append(history.assign(coverage=history.valid/history.eligible).reset_index())
        statuses.append(rows.groupby(["date", "status"]).size().rename("rows").reset_index())
        dest = panel / name
        rows.to_parquet(dest, index=False, compression="zstd")
        files[name] = {"rows": len(rows), "sha256": sha(dest)}
    days = pd.concat(daily, ignore_index=True)
    days.to_csv(DEST / "daily_coverage.csv", index=False)
    pd.concat(statuses, ignore_index=True).to_parquet(DEST / "daily_status.parquet", index=False)
    median = float(days.loc[days.date.le(MAIN_END)].coverage.median())
    write_json(DEST / "panel_receipt.json", {"candidate": "A2.3", "baseline": "A2.0",
               "panel": files, "events": len(events), "roster": len(latest),
               "main_daily_median_coverage": median, "coverage_pass": median >= .5,
               "sources": ["disclosure_date", "income_vip", "balancesheet_vip"]})


if __name__ == "__main__":
    build()
