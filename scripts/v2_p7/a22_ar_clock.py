"""A2.2 的财报公告版本、分母和期初依赖事件。所有日期为上海日期型公开时钟。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a22_ar_source import OUT, write_json
from scripts.v2_p7.a22_ar_tables import table

KEY = ["ts_code", "period"]
EVENT = [*KEY, "date"]
QUARTERS = [331, 630, 930, 1231]
PRE_END = 20181123
MAIN_END, END = 20251212, 20261029


def number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(0).astype("int32")


def normalize(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.rename(columns={"end_date": "period"}).copy()
    frame["period"] = number(frame.period)
    frame["ts_code"] = frame.ts_code.astype("string")
    return frame


def dates_of_disclosure(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dates = normalize(data)
    dates["date"] = number(dates.actual_date)
    valid = dates.loc[dates.date.ge(dates.period) & dates.period.gt(0)]
    groups = valid.groupby(KEY).date
    count = groups.nunique()
    return groups.min().rename("official").reset_index(), {
        "rows": len(data), "usable_keys": len(count), "conflicting_actual_dates": int(count.gt(1).sum()),
        "missing_or_preperiod": len(dates) - len(valid)}


def fold_versions(raw: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """每个字段独立隔离同一公告日无法分时的版本，包括同日的缺失/非缺失冲突。"""
    groups = raw.groupby(EVENT, sort=False)[fields]
    values = groups.first()
    conflict = groups.nunique(dropna=False).gt(1)
    return values.mask(conflict).join(conflict.add_suffix("_conflict")).reset_index()


def source_events(data: pd.DataFrame, calendar: pd.DataFrame, family: str,
                  fields: list[str]) -> tuple[pd.DataFrame, dict]:
    frame = normalize(data).merge(calendar, how="left", on=KEY, validate="many_to_one")
    frame["date"] = number(frame.ann_date)
    meta = {"all_rows": len(frame)}
    if family != "indicator":
        frame = frame.loc[frame.report_type.isin(["1", "4", "5"])].copy()
        actual = number(frame.f_ann_date)
        meta["different_statement_dates"] = int((actual.gt(0) & frame.date.gt(0) & actual.ne(frame.date)).sum())
        frame["date"] = np.maximum(frame.date, actual)
        # 类型 4 是以后年度发布的同期比较值。日期系在旧期或对不上后续披露的行单独隔离。
        later = calendar.assign(period=calendar.period - 10000).rename(columns={"official": "next_official"})
        frame = frame.merge(later, how="left", on=KEY, validate="many_to_one")
        corrected = frame.report_type.eq("4")
        dated = frame.next_official.notna() & frame.date.ge(frame.next_official) & frame.date.gt(frame.period+10000)
        meta["type4_raw"] = int(corrected.sum())
        meta["type4_without_later_date"] = int((corrected & ~dated).sum())
        frame = frame.loc[~corrected | dated].copy()
        frame["general"] = frame.comp_type.eq("1").astype("float64")
        fields = [*fields, "general"]
    usable = frame.date.ge(frame.period) & frame.period.gt(0)
    meta["bad_or_missing_release"] = int((~usable).sum())
    frame = frame.loc[usable].copy()
    raw_dates = frame.date.copy()
    frame["date"] = np.maximum(raw_dates, number(frame.official))
    meta["deferred_to_actual_publication"] = int(frame.date.gt(raw_dates).sum())
    for col in fields:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
    events = fold_versions(frame, fields)
    counts = events.groupby(KEY).size()
    meta.update(events=len(events), company_periods=len(counts), multiple_dated_versions=int(counts.gt(1).sum()),
                conflicting={col: int(events[f"{col}_conflict"].sum()) for col in fields})
    return events, meta


def asof(left: pd.DataFrame, right: pd.DataFrame, query_period: str, prefix: str,
         *, exact: bool = True) -> pd.DataFrame:
    """按证券、指定财季、时点查询，并保留实际采用的源日期。"""
    query = left.assign(_period=left[query_period].fillna(0).astype("int32")).sort_values("date", kind="stable")
    data = right.rename(columns={c: f"{prefix}{c}" for c in right if c not in KEY})
    data = data.rename(columns={"period": "_period"}).sort_values(f"{prefix}date", kind="stable")
    result = pd.merge_asof(query, data, left_on="date", right_on=f"{prefix}date",
                           by=["ts_code", "_period"], direction="backward", allow_exact_matches=exact)
    return result.drop(columns="_period")


def registry(sources: list[pd.DataFrame], calendar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    initial = pd.concat([calendar.rename(columns={"official": "date"})[EVENT],
                         *(x[EVENT] for x in sources)], ignore_index=True)
    first = initial.groupby(KEY, sort=False).date.min().rename("published").reset_index()
    daily = first.groupby(["ts_code", "published"], as_index=False).period.max()
    daily = daily.rename(columns={"published": "date"}).sort_values(["date", "period"], kind="stable")
    daily["period"] = daily.groupby("ts_code", sort=False).period.cummax()
    return first, daily.drop_duplicates(KEY, keep="first")


def turnover(frame: pd.DataFrame) -> pd.DataFrame:
    """在同一可见时点复算累计、年度化和仅作解释的几个会计口径。"""
    stock = (frame.b_accounts_receiv + frame.o_accounts_receiv) / 2
    quarter = frame.period.mod(10000).floordiv(100).floordiv(3)
    candidate = frame.i_revenue / stock.where(stock.gt(0))
    frame = frame.assign(quarter=quarter, average_ar=stock, cumulative=candidate, annualized=candidate*4/quarter,
                         total_revenue_ratio=frame.i_total_revenue / stock.where(stock.gt(0)),
                         closing_ratio=frame.i_revenue / frame.b_accounts_receiv.where(frame.b_accounts_receiv.gt(0)))
    with_notes = stock + (frame.b_notes_receiv + frame.o_notes_receiv) / 2
    frame["including_notes"] = frame.i_revenue / with_notes.where(with_notes.gt(0))
    frame["reason"] = np.select([
        frame.official.isna(), frame.i_date.isna() | frame.b_date.isna() | frame.o_date.isna(),
        frame.i_general.ne(1) | frame.b_general.ne(1) | frame.o_general.ne(1),
        frame.v_ar_turn_conflict.eq(True), frame.i_revenue_conflict.eq(True)
        | frame.b_accounts_receiv_conflict.eq(True) | frame.o_accounts_receiv_conflict.eq(True)
        | frame.b_total_assets_conflict.eq(True),
        frame.v_ar_turn.isna() | frame.v_ar_turn.le(0),
        frame.i_revenue.isna() | frame.i_revenue.le(0) | frame.b_accounts_receiv.isna()
        | frame.b_accounts_receiv.le(0) | frame.o_accounts_receiv.isna() | frame.o_accounts_receiv.le(0)
        | frame.b_total_assets.isna() | frame.b_total_assets.le(0),
        stock.lt(frame.b_total_assets * .0001)
    ], ["missing_disclosure_calendar", "missing_statement", "non_general_or_type_missing",
        "indicator_conflict", "statement_conflict", "indicator_missing_or_nonpositive",
        "amount_missing_or_nonpositive", "tiny_receivables"], default="comparable")
    tol = np.maximum(.01, frame.v_ar_turn.abs()*.01)
    for name in ("cumulative", "annualized", "total_revenue_ratio", "closing_ratio", "including_notes"):
        frame["match_"+name] = frame[name].sub(frame.v_ar_turn).abs().le(tol)
    return frame


def report_timeline(indicator: pd.DataFrame, income: pd.DataFrame, balance: pd.DataFrame,
                    calendar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    first, latest = registry([indicator, income, balance], calendar)
    december = balance.loc[balance.period.mod(10000).eq(1231), EVENT]
    openings = [december.assign(period=(december.period.floordiv(10000)+1)*10000+q) for q in QUARTERS]
    triggers = pd.concat([first.rename(columns={"published": "date"}), indicator[EVENT], income[EVENT],
                          balance[EVENT], *openings], ignore_index=True).drop_duplicates()
    triggers = triggers.merge(first, on=KEY, validate="many_to_one").merge(calendar, on=KEY, how="left")
    triggers = triggers.loc[triggers.date.ge(triggers.published) & triggers.date.le(END)].copy()
    triggers["opening"] = (triggers.period.floordiv(10000)-1)*10000+1231
    result = asof(triggers, indicator, "period", "v_")
    result = asof(result, income, "period", "i_")
    result = asof(result, balance, "period", "b_")
    result = asof(result, balance, "opening", "o_")
    return turnover(result), latest


def run() -> None:
    calendar, official = dates_of_disclosure(table("disclosure_date"))
    indicator, a = source_events(table("fina_indicator_vip"), calendar, "indicator",
                                 ["ar_turn", "arturn_days", "assets_turn"])
    income, b = source_events(table("income_vip"), calendar, "income", ["revenue", "total_revenue"])
    balance, c = source_events(table("balancesheet_vip"), calendar, "balance",
                               ["accounts_receiv", "notes_receiv", "total_assets"])
    states, latest = report_timeline(indicator, income, balance, calendar)
    states.to_parquet(OUT / "report_events.parquet", index=False, compression="zstd")
    latest.to_parquet(OUT / "latest_report.parquet", index=False, compression="zstd")
    write_json(OUT / "clock_receipt.json", {"calendar": official, "indicator": a, "income": b,
               "balance": c, "states": len(states), "latest_changes": len(latest)})


if __name__ == "__main__":
    run()
