"""组合筛选的扣非字段时钟与逐字段财报拼接。"""

from __future__ import annotations

from itertools import groupby
from operator import itemgetter

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha
from scripts.v2_p7.a_v2_step0_r3_events import EventState, with_availability

FIELDS = ["profit_dedt", "n_cashflow_act", "c_fr_sale_sg"]
MONTHS = ("0331", "0630", "0930", "1231")
CASH_SUPPORT = "profit_cash_support_to_mv"
PROFIT_AGE = "profit_dedt_field_age_days"
VERIFIED = DATA / (
    "reports/p7_a_full_source_rebuild_20261124/a_rebuild_v1/head20/"
    "p7_a_head20_daily_source_20261205/financials_verified_readback/"
    "financial_versions_with_availability.parquet"
)


def significant_profit_clock(raw: pd.DataFrame) -> pd.DataFrame:
    """同报告期同值重发不刷新字段；缺项维持最近有效状态。"""
    valid = raw.dropna(subset=["profit_dedt"]).sort_values(["_first", "_release", "end_date"])
    groups = valid.groupby(["ts_code", "end_date"], sort=False)["profit_dedt"]
    return valid.loc[valid["profit_dedt"].ne(groups.shift())]


def adjusted_growth(g: float, o: float, c: float, ocf: float) -> float:
    if not np.isfinite([g, o, c, ocf]).all():
        return np.nan
    if g > 0 and o > 0 and c > 0 and ocf > 0 or g < 0 and o < 0 and c < 0:
        return g
    if g > 0 and o < 0 and c < 0:
        return -g
    return 0.0


def quarter_id(period: str) -> int:
    return int(period[:4]) * 4 + MONTHS.index(period[4:])


def minimum_report_period(date: pd.Timestamp) -> str:
    """日历已越过定期报告发布期限后，前一报告期不再用于 1A。"""
    year, md = date.year, date.strftime("%m%d")
    if md > "1031":
        return f"{year}0930"
    if md > "0831":
        return f"{year}0630"
    if md > "0430":
        return f"{year}0331"
    return f"{year - 1}0930"


def amounts(period: int, values: dict) -> tuple:
    current = [period] if period % 4 == 0 else [period, period - 1]
    prior = [q - 4 for q in current]
    observations = [values.get(q, {}) for q in current + prior]

    def single(quarters: list[int], name: str) -> float:
        vals = [values.get(q, {}).get(name, (np.nan, ""))[0] for q in quarters]
        return vals[0] if len(vals) == 1 else vals[0] - vals[1]

    g, o, c = [single(current, name) - single(prior, name) for name in FIELDS]
    ocf = single(current, "n_cashflow_act")
    identity = "|".join(
        f"{q}:{name}:{fields[name][1]}"
        for q, fields in zip(current + prior, observations, strict=True)
        for name in FIELDS
        if name in fields
    )
    return adjusted_growth(g, o, c, ocf), identity


def apply_versions(state: dict, release: pd.Timestamp, change) -> None:
    approved = [r[5:] for r in change if r[4] == "ordinary_consolidated_cny"]
    for offset, name in enumerate(FIELDS):
        known = {r[offset] for r in approved if np.isfinite(r[offset])}
        if not known:
            continue
        value = next(iter(known)) if len(known) == 1 else np.nan
        if name not in state or not np.isfinite(value) or state[name][0] != value:
            state[name] = (value, release.strftime("%Y%m%d"))


def support_states(raw: pd.DataFrame, clock: pd.DatetimeIndex) -> pd.DataFrame:
    raw = raw.rename(columns={"code": "ts_code", "period": "end_date"})
    raw = raw.loc[raw["end_date"].str[-4:].isin(MONTHS) & raw["release"].gt(raw["end_date"])]
    visible = with_availability(raw, "release", clock, "public_at")
    pinned = pd.to_datetime(visible["first_usable_session"], format="%Y%m%d", errors="coerce")
    if not visible["_first"].eq(pinned).all():
        raise ValueError("1A 本地核验表的公开时钟与交易日历不同")
    visible["quarter"] = visible["end_date"].map(quarter_id)
    columns = ["ts_code", "_first", "_release", "quarter", "scope", *FIELDS]
    ordered = visible[columns].sort_values(columns[:4], kind="stable")
    rows = []
    for code, versions in groupby(ordered.itertuples(index=False, name=None), key=itemgetter(0)):
        values, current, last = {}, 0, None
        for effective, day in groupby(versions, key=itemgetter(1)):
            latest_release = pd.NaT
            for (release, period), change in groupby(day, key=itemgetter(2, 3)):
                latest_release = release
                current = max(current, period)
                apply_versions(values.setdefault(period, {}), release, change)
            value, identity = amounts(current, values)
            if last != (current, identity):
                period = f"{current // 4}{MONTHS[current % 4]}"
                rows.append((code, period, effective, latest_release, value, identity))
                last = current, identity
    return pd.DataFrame(
        rows,
        columns=["ts_code", "end_date", "_first", "_release", "cash_numerator", "cash_versions"],
    )


class FinancialInputs:
    def __init__(self, clock: pd.DatetimeIndex, r3: object):
        raw = r3.fundamental.by_day.rename(
            columns={
                "profit_dedt_end_date": "profit_period",
                "profit_dedt_first": "profit_first",
                "profit_dedt_release": "profit_release",
            }
        )
        profit = raw.loc[
            raw["profit_first"].eq(raw["_effective"]),
            ["ts_code", "profit_period", "profit_first", "profit_release", "profit_dedt"],
        ]
        profit = profit.rename(
            columns={
                "profit_period": "end_date",
                "profit_first": "_first",
                "profit_release": "_release",
            }
        ).drop_duplicates()
        self.profit = EventState(significant_profit_clock(profit))
        self.cash = EventState(
            support_states(pd.read_parquet(VERIFIED), clock), priority_period=False
        )
        self.hashes = {VERIFIED.relative_to(DATA).as_posix(): file_sha(VERIFIED)}

    def at(self, date: pd.Timestamp, codes: pd.Index, size: pd.Series) -> pd.DataFrame:
        profit = self.profit.at(date, codes)
        cash = self.cash.at(date, codes)
        cap = size * 10000.0
        fresh = cash["end_date"].ge(minimum_report_period(date))
        cash[CASH_SUPPORT] = cash["cash_numerator"].where(fresh) / cap.where(
            np.isfinite(cap) & cap.gt(0)
        )
        profit[PROFIT_AGE] = (date - profit["_first"]).dt.days
        return pd.concat(
            [
                profit.add_prefix("profit_evidence_"),
                cash.add_prefix("cash_evidence_"),
                profit[[PROFIT_AGE]],
                cash[[CASH_SUPPORT]],
            ],
            axis=1,
        )
