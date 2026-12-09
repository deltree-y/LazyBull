"""P7 组合筛选的日期型公告时钟与原件证据。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha
from scripts.v2_p7.a_v2_step0_r3_events import EventState, with_availability
from src.lazybull.factors.fund_portfolio import _prev_same_scope_end, _symbol_to_ts_code

HOLDER = ["holder_num_chg", "holder_num_chg_2q", "holder_freshness_days"]
FUND = [
    "fund_hold_ratio",
    "fund_hold_ratio_chg",
    "fund_count",
    "fund_count_chg",
    "fund_portfolio_freshness_days",
]


def holder_states(raw: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """当前以及两个比较期均采用信号日最近的可证版本。"""
    raw = with_availability(raw.dropna(subset=["end_date", "holder_num"]), "ann_date", calendar)
    keys = ["ts_code", "end_date", "_release", "_first"]
    clean = raw.groupby(keys, sort=False)["holder_num"].agg(["first", "nunique"]).reset_index()
    clean["holder_num"] = clean["first"].where(clean["nunique"].eq(1))
    rows = []
    for code, reports in clean.groupby("ts_code", sort=False):
        history = {}
        for effective, versions in reports.sort_values(["_first", "_release"]).groupby("_first"):
            history.update(
                {
                    period: (release, first, value)
                    for _, period, release, first, value in versions[
                        [*keys, "holder_num"]
                    ].itertuples(index=False, name=None)
                }
            )
            periods = sorted(history, reverse=True)
            latest = history[periods[0]]
            previous = [history[p] for p in periods[1:3]]
            values = [(latest[2] - v[2]) / v[2] if v[2] else np.nan for v in previous]
            baselines = [item for release, first, _ in previous for item in (release, first)]
            rows.append(
                (
                    code,
                    periods[0],
                    effective,
                    versions["_release"].iat[-1],
                    latest[2],
                    *(values + [np.nan] * (2 - len(values))),
                    *(periods[1:3] + [None] * (2 - len(previous))),
                    *latest[:2],
                    *(baselines + [pd.NaT] * (4 - len(baselines))),
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "ts_code",
            "end_date",
            "_first",
            "_release",
            "holder_num",
            *HOLDER[:2],
            "holder_prev_end",
            "holder_prev2_end",
            "holder_release",
            "holder_first",
            "holder_prev_release",
            "holder_prev_first",
            "holder_prev2_release",
            "holder_prev2_first",
        ],
    )


def fund_quarter(raw: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """季度个股汇总在首批组成披露齐备后开放，后续只换已可见的版本。"""
    raw = raw.rename(columns={"ts_code": "fund"}).dropna(subset=["symbol", "end_date", "fund"])
    raw["ts_code"] = raw["symbol"].map(_symbol_to_ts_code)
    raw = raw.dropna(subset=["ts_code"])
    members = ["ts_code", "end_date", "fund"]
    invalid = raw.loc[raw["ann_date"].isna(), ["ts_code", "end_date"]].drop_duplicates()
    visible = with_availability(raw, "ann_date", calendar)
    unknown = (
        raw[members]
        .drop_duplicates()
        .merge(visible[members].drop_duplicates(), on=members, how="left", indicator=True)
    )
    unavailable = pd.MultiIndex.from_frame(
        pd.concat(
            [
                invalid,
                unknown.loc[unknown["_merge"].eq("left_only"), ["ts_code", "end_date"]],
            ]
        ).drop_duplicates()
    )
    keys = [*members, "_release", "_first"]
    # 同基金同股票同公告的重复行完全去重，冲突的金额单独留缺证。
    visible = (
        visible.groupby(keys, sort=False)["stk_float_ratio"].agg(["first", "nunique"]).reset_index()
    )
    visible["ratio"] = visible["first"].where(visible["nunique"].eq(1))
    visible["conflict"] = visible["nunique"].gt(1)
    stock_keys = ["ts_code", "end_date"]
    visible = visible.loc[~pd.MultiIndex.from_frame(visible[stock_keys]).isin(unavailable)]
    revised = pd.MultiIndex.from_frame(
        visible.loc[visible.duplicated(members, keep=False), stock_keys]
    )
    amended = pd.MultiIndex.from_frame(visible[stock_keys]).isin(revised)
    simple = visible.loc[~amended].groupby(stock_keys, sort=False)
    summary = simple.agg(
        _first=("_first", "max"), _release=("_release", "max"), fund_count=("fund", "size")
    ).reset_index()
    summary["fund_hold_ratio"] = (
        simple["ratio"].sum(min_count=1).mask(simple["conflict"].any()).to_numpy()
    )
    rows = []
    for (code, period), bucket in visible.loc[amended].groupby(stock_keys, sort=False):
        count = bucket["fund"].nunique()
        history = {}
        for effective, versions in bucket.sort_values(["_first", "_release"]).groupby("_first"):
            for _, _, fund, release, _, _, _, ratio, conflict in versions.itertuples(
                index=False, name=None
            ):
                history[fund] = (release, ratio, conflict)
            if len(history) < count:
                continue
            entries = list(history.values())
            ratios = [item[1] for item in entries if np.isfinite(item[1])]
            ratio = sum(ratios) if ratios and not any(item[2] for item in entries) else np.nan
            rows.append((code, period, effective, max(item[0] for item in entries), ratio, count))
    return pd.concat(
        [
            summary,
            pd.DataFrame(
                rows, columns=[*stock_keys, "_first", "_release", "fund_hold_ratio", "fund_count"]
            ),
        ],
        ignore_index=True,
    )


def fund_states(quarters: pd.DataFrame) -> pd.DataFrame:
    columns = ["ts_code", "end_date", "_first", "_release", "fund_hold_ratio", "fund_count"]
    rows = []
    for code, reports in quarters[columns].groupby("ts_code", sort=False):
        history = {}
        for effective, versions in reports.sort_values(["_first", "_release"]).groupby("_first"):
            history.update({r[1]: r[2:] for r in versions.itertuples(index=False, name=None)})
            period = max(history)
            current_first, release, ratio, count = history[period]
            prev = _prev_same_scope_end(period)
            prev_first, prev_release, prev_ratio, prev_count = history.get(
                prev, (pd.NaT, pd.NaT, np.nan, np.nan)
            )
            rows.append(
                (
                    code,
                    period,
                    effective,
                    release,
                    ratio,
                    count,
                    ratio - prev_ratio,
                    count - prev_count,
                    current_first,
                    prev,
                    prev_first,
                    prev_release,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "ts_code",
            "end_date",
            "_first",
            "_release",
            "fund_hold_ratio",
            "fund_count",
            "fund_hold_ratio_chg",
            "fund_count_chg",
            "fund_first",
            "fund_prev_end",
            "fund_prev_first",
            "fund_prev_release",
        ],
    )


class DisclosureInputs:
    def __init__(self, clock: pd.DatetimeIndex, last: str):
        holder = DATA / "raw/stk_holdernumber.parquet"
        self.hashes = {holder.relative_to(DATA).as_posix(): file_sha(holder)}
        self.holder = EventState(
            holder_states(pd.read_parquet(holder), clock), priority_period=False
        )
        fund = []
        for path in sorted((DATA / "raw/fund_portfolio").glob("*.parquet")):
            if path.stem.replace("-", "") <= last:
                fund.append(fund_quarter(pd.read_parquet(path), clock))
                self.hashes[path.relative_to(DATA).as_posix()] = file_sha(path)
        self.fund = EventState(
            fund_states(pd.concat(fund, ignore_index=True)), priority_period=False
        )

    def at(self, date: pd.Timestamp, codes: pd.Index) -> pd.DataFrame:
        holder, fund = self.holder.at(date, codes), self.fund.at(date, codes)
        holder[HOLDER[-1]] = (date - holder["holder_release"]).dt.days
        fund[FUND[-1]] = (date - fund["_release"]).dt.days
        holder = holder.add_prefix("holder_evidence_").rename(
            columns={f"holder_evidence_{k}": k for k in HOLDER}
        )
        fund = fund.add_prefix("fund_evidence_").rename(
            columns={f"fund_evidence_{k}": k for k in FUND}
        )
        return pd.concat([holder, fund], axis=1)


def assert_available(frame: pd.DataFrame, date: pd.Timestamp, clock: pd.DatetimeIndex) -> None:
    """从公告日期独立计算应有交易日，检测日期型提前启用。"""
    for release, first, fields in [
        ("holder_evidence_holder_release", "holder_evidence_holder_first", HOLDER),
        ("holder_evidence_holder_prev_release", "holder_evidence_holder_prev_first", HOLDER[:1]),
        ("holder_evidence_holder_prev2_release", "holder_evidence_holder_prev2_first", HOLDER[1:2]),
        ("fund_evidence__release", "fund_evidence_fund_first", FUND),
        ("fund_evidence_fund_prev_release", "fund_evidence_fund_prev_first", FUND[1:4:2]),
    ]:
        mask = frame[release].notna()
        indexes = clock.searchsorted(frame.loc[mask, release], side="right")
        actual = frame.loc[mask, first]
        bad = actual.ne(clock.take(indexes)) | actual.gt(date)
        if bad.any():
            raise ValueError(f"{date:%Y%m%d} {bad[bad].index[0]} {fields} 日期型公告提前或时钟错误")
