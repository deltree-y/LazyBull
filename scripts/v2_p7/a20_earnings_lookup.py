"""对任意证券日查询最近已知公告，以自然日年龄生成独立复算的六列模型输入。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a20_earnings_events import latest
from scripts.v2_p7.a20_earnings_source import EX, FC, OUT, R3, ROOT, check_pin, read_json

PER_DAY = 100_000_000
DATES = pd.date_range("19800101", "20401231", freq="D")
DAY_ORIGIN = 19800101
DAY_MAP = np.full(20401232 - DAY_ORIGIN + 1, np.nan)
DAY_MAP[DATES.year * 10000 + DATES.month * 100 + DATES.day - DAY_ORIGIN] = DATES.to_numpy(
    dtype="datetime64[D]"
).astype(int)


def serial(values: np.ndarray) -> np.ndarray:
    raw = np.asarray(values, dtype=float)
    index = np.where(np.isfinite(raw), raw, 0).astype(np.int32) - DAY_ORIGIN
    return DAY_MAP[np.where((index >= 0) & (index < len(DAY_MAP) - 1), index, -1)]


class EventLookup:
    def __init__(self, events: pd.DataFrame, calendar: np.ndarray, columns: list[str]) -> None:
        rows = latest(events).sort_values(["ts_code", "pub"], kind="stable").copy()
        self.codes = pd.Index(rows.ts_code.unique())
        self.combined = self.codes.get_indexer(rows.ts_code) * PER_DAY + rows.pub.to_numpy(
            dtype="int64"
        )
        self.code_ids = self.combined // PER_DAY
        pos = calendar.searchsorted(rows.pub.to_numpy(), side="right")
        rows["first"] = np.append(calendar, 0)[pos]
        self.columns = columns
        self.values = {
            n: rows[n].to_numpy(dtype=float, na_value=np.nan)
            for n in ["period", "pub", "first", *columns]
        }

    def positions(self, codes: pd.Series, dates: np.ndarray) -> np.ndarray:
        if not len(self.combined):
            return np.full(len(dates), -1, dtype="int64")
        ids = self.codes.get_indexer(codes)
        pos = np.searchsorted(self.combined, ids * PER_DAY + dates, side="left") - 1
        return np.where(
            (ids >= 0) & (pos >= 0) & (self.code_ids[np.maximum(pos, 0)] == ids), pos, -1
        )

    def take(self, positions: np.ndarray, field: str) -> np.ndarray:
        if not len(self.values[field]):
            return np.full(len(positions), np.nan)
        return np.where(positions >= 0, self.values[field][np.maximum(positions, 0)], np.nan)


class EarningsSources:
    def __init__(self) -> None:
        pin = read_json(OUT / "events_receipt.json")
        for n, h in pin["files"].items():
            check_pin(OUT / n, h)
        cal = ROOT / "data/clean/trade_cal.parquet"
        check_pin(cal, read_json(R3 / "inputs/identity.json")["calendar_sha256"])
        dates = pd.read_parquet(cal)
        calendar = np.sort(
            dates.loc[pd.to_numeric(dates.is_open).eq(1)].cal_date.astype(int).unique()
        )
        self.sources = {}
        for family, fields in (("forecast", FC), ("express", EX)):
            entries = pd.read_parquet(OUT / f"{family}_versions.parquet")
            self.sources[family] = EventLookup(
                entries, calendar, [*fields, "formal", "first_express", "conflict"]
            )
        formal = pd.read_parquet(OUT / "formal_dates.parquet").rename(columns={"formal": "pub"})
        self.formal = EventLookup(formal, calendar, [])

    def query(
        self, frame: pd.DataFrame, half_life: float = 120.0, *, details: bool = False
    ) -> pd.DataFrame:
        dates = frame.date.to_numpy(dtype="int32")
        days = serial(dates)
        values = {}
        for family, fields in (("forecast", FC), ("express", EX)):
            source = self.sources[family]
            pos = source.positions(frame.ts_code, dates)
            pub = source.take(pos, "pub")
            age = days - serial(pub)
            weight = np.exp2(-age / half_life)
            for f in fields:
                raw = source.take(pos, f)
                values[f] = raw * weight
                if details:
                    values["raw_" + f] = raw
            if details:
                for n in ("pub", "period", "first", "formal", "first_express", "conflict"):
                    values[family + "_" + n] = source.take(pos, n)
                values[family + "_age"], values[family + "_weight"] = age, weight
        if details:
            values["latest_formal_period"] = self.formal.take(
                self.formal.positions(frame.ts_code, dates), "period"
            )
        return pd.DataFrame(values, index=frame.index)


def supersession(frame: pd.DataFrame, family: str) -> pd.DataFrame:
    pub, formal = frame[family + "_pub"], frame[family + "_formal"]
    has_formal = formal.lt(frame.date)
    fast = frame[family + "_first_express"]
    has_fast = fast.lt(frame.date) if family == "forecast" else pd.Series(False, index=frame.index)
    first = formal.where(has_formal)
    first = first.mask(has_fast & (~has_formal | fast.lt(formal)), fast)
    known = pub.notna()
    status = np.select(
        [~known, has_fast & has_formal, has_fast, has_formal, formal.isna()],
        ["no_source", "express_and_formal", "express_only", "formal_only", "formal_date_unknown"],
        default="no_same_period_successor_yet",
    )
    other = frame.latest_formal_period.gt(frame[family + "_period"]) & known & first.isna()
    return pd.DataFrame(
        {
            family + "_status": status,
            family + "_successor": first,
            family + "_days_after": serial(frame.date) - serial(first),
            family + "_newer_period_only": other,
        },
        index=frame.index,
    )
