"""第 0 步冻结权重重放的公告版本与年龄取证。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha
from scripts.v2_p7.a_v2_baseline_inputs import archived_day_file, day_frame, partition
from src.lazybull.factors.consensus import build_consensus_lookup_by_date
from src.lazybull.factors.consensus_revision import build_consensus_revision_lookup_by_date
from src.lazybull.factors.earnings import build_earnings_lookup_by_date
from src.lazybull.factors.express import build_express_lookup_by_date
from src.lazybull.v2.common.freshness import EVENT_FRESHNESS_TO_VALUE_COLUMNS

FAMILIES = {
    "forecast_freshness_days": "forecast",
    "express_freshness_days": "express",
    "consensus_freshness_days": "report_rc",
    "cons_revision_freshness_days": "report_rc",
}


def dependencies(columns: list[str]) -> dict[str, list[str]]:
    consumed = set(columns)
    return {
        age: [column for column in values if column in consumed]
        for age, values in EVENT_FRESHNESS_TO_VALUE_COLUMNS.items()
        if consumed.intersection(values)
    }


def values_match(target: pd.DataFrame, source: pd.DataFrame) -> pd.Series:
    """只在证实有值的字段同版时转接年龄，允许来源多保留列。"""
    actual = target.notna()
    equivalent = np.isclose(
        target.to_numpy(dtype=float, na_value=np.nan),
        source.to_numpy(dtype=float, na_value=np.nan),
        rtol=1e-6,
        atol=1e-8,
    )
    return (equivalent | ~actual).all(axis=1) & actual.any(axis=1)


def prior_source(day: str, raw: pd.DataFrame, date_key: str, inclusive: bool) -> pd.DataFrame:
    """只有日期的记录到下一交易日才可见；年龄仍从原公告自然日算。"""
    return raw.loc[raw[date_key].le(day) if inclusive else raw[date_key].lt(day)]


def indexed_result(
    lookup: dict[str, pd.DataFrame], day: str, codes: pd.Index, fields: list[str]
) -> pd.DataFrame:
    frame = lookup.get(day, pd.DataFrame(columns=["ts_code", *fields]))
    return (
        frame.set_index("ts_code", verify_integrity=True)
        .reindex(index=codes, columns=fields)
        .apply(pd.to_numeric, errors="coerce")
    )


class AnnouncementSources:
    """根据既有同日分区对齐版本，必要时使用本地原公告重建。"""

    def __init__(self, needed: dict[str, list[str]], first: str, last: str) -> None:
        self.raw: dict[str, pd.DataFrame] = {}
        self.hashes: dict[str, str] = {}
        earliest = (pd.Timestamp(first) - pd.Timedelta(days=366)).strftime("%Y%m%d")
        for family in sorted({FAMILIES[age] for age in needed}):
            files = sorted((DATA / "raw" / family).glob("*.parquet"))
            if family == "report_rc":
                files = [path for path in files if str(path.name[:4]) >= earliest[:4]]
            if not files:
                raise FileNotFoundError(f"公告年龄缺 {family} 原始分区")
            self.hashes.update(
                {path.relative_to(DATA).as_posix(): file_sha(path) for path in files}
            )
            frame = pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)
            date_key = "report_date" if family == "report_rc" else "ann_date"
            date = pd.to_datetime(frame[date_key], format="%Y%m%d", errors="coerce")
            frame[date_key] = date.dt.strftime("%Y%m%d")
            visible = frame[date_key].le(last)
            if family == "report_rc":
                visible &= frame[date_key].ge(earliest)
            self.raw[family] = frame.loc[visible].set_index("ts_code", drop=False).sort_index()

    def raw_rows(self, family: str, codes: pd.Index) -> pd.DataFrame:
        raw = self.raw[family]
        return raw.loc[codes.intersection(raw.index.unique(), sort=False)].reset_index(drop=True)

    def rebuild(
        self, family: str, day: str, codes: pd.Index, *, inclusive: bool
    ) -> dict[str, pd.DataFrame]:
        raw = self.raw_rows(FAMILIES[family], codes)
        if family == "forecast_freshness_days":
            return build_earnings_lookup_by_date(
                prior_source(day, raw, "ann_date", inclusive), [day]
            )
        if family == "express_freshness_days":
            forecasts = self.raw_rows("forecast", codes)
            return build_express_lookup_by_date(
                prior_source(day, raw, "ann_date", inclusive), [day], forecast_df=forecasts
            )
        reports = prior_source(day, raw, "report_date", inclusive)
        if family == "cons_revision_freshness_days":
            return build_consensus_revision_lookup_by_date(reports, [day])
        close = pd.read_parquet(partition("clean/daily", day), columns=["ts_code", "close"])
        return build_consensus_lookup_by_date(reports, [day], {day: close})

    def same_day_codes(self, family: str, day: str) -> pd.Index:
        return self.release_days[family].get(day, pd.Index([], dtype="str"))

    def index_release_days(self) -> None:
        self.release_days = {}
        for family, raw in self.raw.items():
            date = "report_date" if family == "report_rc" else "ann_date"
            self.release_days[family] = {
                day: pd.Index(group["ts_code"].unique())
                for day, group in raw.groupby(date, sort=False)
            }


def daily_sources(
    day: str, proof: dict[str, Any], fields: list[str]
) -> list[tuple[str, pd.DataFrame, str]]:
    primary = DATA / proof["original_source"]
    infer = DATA / "features/cs_infer" / f"{day}.parquet"
    alternate = infer if infer.is_file() else archived_day_file(day, "prelabel_mother.parquet")
    paths = dict.fromkeys(path for path in [primary, alternate] if path is not None)
    result = []
    for path in paths:
        relative = path.relative_to(DATA).as_posix()
        digest = file_sha(path)
        expected = (
            proof["original_source_sha256"] if path == primary else proof["sources"].get(relative)
        )
        if expected and expected != digest:
            raise ValueError(f"{day} 公告年龄来源发生漂移：{relative}")
        result.append((relative, day_frame(path, day, fields), digest))
    return result


def matched_ages(
    frame: pd.DataFrame,
    day_frames: list[tuple[str, pd.DataFrame, str]],
    age: str,
    values: list[str],
) -> tuple[pd.Series, pd.Series]:
    ages = pd.Series(np.nan, index=frame.index)
    origin = pd.Series("missing", index=frame.index, dtype="str")
    for source, table, _ in day_frames:
        paired = table.reindex(index=frame.index, columns=[age, *values])
        candidate = pd.to_numeric(paired[age], errors="coerce")
        valid = ages.isna() & candidate.ge(0) & values_match(frame[values], paired[values])
        ages.loc[valid] = candidate.loc[valid]
        origin.loc[valid] = source
    return ages, origin


def repair_family(
    day: str,
    frame: pd.DataFrame,
    age: str,
    values: list[str],
    found: tuple[pd.Series, pd.Series],
    sources: AnnouncementSources,
) -> pd.DataFrame:
    ages, origin = found
    has_values = frame[values].notna().any(axis=1)
    raw_day = frame.index.isin(sources.same_day_codes(FAMILIES[age], day))
    needs_raw = ages.isna() & (has_values | ~frame["in_original"])
    raw_codes = frame.index[needs_raw]
    if len(raw_codes):
        inclusive = indexed_result(
            sources.rebuild(age, day, raw_codes, inclusive=True), day, raw_codes, [age, *values]
        )
        agrees = values_match(frame.loc[raw_codes, values], inclusive[values])
        valid = (agrees | ~has_values.loc[raw_codes]) & inclusive[age].ge(0)
        proven = raw_codes[valid]
        if len(proven):
            ages.loc[proven] = inclusive.loc[proven, age]
            origin.loc[proven] = "raw_version"
    # 同日公告及研报用前一可见版本。只在已携带事件值的行补回该版本的值。
    blocked = ages.eq(0) | (ages.isna() & raw_day & has_values)
    codes = frame.index[blocked]
    if len(codes):
        strict = indexed_result(
            sources.rebuild(age, day, codes, inclusive=False), day, codes, [age, *values]
        )
        existing = codes[has_values.loc[codes]]
        if len(existing):
            frame.loc[existing, values] = strict.loc[existing, values]
        ages.loc[codes] = strict[age]
        origin.loc[codes] = np.where(
            strict[age].notna(), "prior_visible_version", "not_yet_visible"
        )
    if ages.dropna().le(0).any():
        raise ValueError(f"{day} {age} 存在无时刻证明的同日或未来公告")
    frame[age] = ages
    return pd.DataFrame(
        {
            "ts_code": frame.index,
            "trade_date": day,
            "family": age,
            "age": ages.to_numpy(),
            "source": origin.to_numpy(),
            "had_values": has_values.to_numpy(),
            "has_values": frame[values].notna().any(axis=1).to_numpy(),
            "deferred_date_only": blocked.to_numpy(),
            "in_original": frame["in_original"].to_numpy(),
        }
    )
