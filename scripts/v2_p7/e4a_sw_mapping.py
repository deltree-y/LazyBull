"""隔离核验使用的 TuShare 码表与成分归一化。"""

import re
from datetime import date
from typing import Iterable

import pandas as pd

from src.lazybull.data.sw_industry_pit import build_code_table

CODE_FIELDS = ["src", "industry_code", "level", "industry_name", "index_code"]
LEVELS = ("L1", "L2", "L3")
INDEXES = ["l1_code", "l2_code", "l3_code"]
NAMES = ["l1_name", "l2_name", "l3_name"]
CLASS_CODES = ["class_l1", "class_l2", "class_l3"]
MEMBER_FIELDS = [
    *[key for pair in zip(INDEXES, NAMES) for key in pair],
    "ts_code",
    "name",
    "in_date",
    "out_date",
    "is_new",
]
MEMBER_COLUMNS = [
    *MEMBER_FIELDS,
    *CLASS_CODES,
    "vendor_in_date",
    "vendor_out_date",
    "observed_at",
    "batch_id",
    "mapping_state",
]


class SourceConflict(ValueError):
    """来源结构或交叉核对违例。"""

    def __init__(self, reason: str, rows: pd.DataFrame | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.rows = rows


def _class_code(value: object) -> str | None:
    match = re.fullmatch(r"([0-9]{1,6})(?:\.0)?", str(value))
    return match[1].zfill(6) if match else None


def _bad_parent(codes: pd.DataFrame) -> pd.Series:
    l1 = set(codes.loc[codes.level.eq("L1"), "industry_code"])
    l2 = set(codes.loc[codes.level.eq("L2"), "industry_code"])
    industry = codes.industry_code
    l1_prefix = industry.str[:2] + "0000"
    l2_prefix = industry.str[:4] + "00"
    return (
        (codes.level.eq("L1") & industry.ne(l1_prefix))
        | (codes.level.eq("L2") & (industry.ne(l2_prefix) | ~l1_prefix.isin(l1)))
        | (codes.level.eq("L3") & (~l1_prefix.isin(l1) | ~l2_prefix.isin(l2)))
    )


def normalize_codes(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    table = pd.concat([f[CODE_FIELDS] for f in frames], ignore_index=True)
    table["industry_code"] = table.industry_code.map(_class_code).astype("str")
    table = table.drop_duplicates(ignore_index=True)
    bad = (
        ~table.src.eq("SW2021")
        | ~table.level.isin(LEVELS)
        | table.industry_code.isna()
        | ~table.index_code.astype("str").str.fullmatch(r"[0-9]{6}\.SI", na=False)
        | table.industry_name.astype("str").str.strip().fillna("").eq("")
    )
    if bad.any():
        raise SourceConflict("invalid_classify_record", table.loc[bad])
    if set(table.level) != set(LEVELS):
        raise SourceConflict("empty_classify_level", table)
    bad = (
        table.duplicated(["src", "level", "industry_code"], keep=False)
        | table.duplicated(["src", "level", "index_code"], keep=False)
        | _bad_parent(table)
    )
    if bad.any():
        raise SourceConflict("classify_mapping_conflict", table.loc[bad])
    return build_code_table([table]).sort_values(["level", "industry_code"], ignore_index=True)


def code_changes(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """同层同分类码和同指数码分别对比，限制可发布的新增码。"""
    old = old.loc[old.src.eq("SW2021")]
    keys = ["src", "level", "industry_code"]
    joined = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    by_index = old.set_index(["level", "index_code"], verify_integrity=True).industry_code
    candidate = pd.MultiIndex.from_frame(joined[["level", "index_code_new"]])
    joined["previous_code_for_index"] = by_index.reindex(candidate).to_numpy()
    joined["state"] = "unchanged"
    same_key = joined["_merge"].eq("both")
    joined.loc[joined["_merge"].eq("left_only"), "state"] = "missing_code"
    joined.loc[joined["_merge"].eq("right_only"), "state"] = "added"
    renamed = joined.industry_name_old.ne(joined.industry_name_new)
    joined.loc[same_key & renamed, "state"] = "renamed"
    index_changed = joined.index_code_old.ne(joined.index_code_new)
    joined.loc[same_key & index_changed, "state"] = "index_changed"
    recoded = joined.previous_code_for_index.notna() & joined.previous_code_for_index.ne(
        joined.industry_code
    )
    joined.loc[recoded, "state"] = "recoded"
    parent_changed = recoded & (
        joined.previous_code_for_index.str[:4].ne(joined.industry_code.str[:4])
        & joined.level.eq("L3")
        | joined.previous_code_for_index.str[:2].ne(joined.industry_code.str[:2])
        & joined.level.eq("L2")
    )
    joined.loc[parent_changed, "state"] = "parent_changed"
    return joined.drop(columns="_merge")


def _date_state(value: object) -> str:
    if pd.isna(value) or value == "":
        return "missing"
    if not re.fullmatch(r"[0-9]{8}", str(value)):
        return "invalid"
    try:
        date.fromisoformat(str(value))
    except ValueError:
        return "invalid"
    return "valid"


def _join_levels(frame: pd.DataFrame, codes: pd.DataFrame) -> pd.DataFrame:
    for level, idx, name, class_code in zip(LEVELS, INDEXES, NAMES, CLASS_CODES):
        lookup = codes.loc[codes.level.eq(level)].set_index("index_code", verify_integrity=True)
        frame[class_code] = frame[idx].map(lookup.industry_code).astype("str")
        frame.loc[frame[name].ne(frame[idx].map(lookup.industry_name)), class_code] = None
    return frame


def resolve_members(raw: pd.DataFrame, codes: pd.DataFrame) -> pd.DataFrame:
    """保留每条不同的原始行，冲突证券的所有行一并隔离。"""
    frame = raw[MEMBER_FIELDS].astype("str").drop_duplicates(ignore_index=True)
    frame = _join_levels(frame, codes)
    invalid_dates = frame.in_date.map(_date_state).eq("invalid")
    incorrect_parents = frame.class_l3.str[:2].ne(frame.class_l1.str[:2]) | frame.class_l3.str[
        :4
    ].ne(frame.class_l2.str[:4])
    frame["mapping_state"] = "mapped"
    frame.loc[frame[CLASS_CODES].isna().any(axis=1), "mapping_state"] = "unknown_code_or_name"
    parent_error = frame[CLASS_CODES].notna().all(axis=1) & incorrect_parents
    frame.loc[parent_error, "mapping_state"] = "parent_mismatch"
    inactive = ~frame.is_new.eq("Y") | frame.out_date.map(_date_state).ne("missing")
    frame.loc[inactive, "mapping_state"] = "not_current"
    frame.loc[invalid_dates, "mapping_state"] = "invalid_in_date"
    valid_security = frame.ts_code.str.fullmatch(r"[0-9]{6}\.(?:SH|SZ|BJ)", na=False)
    frame.loc[~valid_security, "mapping_state"] = "invalid_ts_code"
    frame.loc[valid_security & frame.ts_code.duplicated(keep=False), "mapping_state"] = (
        "conflicting_stock_rows"
    )
    frame["vendor_in_date"] = frame.in_date
    frame["vendor_out_date"] = frame.out_date
    frame["observed_at"] = pd.Series(pd.NA, index=frame.index, dtype="str")
    frame["batch_id"] = pd.Series(pd.NA, index=frame.index, dtype="str")
    return frame[MEMBER_COLUMNS]
