"""申万供应商快照的截面比较和例外计数。"""

from pathlib import Path

import pandas as pd

from .market_history import day_path
from .sw_industry_pit import FINANCIAL_L1_CODES
from .sw_mapping import resolve_members


def latest_quotes(
    root: Path,
    calendar: list[str],
    day: str,
) -> tuple[str | None, pd.Index, pd.Index]:
    for stamp in reversed(calendar):
        path = day_path(root, "clean/daily", stamp)
        if stamp <= day and path.is_file():
            keys = pd.Index(pd.read_parquet(path, columns=["ts_code"]).ts_code.unique())
            listing = root / "clean/stock_basic.parquet"
            if not listing.is_file():
                return stamp, keys, pd.Index([], name="ts_code", dtype="str")
            basic = pd.read_parquet(listing, columns=["ts_code", "market"])
            main = keys.intersection(basic.loc[basic.market.eq("主板"), "ts_code"])
            return stamp, keys, main
    empty = pd.Index([], name="ts_code", dtype="str")
    return None, empty, empty


def lost_levels(previous: pd.DataFrame, members: pd.DataFrame) -> set[str]:
    old = previous.loc[previous.mapping_state.eq("mapped"), "l1_code"]
    new = members.loc[members.mapping_state.eq("mapped"), "l1_code"]
    return set(old) - set(new)


def needs_check(
    previous: pd.DataFrame,
    codes: pd.DataFrame,
    raw: pd.DataFrame,
    quoted: pd.Index,
) -> bool:
    if previous.empty or raw.empty:
        return True
    members = resolve_members(raw, codes)
    good = members.loc[members.mapping_state.eq("mapped"), "ts_code"]
    old_good = previous.loc[previous.mapping_state.eq("mapped"), "ts_code"]
    missing = quoted.intersection(old_good).difference(good)
    rejected = members.loc[~members.mapping_state.eq("mapped"), "ts_code"]
    return bool(
        len(missing) or len(quoted.intersection(rejected)) or lost_levels(previous, members)
    )


def _metrics(old: pd.DataFrame, new: pd.DataFrame, keys: pd.Index) -> dict:
    before = old.reindex(keys)
    after = new.reindex(keys)
    old_known = before.ind_code.notna()
    new_known = after.class_l3.notna()
    both = old_known & new_known
    same = both & before.ind_code.eq(after.class_l3)
    finance = before.industry_finance_state.isin(["financial", "non_financial"]) & new_known
    flip = before.industry_finance_state.eq("financial").ne(after.class_l1.isin(FINANCIAL_L1_CODES))
    return {
        "denominator": len(keys),
        "old_missing": int((~old_known).sum()),
        "new_missing": int((~new_known).sum()),
        "both_known": int(both.sum()),
        "same_code": int(same.sum()),
        "changed_code": int((both & ~same).sum()),
        "finance_comparable": int(finance.sum()),
        "finance_flips": int((finance & flip).sum()),
        "carried": int((old_known & ~new_known).sum()),
        "unresolved": int((~old_known & ~new_known).sum()),
    }


def comparisons(
    old: pd.DataFrame,
    members: pd.DataFrame,
    quotes: tuple[str | None, pd.Index, pd.Index],
) -> dict:
    stamp, quoted, main = quotes
    mapped = members.loc[members.mapping_state.eq("mapped")].set_index(
        "ts_code", verify_integrity=True
    )
    union = old.index[old.ind_code.notna()].union(members.ts_code.dropna())
    return {
        "quote_day": stamp,
        "quoted": _metrics(old, mapped, quoted),
        "main_board": _metrics(old, mapped, main),
        "union": _metrics(old, mapped, union),
    }
