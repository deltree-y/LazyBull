"""历史等价、横截面对照、排除账和敏感性计算。"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from src.lazybull.data.sw_industry_pit import SELECTED, named_view, select_batch

from .e4a_sw_source import first_close, local_time
from .e4a_sw_transition import CodeViews, groups_at, visible_deltas

LEVEL_FIELDS = ["l1_code", "l2_code", "ind_code"]
FINANCE = "industry_finance_state"
VIEW_FIELDS = [*LEVEL_FIELDS, FINANCE, "sw_version", "in_date", "l1_name", "l2_name", "l3_name"]
DIFF_SCHEMA = {
    **dict.fromkeys(["ts_code", "day", "comparison"], "str"),
    **{f"{side}_{field}": "str" for side in ("old", "new") for field in VIEW_FIELDS},
    **dict.fromkeys(
        [
            "market",
            "list_date",
            "delist_date",
            "list_status",
            "name",
            "mapping_state",
            "vendor_in_date",
            "vendor_name",
            "reason",
        ],
        "str",
    ),
    **dict.fromkeys(
        [
            "raw_rows",
            "is_st",
            "is_suspended",
            "tradable",
            "list_days",
            "is_limit_up",
            "is_limit_down",
        ],
        "Int64",
    ),
    **dict.fromkeys(
        [
            "after_comparison_day",
            "new_listing",
            "delisted_by_day",
            "finance_flip",
            "vendor_in_date_differs",
            "stock_name_differs",
            "version_only_or_names",
        ],
        "bool",
    ),
}
LEDGER_COLUMNS = [
    "day",
    "ts_code",
    "scope",
    "reason",
    "fixable",
    "state",
    "old_code",
    "new_code",
    "evidence_ref",
]
METRIC_COLUMNS = [
    "day",
    "scope",
    "metric",
    "denominator",
    "old_known",
    "new_known",
    "both_known",
    "old_only",
    "new_only",
    "both_missing",
    "unresolved",
    "excluded",
    "matches",
    "complete_case_rate",
    "lower_numerator",
    "upper_numerator",
    "lower",
    "upper",
    "max_gap",
]


@dataclass
class Comparison:
    detail: pd.DataFrame
    coverage: pd.DataFrame
    ledger: pd.DataFrame


def _check_sample(
    path: Path,
    history: pd.DataFrame,
    deltas: pd.DataFrame,
    codes: CodeViews,
    day: str,
) -> dict:
    index = pd.Index(pd.read_parquet(path, columns=["ts_code"]).ts_code, name="ts_code")
    old = named_view(select_batch(history, day), codes.old, index)
    new = groups_at(history, deltas, codes, day, index)
    try:
        assert_frame_equal(old, new, check_exact=True)
    except AssertionError:
        return {"state": "mismatch", "rows": len(index), "columns": list(old.columns)}
    return {"state": "exact", "rows": len(index), "columns": list(old.columns)}


def _event_clock(deltas: pd.DataFrame, sessions: list[str], observed: pd.Timestamp) -> bool:
    if deltas.empty:
        return True
    checkpoint = first_close(sessions, observed)
    stamp = local_time(observed)
    return bool(
        deltas.in_date.eq(checkpoint).all()
        and deltas.available_at.eq(stamp).all()
        and deltas.revision_at.eq(stamp).all()
        and deltas.source_updated_at.eq(stamp).all()
        and not deltas.date_only.any()
        and (
            deltas.vendor_in_date.isna() | deltas.vendor_in_date.le(stamp.strftime("%Y%m%d"))
        ).all()
        and not deltas.duplicated(["ts_code", "in_date", "available_at"]).any()
    )


def history_check(
    run: Path,
    frozen: dict,
    history: pd.DataFrame,
    deltas: pd.DataFrame,
    codes: CodeViews,
    sessions: list[str],
    observed: pd.Timestamp,
) -> dict:
    checkpoint = first_close(sessions, observed)
    before = [day for day in sessions if checkpoint is None or day < checkpoint]
    required = set(frozen["parameters"]["sample_days"]) | set(before[-1:])
    if frozen["D"]:
        required.add(frozen["D"])
    checked = {}
    for day in sorted(required):
        projection = frozen["samples"].get(day)
        if not projection or day not in sessions:
            checked[day] = {"state": "missing_session_or_quote"}
        elif checkpoint is not None and day >= checkpoint:
            checked[day] = {"state": "at_or_after_checkpoint"}
        else:
            checked[day] = _check_sample(run / projection["path"], history, deltas, codes, day)
    leakage = [
        day
        for day in before
        if not visible_deltas(deltas, day).empty
        or (not codes.additions.empty and codes.candidates(day) is not codes.old)
    ]
    return {
        "samples": checked,
        "sessions_checked": len(before),
        "session_first": before[0] if before else None,
        "session_last": before[-1] if before else None,
        "future_leakage_days": leakage,
        "event_clock_correct": _event_clock(deltas, sessions, observed),
        "sample_basis": "ordered_clean_daily_quotes",
    }


def diagnostic_view(
    members: pd.DataFrame, codes: pd.DataFrame, index: pd.Index, day: str, observed: pd.Timestamp
) -> pd.DataFrame:
    """只呈现供应商 O 时的观察，供对照 D 日行情。"""
    observed_members = members.loc[members.mapping_state.eq("mapped")]
    active = observed_members[["ts_code", "class_l3"]].rename(columns={"class_l3": "ind_code"})
    stamp = local_time(observed)
    active = active.assign(
        in_date=day,
        source_updated_at=stamp,
        available_at=stamp,
        evidence="tushare_observed",
        operation="assign",
        selection_state="assigned",
        expires=None,
    )
    return named_view(active[SELECTED], codes, index)


def _detail(
    old: pd.DataFrame,
    new: pd.DataFrame,
    index: pd.Index,
    members: pd.DataFrame,
    stock: pd.DataFrame,
    quotes: pd.DataFrame,
    day: str,
) -> pd.DataFrame:
    frame = (
        old[VIEW_FIELDS]
        .reindex(index)
        .add_prefix("old_")
        .join(new[VIEW_FIELDS].reindex(index).add_prefix("new_"))
    )
    frame = frame.join(stock.set_index("ts_code", verify_integrity=True)).join(
        quotes.set_index("ts_code", verify_integrity=True).drop(
            columns="trade_date", errors="ignore"
        )
    )
    present = members.groupby("ts_code").agg(
        raw_rows=("ts_code", "size"),
        mapping_state=("mapping_state", "first"),
        vendor_in_date=("vendor_in_date", "min"),
        vendor_name=("name", "first"),
    )
    frame = frame.join(present)
    frame["raw_rows"] = frame.raw_rows.fillna(0).astype(int)
    frame["after_comparison_day"] = frame.vendor_in_date.astype("str").gt(day).fillna(False)
    frame["new_listing"] = frame.list_date.astype("str").gt(day).fillna(False)
    frame["vendor_in_date_differs"] = (
        frame.vendor_in_date.notna()
        & frame.old_in_date.notna()
        & frame.vendor_in_date.ne(frame.old_in_date)
    )
    if "name" in frame:
        frame["stock_name_differs"] = (
            frame.name.notna() & frame.vendor_name.notna() & frame.name.ne(frame.vendor_name)
        )
    else:
        frame["stock_name_differs"] = False
    if "delist_date" in frame:
        frame["delisted_by_day"] = frame.delist_date.astype("str").le(day).fillna(False)
    else:
        frame["delisted_by_day"] = False
    frame["finance_flip"] = (
        frame[f"old_{FINANCE}"].isin(["financial", "non_financial"])
        & frame[f"new_{FINANCE}"].isin(["financial", "non_financial"])
        & frame[f"old_{FINANCE}"].ne(frame[f"new_{FINANCE}"])
    )
    known = frame.old_ind_code.notna() & frame.new_ind_code.notna()
    hierarchy = frame.old_ind_code.eq(frame.new_ind_code) & frame.old_l1_code.notna()
    different = frame.old_sw_version.ne(frame.new_sw_version)
    for level in ("l1", "l2", "l3"):
        different |= frame[f"old_{level}_name"].ne(frame[f"new_{level}_name"])
    frame["version_only_or_names"] = known & hierarchy & different
    frame["reason"] = _reasons(frame)
    frame["day"] = day
    return frame


def _reasons(frame: pd.DataFrame) -> pd.Series:
    old, new = frame.old_ind_code.notna(), frame.new_ind_code.notna()
    reason = pd.Series("same", index=frame.index, dtype="str")
    changed = old & new & frame.old_ind_code.ne(frame.new_ind_code)
    reason.loc[changed] = "changed_unattributed"
    reason.loc[changed & frame.after_comparison_day] = "changed_later_vendor_date_unverified"
    reason.loc[~old] = "archive_unknown"
    reason.loc[~new] = "not_observed"
    reason.loc[~old & ~new] = "both_unknown"
    reason.loc[~new & frame.delisted_by_day] = "delisted_by_frozen_stock_date"
    if "is_suspended" in frame:
        reason.loc[~new & frame.is_suspended.eq(1)] = "suspended_and_not_observed"
    reason.loc[~old & new & frame.new_listing] = "listed_after_comparison_day"
    isolated = frame.mapping_state.notna() & frame.mapping_state.ne("mapped")
    return reason.mask(isolated, frame.mapping_state)


def _bounds(n: int, known: int, lower: int, upper: int) -> dict:
    return {
        "denominator": n,
        "matches": lower,
        "complete_case_rate": lower / known if known else None,
        "lower_numerator": lower,
        "upper_numerator": upper,
        "lower": lower / n if n else None,
        "upper": upper / n if n else None,
        "max_gap": (upper - lower) / n if n else None,
    }


def _pair_counts(old: pd.Series, new: pd.Series) -> dict:
    return {
        "old_known": int(old.sum()),
        "new_known": int(new.sum()),
        "both_known": int((old & new).sum()),
        "old_only": int((old & ~new).sum()),
        "new_only": int((~old & new).sum()),
        "both_missing": int((~old & ~new).sum()),
    }


def _ledger(frame: pd.DataFrame, scope: str, reason: pd.Series, missing: pd.Series) -> pd.DataFrame:
    ledger = frame.loc[missing, ["day", "old_ind_code", "new_ind_code"]].reset_index()
    ledger = ledger.rename(columns={"old_ind_code": "old_code", "new_ind_code": "new_code"})
    ledger["scope"] = scope
    ledger["reason"] = reason.loc[missing].to_numpy()
    explained = ledger.reason.isin(["listed_after_comparison_day", "delisted_by_frozen_stock_date"])
    ledger["state"] = explained.map({True: "excluded", False: "unresolved"})
    ledger["fixable"] = ~explained
    ledger["evidence_ref"] = "diff.parquet;baseline/stock_projection.parquet;source/"
    return ledger[LEDGER_COLUMNS]


def _metric(
    frame: pd.DataFrame,
    scope: str,
    day: str,
    field: str,
) -> tuple[dict, pd.DataFrame]:
    old, new = frame[f"old_{field}"], frame[f"new_{field}"]
    old_known, new_known = old.notna(), new.notna()
    both = old_known & new_known
    matches = int((both & old.eq(new)).sum())
    excluded = _ledger(frame, f"{scope}:{field}", frame.reason, ~both)
    if len(excluded) != len(frame) - int(both.sum()):
        raise AssertionError("覆盖计数与排除账不一致")
    result = {
        "scope": scope,
        "day": day,
        "metric": field,
        **_pair_counts(old_known, new_known),
        **_bounds(len(frame), int(both.sum()), matches, matches + len(excluded)),
        "unresolved": int(excluded.state.eq("unresolved").sum()),
        "excluded": int(excluded.state.eq("excluded").sum()),
    }
    return result, excluded


def _finance(
    frame: pd.DataFrame,
    scope: str,
    day: str,
    side: str,
) -> tuple[dict, pd.DataFrame]:
    state = frame[f"{side}_{FINANCE}"]
    known = state.isin(["financial", "non_financial"])
    eligible = int(state.eq("non_financial").sum())
    unknown = ~known
    ledger = _ledger(
        frame,
        f"{scope}:{side}_finance",
        frame.reason.mask(frame.reason.eq("same"), "unknown_finance_state"),
        unknown,
    )
    result = {
        "scope": scope,
        "day": day,
        "metric": f"{side}_non_financial",
        **_bounds(len(frame), int(known.sum()), eligible, eligible + int(unknown.sum())),
        "unresolved": int(ledger.state.eq("unresolved").sum()),
        "excluded": int(ledger.state.eq("excluded").sum()),
    }
    return result, ledger


def compare(
    old: pd.DataFrame,
    new: pd.DataFrame,
    members: pd.DataFrame,
    stock: pd.DataFrame,
    quotes: pd.DataFrame,
    day: str,
    scope_prefix: str = "D",
) -> Comparison:
    quote = pd.Index(quotes.ts_code, name="ts_code")
    observed = pd.Index(members.ts_code.dropna().unique(), name="ts_code")
    universe = quote.union(observed).union(old.index).union(new.index).rename("ts_code")
    detail = _detail(old, new, universe, members, stock, quotes, day)
    detail["comparison"] = scope_prefix
    board = detail.market.isin(["主板"])
    scopes = {
        f"{scope_prefix}_quotes": detail.reindex(quote),
        f"{scope_prefix}_main_board_quotes": detail.reindex(
            quote.intersection(detail.index[board])
        ),
        f"{scope_prefix}_union": detail,
    }
    coverage, ledger = [], []
    for scope, frame in scopes.items():
        checks = [_metric(frame, scope, day, field) for field in LEVEL_FIELDS]
        checks += [_finance(frame, scope, day, side) for side in ("old", "new")]
        for result, excluded in checks:
            coverage.append(result)
            ledger.append(excluded)
    return Comparison(
        detail.reset_index().reindex(columns=DIFF_SCHEMA).astype(DIFF_SCHEMA),
        pd.DataFrame(coverage, columns=METRIC_COLUMNS),
        pd.concat(ledger, ignore_index=True),
    )


def verdict(source: str, history: dict, limitations: list[str], input_changed: bool) -> dict:
    samples = [entry["state"] for entry in history.get("samples", {}).values()]
    reasons = list(limitations)
    if source != "complete":
        reasons.append(source)
    if "missing_session_or_quote" in samples:
        reasons.append("missing_history_sample")
    if input_changed:
        reasons.append("input_changed")
    hard = (
        input_changed
        or source == "blocked"
        or "mismatch" in samples
        or bool(history.get("future_leakage_days"))
        or history.get("event_clock_correct") is False
    )
    if hard:
        reasons.append("hard_assertion_or_source_violation")
    state = "blocked" if hard else ("needs_evidence" if reasons else "ready_for_review")
    return {
        "status": state,
        "reasons": sorted(set(reasons)),
        "production_enabled": False,
        "evidence_grade": "H",
    }
