"""补验逐股归因、接口与接续覆盖、旧版键保留断言。"""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from . import e4a_sw_audit as audit
from .e4a_sw_followup_inputs import D, E

KEYS = ["sw_version", "sw_l1_code", "sw_industry_code", "l2_named_key"]
NAMES = ["l1_name", "l2_name", "l3_name"]
FIELDS = [*KEYS, *audit.LEVEL_FIELDS, *NAMES, audit.FINANCE, "selection_state"]


def equality(old: pd.Series, new: pd.Series) -> pd.Series:
    return old.eq(new).fillna(False) | (old.isna() & new.isna())


def same_fields(frame: pd.DataFrame, fields: list[str], left: str, right: str) -> pd.Series:
    return pd.concat([equality(frame[left + c], frame[right + c]) for c in fields], axis=1).all(
        axis=1
    )


def comparison(
    views: dict[str, pd.DataFrame],
    members: pd.DataFrame,
    quotes: pd.DataFrame,
    stock: pd.DataFrame,
    day: str,
    tag: str,
) -> pd.DataFrame:
    index = views["old"].index
    frame = pd.concat([view[FIELDS].add_prefix(f"{side}_") for side, view in views.items()], axis=1)
    columns = ["mapping_state", "vendor_in_date", "name"]
    mapped = members.set_index("ts_code")[columns].rename(columns={"name": "vendor_name"})
    frame = frame.join(mapped).join(stock.set_index("ts_code")[["market"]])
    frame["source_observed"] = index.isin(mapped.index)
    frame["mapping_state"] = frame.mapping_state.fillna("not_observed")
    frame["quote"] = index.isin(quotes.ts_code)
    frame["main_board_quote"] = frame.quote & frame.market.eq("主板")
    frame["board_unknown_quote"] = frame.quote & frame.market.isna()
    frame["view_equal"] = same_fields(frame, FIELDS, "old_", "view_")
    frame["carried_forward"] = (
        ~frame.source_observed & frame.old_ind_code.notna() & frame.view_equal & (day == E)
    )
    frame["view_names_changed"] = ~same_fields(frame, NAMES, "old_", "view_")
    frame["source_names_changed"] = ~same_fields(frame, NAMES, "old_", "source_")
    frame["view_finance_changed"] = ~equality(
        frame.old_industry_finance_state, frame.view_industry_finance_state
    )
    frame["source_finance_changed"] = ~equality(
        frame.old_industry_finance_state, frame.source_industry_finance_state
    )
    return frame.assign(day=day, comparison=tag).reset_index()


def _date(values: pd.Series) -> tuple[pd.Series, pd.Series]:
    raw = values.astype("str").replace("", None)
    parsed = pd.to_datetime(raw, format="%Y%m%d", errors="coerce")
    valid = raw.str.fullmatch(r"[0-9]{8}").fillna(False) & parsed.notna()
    return raw.where(valid), raw.notna() & ~valid


def listing_at(frame: pd.DataFrame, day: str, quotes: pd.DataFrame) -> pd.DataFrame:
    listed, bad_list = _date(frame.list_date)
    delisted, bad_delist = _date(frame.delist_date)
    switch = {"not_yet_listed": listed.gt(day), "delisted_by_day": delisted.le(day)}
    outside = switch["not_yet_listed"] | switch["delisted_by_day"]
    quoted = frame.ts_code.isin(quotes.ts_code)
    conflict = (
        bad_list
        | bad_delist
        | (delisted.notna() & listed.notna() & delisted.lt(listed))
        | (quoted & outside)
        | (delisted.notna() & frame.list_status.isin(["L", "P"]))
    )
    listed_by_day = listed.le(day) & (delisted.gt(day) | frame.list_status.isin(["L", "P"]))
    return frame.assign(
        date_conflict=conflict,
        listing_state=np.select(
            [conflict, *switch.values(), listed_by_day],
            ["date_conflict", *switch, "listed_by_day"],
            default="unresolved",
        ),
    )


def suspension_at(frame: pd.DataFrame, quotes: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    suspended = frame.ts_code.isin(quotes.loc[quotes.is_suspended.eq(1), "ts_code"])
    normal = frame.ts_code.isin(quotes.loc[quotes.is_suspended.eq(0), "ts_code"])
    source = frame.ts_code.isin(events.loc[events.suspend_type.eq("S"), "ts_code"])
    resumed = frame.ts_code.isin(events.loc[events.suspend_type.eq("R"), "ts_code"])
    return pd.Series(
        np.select(
            [suspended & source, suspended, source, resumed, normal],
            ["clean_and_raw_S", "clean_suspended", "raw_S", "raw_R", "clean_not_suspended"],
            default="no_evidence",
        ),
        index=frame.index,
        dtype="str",
    )


def target_keys(detail_d: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    state = decisions.set_index("ts_code").state
    d = detail_d.set_index("ts_code")
    changed = (
        d.old_ind_code.notna() & d.source_ind_code.notna() & d.old_ind_code.ne(d.source_ind_code)
    )
    frozen_delta = state.isin(["change", "new"])
    flags = (
        pd.concat(
            [
                (frozen_delta | changed).rename("delta_or_d_change"),
                state.eq("not_observed").rename("interface_absent"),
                d.mapping_state.eq("invalid_ts_code").rename("invalid_key"),
                d.vendor_in_date.gt(D).rename("vendor_in_after_d"),
            ],
            axis=1,
        )
        .astype("boolean")
        .fillna(False)
        .astype(bool)
    )
    return flags.loc[flags.any(axis=1)].join(state.rename("decision")).reset_index()


def attribute(
    targets: pd.DataFrame,
    status: pd.DataFrame,
    views: pd.DataFrame,
    quotes: pd.DataFrame,
    suspension: pd.DataFrame,
    day: str,
) -> pd.DataFrame:
    frame = listing_at(targets.merge(status, on="ts_code", how="left"), day, quotes)
    frame["suspension_state"] = suspension_at(frame, quotes, suspension)
    detail = views.drop(columns=["market", "day"], errors="ignore")
    frame = frame.merge(detail, on="ts_code", how="left")
    frame["quote_evidence_state"] = "available" if len(quotes) else "unavailable"
    frame["quote"] = frame.ts_code.isin(quotes.ts_code) if len(quotes) else pd.NA
    outside = frame.listing_state.isin(["delisted_by_day", "not_yet_listed"])
    changed = frame.delta_or_d_change & ~frame.invalid_key
    missing_basis = frame.list_status.isna() | frame.listing_state.isin(
        ["unresolved", "date_conflict"]
    )
    frame["disposition"] = np.select(
        [
            frame.invalid_key,
            outside,
            frame.quote.eq(True).fillna(False).astype(bool),
            missing_basis | (frame.suspension_state.eq("no_evidence") & changed),
        ],
        [
            "source_evidence_missing",
            "excluded_with_evidence",
            "affects_target_slice",
            "source_evidence_missing",
        ],
        default="pending_target_scope",
    )
    frame["observed_change_explanation"] = np.select(
        [
            frame.invalid_key,
            frame.interface_absent,
            frame.decision.eq("new"),
            frame.decision.eq("change") & frame.old_sw_version.eq("UNMAPPED"),
            frame.decision.eq("change"),
        ],
        [
            "invalid_security_key",
            "archive_carried_at_E",
            "first_assignment_from_r3",
            "r3_replaces_unmapped_archive_code",
            "r3_differs_from_archive",
        ],
        default="vendor_date_or_d_only",
    )
    frame["change_disposition"] = np.where(
        frame.decision.eq("new"),
        "explained_change",
        np.where(
            frame.delta_or_d_change,
            "classification_cause_unverified",
            "not_a_classification_change",
        ),
    )
    return frame.assign(day=day)


def retention(
    comparison_e: pd.DataFrame,
    decisions: pd.DataFrame,
    detail_d: pd.DataFrame,
) -> pd.DataFrame:
    kept = decisions.loc[decisions.state.eq("unchanged") & decisions.old_version.eq("SW2014")]
    keys = kept.ts_code
    fields = [*KEYS, *audit.LEVEL_FIELDS, *NAMES, audit.FINANCE]
    frame = comparison_e.set_index("ts_code").loc[keys].copy()
    assert_frame_equal(
        frame[["old_" + c for c in fields]].set_axis(fields, axis=1),
        frame[["view_" + c for c in fields]].set_axis(fields, axis=1),
        check_exact=True,
    )
    if not (frame.old_sw_version.eq("SW2014") & frame.old_ind_code.eq(frame.source_ind_code)).all():
        raise AssertionError("同码旧版保留记录无法核平")
    d = detail_d.set_index("ts_code").reindex(keys)
    frame["D_quote"] = d.quote.eq(True)
    frame["D_main_board_quote"] = d.main_board_quote.eq(True)
    return frame.reset_index()


def _scopes(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "quotes": frame.loc[frame.quote],
        "main_board_quotes": frame.loc[frame.main_board_quote],
        "union": frame,
    }


def _coverage_masks(frame: pd.DataFrame, side: str, metric: str) -> tuple[pd.Series, ...]:
    old, new = frame[f"old_{metric}"], frame[f"{side}_{metric}"]
    if metric == audit.FINANCE:
        known = new.isin(["financial", "non_financial"])
        return known, known, new.eq("non_financial")
    return old.notna(), new.notna(), old.eq(new).fillna(False)


def _measure(frame: pd.DataFrame, scope: str, side: str, metric: str) -> tuple[dict, pd.DataFrame]:
    old, new, equal = _coverage_masks(frame, side, metric)
    both = old & new
    exceptions = frame.loc[
        ~both,
        [
            "day",
            "comparison",
            "ts_code",
            "mapping_state",
            "listing_state",
            "old_ind_code",
            f"{side}_ind_code",
        ],
    ].copy()
    exceptions = exceptions.set_axis(
        ["day", "comparison", "ts_code", "mapping_state", "listing_state", "old_code", "new_code"],
        axis=1,
    )
    excluded = exceptions.listing_state.isin(["delisted_by_day", "not_yet_listed"])
    exceptions["state"] = np.where(excluded, "excluded", "unresolved")
    exceptions["reason"] = exceptions.listing_state.where(
        excluded,
        exceptions.mapping_state.where(
            exceptions.mapping_state.ne("mapped"), "industry_or_finance_unknown"
        ),
    )
    matches = int((both & equal).sum())
    observed = int(frame.source_observed.sum())
    view = int(frame.view_ind_code.notna().sum())
    scope_fields = {"scope": scope, "side": side, "metric": metric}
    result = {
        **scope_fields,
        **audit._pair_counts(old, new),
        **audit._bounds(len(frame), int(both.sum()), matches, matches + len(exceptions)),
        "excluded": int(excluded.sum()),
        "unresolved": int((~excluded).sum()),
        "source_observed": observed,
        "source_mapped": int(frame.mapping_state.eq("mapped").sum()),
        "source_coverage": observed / len(frame) if len(frame) else None,
        "view_known": view,
        "view_coverage": view / len(frame) if len(frame) else None,
        "carried_forward": int(frame.carried_forward.sum()),
        "view_equal": int(frame.view_equal.sum()),
        "board_unknown_quotes": int(frame.board_unknown_quote.sum()),
    }
    assert result["both_known"] + result["excluded"] + result["unresolved"] == len(frame)
    return result, exceptions.assign(
        **scope_fields,
        fixable=~excluded,
        evidence_ref="attribution.parquet;status/;comparisons.parquet",
    )


def coverage(detail: pd.DataFrame, disposition: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics, ledger = [], []
    for (tag, day), rows in detail.groupby(["comparison", "day"], sort=False):
        listing = disposition.loc[disposition.day.eq(day), ["ts_code", "listing_state"]]
        for scope, frame in _scopes(rows.merge(listing, how="left", on="ts_code")).items():
            for side in ("old", "source", "view"):
                fields = [audit.FINANCE] if side == "old" else [*audit.LEVEL_FIELDS, audit.FINANCE]
                for metric in fields:
                    item, exceptions = _measure(frame, scope, side, metric)
                    metrics.append({"comparison": tag, "day": day, **item})
                    ledger.append(exceptions)
    return pd.DataFrame(metrics), pd.concat(ledger, ignore_index=True)
