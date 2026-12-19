"""PIT 历史与候选增量独立裁截，旧视图复用原实现。"""

from dataclasses import dataclass, field

import pandas as pd

from src.lazybull.data.sw_industry_pit import (
    market_close,
    named_view,
    normalize_events,
    select_batch,
)

from .e4a_sw_mapping import CODE_FIELDS
from .e4a_sw_source import first_close, local_time

DELTA_FIELDS = [
    "ts_code",
    "in_date",
    "ind_code",
    "source_updated_at",
    "available_at",
    "revision_at",
    "evidence",
    "operation",
    "expires",
    "vendor_in_date",
    "batch_id",
    "date_only",
]
DECISION_FIELDS = [
    "ts_code",
    "old_code",
    "new_code",
    "old_version",
    "old_in_date",
    "vendor_in_date",
    "old_l1_name",
    "old_l2_name",
    "old_l3_name",
    "new_l1_name",
    "new_l2_name",
    "new_l3_name",
    "effective_day",
    "state",
]


@dataclass(frozen=True)
class Clock:
    sessions: list[str]
    observed: pd.Timestamp
    batch_id: str

    @property
    def checkpoint(self) -> str | None:
        return first_close(self.sessions, self.observed)


@dataclass
class Plan:
    deltas: pd.DataFrame
    decisions: pd.DataFrame


@dataclass
class CodeViews:
    old: pd.DataFrame
    additions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=CODE_FIELDS))
    available_at: pd.Timestamp | None = None

    def candidates(self, day: str) -> pd.DataFrame:
        if self.additions.empty or self.available_at is None:
            return self.old
        if local_time(self.available_at) > market_close(day):
            return self.old
        return pd.concat([self.old, self.additions], ignore_index=True)


def empty_deltas() -> pd.DataFrame:
    types = dict.fromkeys(DELTA_FIELDS, "str")
    for col in ("source_updated_at", "available_at", "revision_at"):
        types[col] = "datetime64[us]"
    types["date_only"] = "bool"
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in types.items()})


def _decision(
    mapped: pd.DataFrame, previous: pd.DataFrame, clock: Clock, pending: pd.DataFrame
) -> pd.DataFrame:
    current = mapped.set_index("ts_code", verify_integrity=True)
    stamp = local_time(clock.observed)
    decision = current[["class_l3", "vendor_in_date"]].rename(columns={"class_l3": "new_code"})
    decision["old_code"] = previous["ind_code"].reindex(decision.index)
    decision["effective_day"] = clock.checkpoint
    decision["state"] = "change"
    old_parents = previous.reindex(columns=["l1_code", "l2_code"]).notna().all(axis=1)
    known_hierarchy = old_parents.reindex(decision.index, fill_value=False)
    same = decision.old_code.eq(decision.new_code) & known_hierarchy
    decision.loc[same, "state"] = "unchanged"
    decision.loc[decision.old_code.isna(), "state"] = "new"
    same_batch = pd.Index(pending.loc[pending.batch_id.eq(clock.batch_id), "ts_code"])
    if not same_batch.empty:
        decision.loc[decision.index.isin(same_batch), "state"] = "repeated_batch"
    same_time = pending.loc[pending.available_at.eq(stamp)]
    existing = same_time.drop_duplicates(["ts_code", "ind_code"])
    if not existing.empty:
        old = existing.groupby("ts_code").ind_code.agg(frozenset)
        common = decision.index.intersection(old.index)
        collision = decision.loc[common, "new_code"].combine(
            old.loc[common], lambda new, known: known != {new}
        )
        decision.loc[collision.index[collision], "state"] = "conflicting_observation"
    if clock.checkpoint is None:
        decision.loc[decision.state.isin(["new", "change"]), "state"] = "pending_calendar"
    future = decision.vendor_in_date.gt(stamp.strftime("%Y%m%d")).fillna(False)
    decision.loc[future, ["state", "effective_day"]] = ["future_requires_confirmation", None]
    absent = previous.index.difference(decision.index)
    decision = decision.reindex(decision.index.append(absent))
    decision.loc[absent, "old_code"] = previous.loc[absent, "ind_code"]
    decision["old_version"] = previous["sw_version"].reindex(decision.index)
    decision.loc[absent, "state"] = "not_observed"
    metadata = ["in_date", "l1_name", "l2_name", "l3_name"]
    old = previous.reindex(columns=metadata).add_prefix("old_")
    current_names = current.reindex(columns=metadata[1:]).add_prefix("new_")
    return decision.join(old).join(current_names).reset_index()[DECISION_FIELDS].astype("str")


def plan_transition(
    previous: pd.DataFrame,
    observed: pd.DataFrame,
    clock: Clock,
    pending: pd.DataFrame | None = None,
) -> Plan:
    """上次成功代可作为 previous，缺股只记账，同刻冲突隔离。"""
    prior = empty_deltas() if pending is None else pending
    mapped = observed.loc[observed.mapping_state.eq("mapped")]
    decision = _decision(mapped, previous, clock, prior)
    isolated = observed.loc[~observed.mapping_state.eq("mapped"), "ts_code"]
    quarantine = decision.ts_code.isin(isolated) & decision.state.eq("not_observed")
    decision.loc[quarantine, "state"] = "quarantined_observation"
    changed = decision.loc[decision.state.isin(["new", "change"])]
    if changed.empty:
        return Plan(empty_deltas(), decision)
    stamp = local_time(clock.observed)
    deltas = changed.rename(columns={"effective_day": "in_date", "new_code": "ind_code"}).assign(
        source_updated_at=stamp,
        available_at=stamp,
        revision_at=stamp,
        evidence="tushare_observed",
        operation="assign",
        expires=None,
        batch_id=clock.batch_id,
        date_only=False,
    )
    return Plan(deltas[DELTA_FIELDS].astype(empty_deltas().dtypes.to_dict()), decision)


def reconcile_deltas(pending: pd.DataFrame, plan: Plan, clock: Clock) -> pd.DataFrame:
    """将计划落到候选账，撤下同刻矛盾键，保留更早的有效候选。"""
    conflict = plan.decisions.loc[plan.decisions.state.eq("conflicting_observation"), "ts_code"]
    removed = pending.ts_code.isin(conflict) & pending.available_at.eq(local_time(clock.observed))
    kept = pending.loc[~removed]
    return pd.concat([kept, plan.deltas], ignore_index=True).drop_duplicates(ignore_index=True)


def visible_deltas(deltas: pd.DataFrame, day: str) -> pd.DataFrame:
    if deltas.empty:
        return deltas
    return deltas.loc[deltas["in_date"].le(day) & deltas["available_at"].le(market_close(day))]


def _candidate_selection(deltas: pd.DataFrame, day: str) -> pd.DataFrame:
    visible = visible_deltas(deltas, day)
    keys = ["ts_code", "in_date", "available_at"]
    unique = visible.drop_duplicates([*keys, "ind_code", "operation", "expires"])
    consistent = unique.loc[~unique.duplicated(keys, keep=False)]
    return select_batch(normalize_events(consistent), day)


def groups_at(
    history: pd.DataFrame,
    deltas: pd.DataFrame,
    codes: CodeViews,
    day: str,
    index: pd.Index,
) -> pd.DataFrame:
    """history 已独立规范化，候选按完整证券键覆盖，无可见覆盖时返回精确旧视图。"""
    active = select_batch(history, day)
    if visible_deltas(deltas, day).empty:
        return named_view(active, codes.old, index)
    updates = _candidate_selection(deltas, day)
    selected = index.intersection(pd.Index(updates.ts_code))
    retained = index.difference(selected, sort=False)
    old = named_view(active, codes.old, retained)
    new = named_view(updates, codes.candidates(day), selected)
    return pd.concat([old, new]).reindex(index)
