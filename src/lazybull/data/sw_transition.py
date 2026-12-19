"""冻结历史与已确认成分事件的收盘视图。"""

from dataclasses import dataclass
from threading import Lock

import pandas as pd

from .sw_industry_pit import market_close, named_view, normalize_events, select_batch

SHANGHAI = "Asia/Shanghai"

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


def shanghai(now: pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(now)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("观测时刻须带真实时区")
    return stamp.tz_convert(SHANGHAI)


def local_time(now: pd.Timestamp) -> pd.Timestamp:
    return shanghai(now).tz_localize(None)


def first_close(sessions: list[str], now: pd.Timestamp) -> str | None:
    local = local_time(now)
    day = local.strftime("%Y%m%d")
    return next((d for d in sessions if d >= day and market_close(d) >= local), None)


def empty_deltas() -> pd.DataFrame:
    types = dict.fromkeys(DELTA_FIELDS, "str")
    for col in ("source_updated_at", "available_at", "revision_at"):
        types[col] = "datetime64[us]"
    types["date_only"] = "bool"
    return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in types.items()})


@dataclass(frozen=True)
class Plan:
    events: pd.DataFrame
    decisions: pd.DataFrame
    pending: pd.DataFrame


def _classify(
    previous: pd.DataFrame,
    members: pd.DataFrame,
    observed_at: pd.Timestamp,
    day: str | None,
) -> pd.DataFrame:
    mapped = members.loc[members.mapping_state.eq("mapped")].set_index(
        "ts_code", verify_integrity=True
    )
    old_fields = ["ind_code", "sw_version", "l1_code", "l2_code", "l1_name", "l2_name", "l3_name"]
    old = previous[old_fields].add_prefix("old_")
    decision = old.join(mapped, how="outer")
    both_known = decision[["old_l1_name", "old_l2_name"]].notna().all(axis=1)
    same = (
        decision.old_ind_code.eq(decision.class_l3)
        & decision.old_l1_code.eq(decision.class_l1)
        & decision.old_l2_code.eq(decision.class_l2)
        & both_known
    )
    state = pd.Series("change", index=decision.index, dtype="str")
    state = state.mask(decision.old_ind_code.isna(), "new").mask(same, "unchanged")
    state = state.mask(decision.old_sw_version.eq("UNMAPPED"), "restore")
    vendor_date = decision.vendor_in_date
    decision["vendor_date_missing"] = vendor_date.isna() | vendor_date.eq("")
    future = vendor_date.gt(shanghai(observed_at).strftime("%Y%m%d"))
    if day is None:
        state = pd.Series("pending_calendar", index=decision.index, dtype="str")
    rejected = members.loc[~members.mapping_state.eq("mapped"), "ts_code"]
    state = state.mask(future, "future_requires_confirmation")
    state = state.mask(decision.mapping_state.isna(), "not_observed")
    state = state.mask(decision.index.isin(rejected), "quarantined_observation")
    return decision.assign(state=state, effective_day=day).rename_axis("ts_code").reset_index()


def plan_transition(
    previous: pd.DataFrame,
    members: pd.DataFrame,
    observed_at: pd.Timestamp,
    sessions: list[str],
    *,
    batch_id: str,
    prior: pd.DataFrame | None = None,
) -> Plan:
    """按 E 日有效旧视图判定变化，始终保留完整证券键。"""
    day = first_close(sessions, observed_at)
    decisions = _classify(previous, members, observed_at, day)
    stamp = local_time(observed_at)
    if prior is not None:
        at_time = prior.loc[prior.available_at.eq(stamp)].set_index("ts_code").ind_code
        previous_code = decisions.ts_code.map(at_time)
        collision = previous_code.notna() & decisions.class_l3.notna()
        collision &= previous_code.ne(decisions.class_l3)
        decisions.loc[collision, "state"] = "conflicting_observation"
    changed = decisions.loc[decisions.state.isin(["new", "change", "restore"])]
    events = changed.rename(columns={"effective_day": "in_date_event", "class_l3": "ind_code"})
    events = events.assign(
        in_date=events["in_date_event"],
        source_updated_at=stamp,
        available_at=stamp,
        revision_at=stamp,
        evidence="tushare_observed",
        operation="assign",
        expires=None,
        batch_id=batch_id,
        date_only=False,
    )
    wait = decisions.loc[decisions.state.eq("pending_calendar"), "ts_code"]
    pending = members.loc[members.ts_code.isin(wait)].assign(
        observed_at=shanghai(observed_at).isoformat(timespec="microseconds"),
        batch_id=batch_id,
    )
    return Plan(events[DELTA_FIELDS].astype(empty_deltas().dtypes.to_dict()), decisions, pending)


def visible_deltas(deltas: pd.DataFrame, day: str) -> pd.DataFrame:
    if deltas.empty:
        return deltas
    return deltas.loc[deltas.in_date.le(day) & deltas.available_at.le(market_close(day))]


def active_updates(deltas: pd.DataFrame, day: str) -> pd.DataFrame:
    """按 E、O 选取最后确认事件，再复用原选择器与名称投影。"""
    visible = visible_deltas(deltas, day)
    return select_batch(normalize_events(visible), day)


class HistoryIndex:
    """顺序读取时只重判本次越过可见时点或到期日的证券。"""

    def __init__(self, history: pd.DataFrame) -> None:
        self.history = history
        self._positions = history.groupby("ts_code", sort=False).indices
        start = pd.to_datetime(history.in_date, format="%Y%m%d") + pd.Timedelta(hours=15)
        observed = history.available_at
        earliest = observed.where(observed.ge(start), start).where(observed.notna())
        expires = pd.to_datetime(history.expires, format="%Y%m%d", errors="coerce")
        tick = pd.concat(
            [
                pd.Series(history.ts_code.to_numpy(), index=pd.DatetimeIndex(earliest)),
                pd.Series(history.ts_code.to_numpy(), index=pd.DatetimeIndex(expires)),
            ]
        )
        self._ticks = tick.loc[tick.index.notna()].sort_index()
        self._last: pd.Timestamp | None = None
        self._active: pd.DataFrame | None = None
        self._lock = Lock()

    def at(self, day: str) -> pd.DataFrame:
        cutoff = market_close(day)
        with self._lock:
            if self._last is None or cutoff < self._last:
                self._active = select_batch(self.history, day)
            elif cutoff > self._last:
                self._replace_changed(day, cutoff)
            self._last = cutoff
            return self._active

    def _replace_changed(self, day: str, cutoff: pd.Timestamp) -> None:
        start = self._ticks.index.searchsorted(self._last, side="right")
        end = self._ticks.index.searchsorted(cutoff, side="right")
        changed = self._ticks.iloc[start:end].unique()
        if not len(changed):
            return
        positions = sorted(position for code in changed for position in self._positions[code])
        updates = select_batch(self.history.iloc[positions], day)
        retained = self._active.loc[~self._active.ts_code.isin(changed)]
        self._active = pd.concat([retained, updates], ignore_index=True)


def groups_at(
    history: pd.DataFrame,
    deltas: pd.DataFrame,
    base_codes: pd.DataFrame,
    codes: pd.DataFrame,
    day: str,
    index: pd.Index | None = None,
    *,
    timeline: HistoryIndex | None = None,
) -> pd.DataFrame:
    """历史原档独立规范化，只有有效增量覆盖对应股票。"""
    old_active = select_batch(history, day) if timeline is None else timeline.at(day)
    updated = visible_deltas(deltas, day)
    if updated.empty:
        keys = (
            pd.Index(old_active.ts_code.sort_values(), name="ts_code") if index is None else index
        )
        return named_view(old_active, base_codes, keys)
    new_active = active_updates(updated, day)
    new_keys = pd.Index(new_active.ts_code, name="ts_code")
    old_keys = pd.Index(old_active.ts_code, name="ts_code") if index is None else index
    retained = old_keys.difference(new_keys, sort=False)
    updates = new_keys if index is None else index.intersection(new_keys)
    groups = pd.concat(
        [
            named_view(old_active, base_codes, retained),
            named_view(new_active, codes, updates),
        ]
    )
    return groups.sort_index() if index is None else groups.reindex(index)
