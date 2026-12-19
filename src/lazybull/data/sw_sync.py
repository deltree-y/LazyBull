"""锁内申万采集、异常沿用和日回执编排。"""

from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import pandas as pd
from loguru import logger

from .sw_mapping import MEMBER_COLUMNS, SourceConflict, code_changes, resolve_members
from .sw_quality import comparisons, latest_quotes, lost_levels, needs_check
from .sw_snapshot import Capture, CollectionError, SwDailyClient, fetch_snapshot
from .sw_store import (
    SCHEMA_VERSION,
    STORE,
    Json,
    atomic_write,
    digest,
    ensure_base,
    frame_at,
    generation_manifest,
    json_bytes,
    publish_head,
    read_head,
    read_json,
    reference,
    safe_path,
    stage_generation,
)
from .sw_transition import empty_deltas, first_close, groups_at, plan_transition, shanghai
from .sw_views import base_tables, publish_projection, resolve_view

logger = logger.bind(module="sw_sync")


def now_shanghai() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Shanghai")


def _stamp(observed: pd.Timestamp) -> str:
    return shanghai(observed).isoformat(timespec="microseconds")


def _observation_target(day: str, sessions: list[str], stamp: pd.Timestamp) -> bool:
    today = shanghai(stamp).strftime("%Y%m%d")
    return day == next((entry for entry in reversed(sessions) if entry <= today), None)


def _attempt_path(start: pd.Timestamp) -> str:
    ts = shanghai(start).strftime("%Y%m%dT%H%M%S%f")
    return f"{STORE}/attempts/{ts}_{uuid4().hex}.json"


def _last_gap(root: Path, head: Json | None) -> int:
    attempts = safe_path(root, f"{STORE}/attempts")
    latest = max(attempts.glob("*.json"), default=None)
    if latest is None:
        return 0
    entry = read_json(root, f"{STORE}/attempts/{latest.name}")
    if head and entry["started_at"] <= head["observed_at"]:
        return 0
    return entry["consecutive_gaps"]


def _archive_attempt(root: Path, relative: str, data: Json) -> Json:
    payload = json_bytes(data)
    atomic_write(safe_path(root, relative), payload)
    return reference(relative, payload)


def _prior_frames(
    root: Path,
    base: Json,
    head: Json | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not head:
        _, codes = base_tables(root, base)
        return (
            empty_deltas(),
            pd.DataFrame(columns=MEMBER_COLUMNS),
            codes,
            pd.DataFrame(columns=MEMBER_COLUMNS),
        )
    ref = head["generation_ref"]
    manifest = generation_manifest(root, ref, base)
    for key in manifest["files"].keys() - {"events", "resolved", "codes", "pending"}:
        from .sw_store import checked_bytes

        location = ref["path"].rsplit("/", 1)[0]
        checked_bytes(root, manifest["files"][key], location + r"/[a-z0-9_-]+\.parquet")
    return tuple(
        frame_at(root, ref, manifest, key)
        for key in (
            "events",
            "resolved",
            "codes",
            "pending",
        )
    )


def _check_dictionary(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    changes = code_changes(old, new)
    invalid = ~changes.state.isin(["unchanged", "added"])
    if invalid.any():
        raise SourceConflict("published_code_conflict", changes.loc[invalid])
    return changes.state.eq("added").any()


def _step_pending(
    pending: pd.DataFrame,
    events: pd.DataFrame,
    history: pd.DataFrame,
    base_codes: pd.DataFrame,
    codes: pd.DataFrame,
    sessions: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    waiting = []
    for (observed, batch), chunk in pending.groupby(["observed_at", "batch_id"], sort=True):
        stamp = pd.Timestamp(observed)
        day = first_close(sessions, stamp)
        if day is None:
            waiting.append(chunk)
            continue
        previous = groups_at(history, events, base_codes, codes, day)
        plan = plan_transition(previous, chunk, stamp, sessions, batch_id=batch, prior=events)
        events = pd.concat([events, plan.events], ignore_index=True)
    return events, pd.concat(waiting, ignore_index=True) if waiting else pending.iloc[:0]


def _batch_id(base: Json, capture: Capture, members: pd.DataFrame) -> str:
    tables = [
        table.sort_values(list(table)).to_csv(index=False, lineterminator="\n")
        for table in (capture.codes, members)
    ]
    return digest(
        json_bytes({"base": base, "observed_at": _stamp(capture.observed), "data": tables})
    )


def _plan_frames(
    root: Path,
    base: Json,
    prior: tuple,
    capture: Capture,
    sessions: list[str],
    batch: str,
    members: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], Json]:
    events, _, _, pending = prior
    history, base_codes = base_tables(root, base)
    events, waiting = _step_pending(pending, events, history, base_codes, capture.codes, sessions)
    effective = first_close(sessions, capture.observed)
    observed_day = shanghai(capture.observed).strftime("%Y%m%d")
    previous = groups_at(history, events, base_codes, capture.codes, effective or observed_day)
    plan = plan_transition(
        previous, members, capture.observed, sessions, batch_id=batch, prior=events
    )
    quotes = latest_quotes(root, sessions, observed_day)
    compare_day = quotes[0] or observed_day
    quote_view = groups_at(history, events, base_codes, capture.codes, compare_day)
    quality = comparisons(quote_view, members, quotes)
    exceptions = plan.decisions.loc[
        plan.decisions.state.isin(
            [
                "not_observed",
                "quarantined_observation",
                "conflicting_observation",
                "future_requires_confirmation",
                "pending_calendar",
            ]
        )
    ]
    # 保留无旧证券键的孤立来源行，便于复核原始异常。
    isolated = members.loc[~members.mapping_state.eq("mapped")]
    exceptions = exceptions.merge(isolated[["ts_code", "mapping_state"]], how="outer")
    exceptions["state"] = exceptions.state.fillna(exceptions.mapping_state)
    exceptions = exceptions.assign(
        observed_at=_stamp(capture.observed),
        affected_day=effective,
        source="index_member_all",
        recoverable=~exceptions.state.eq("invalid_ts_code"),
    )
    frames = {
        "events": pd.concat([events, plan.events], ignore_index=True).drop_duplicates(),
        "pending": pd.concat([waiting, plan.pending], ignore_index=True).astype("str"),
        "exceptions": exceptions,
        "decisions": plan.decisions,
        "members": capture.raw,
        "resolved": members,
        "codes": capture.codes,
        "raw_codes": capture.raw_codes,
    }
    info = {
        "quality": quality,
        "effective_day": effective,
        "event_count": len(plan.events),
        "counts": plan.decisions.state.value_counts().to_dict(),
    }
    return frames, info


def _fetch(
    client: Any,
    now: Callable[[], pd.Timestamp],
    prior: tuple,
    head: Json | None,
    quoted: pd.Index,
    scopes: list[Json],
    pages: dict[str, pd.DataFrame],
) -> Capture:
    _, previous, old_codes, _ = prior

    def save(scope: str, frame: pd.DataFrame, record: Json) -> None:
        name = f"range_{len(scopes):03}"
        scopes.append(
            {
                **record,
                "file": name,
                "content_sha256": digest(frame.to_csv(index=False).encode("utf-8")),
            }
        )
        pages[name] = frame

    def crosscheck(codes: pd.DataFrame, raw: pd.DataFrame) -> bool:
        return bool(
            _check_dictionary(old_codes, codes) or needs_check(previous, codes, raw, quoted)
        )

    return fetch_snapshot(
        client,
        now,
        requires_crosscheck=crosscheck,
        save=save,
        mode=head["mode"] if head else "market",
    )


def _record_failure(
    root: Path,
    relative: str,
    entry: Json,
    reason: str,
    now: Callable[[], pd.Timestamp],
) -> tuple[Json, Json]:
    entry = {**entry, "status": "degraded", "reason": reason, "finished_at": _stamp(now())}
    level = "ERROR" if entry["consecutive_gaps"] > 1 else "WARNING"
    logger.log(
        level,
        "申万 {} 观测沿用，原因 {}，连续缺口 {}，上次成功 {}",
        entry["observation_day"],
        reason,
        entry["consecutive_gaps"],
        entry["last_success_at"],
    )
    return _archive_attempt(root, relative, entry), entry


def _observe(
    root: Path,
    client: Any,
    base: Json,
    head: Json | None,
    session_day: str,
    sessions: list[str],
    now: Callable[[], pd.Timestamp],
    started: pd.Timestamp,
) -> tuple[Json | None, Json, Json]:
    prior = _prior_frames(root, base, head)
    relative = _attempt_path(started)
    scopes: list[Json] = []
    pages: dict[str, pd.DataFrame] = {}
    today = started.strftime("%Y%m%d")
    quotes = latest_quotes(root, sessions, today)
    previous = resolve_view(
        root,
        session_day,
        pinned={
            "base_ref": base,
            "generation_ref": head and head["generation_ref"],
        },
    ).groups()
    entry = {
        "started_at": _stamp(started),
        "observation_day": today,
        "target_day": session_day,
        "last_success_at": head and head["observed_at"],
        "ranges": scopes,
        "consecutive_gaps": _last_gap(root, head) + 1,
        "quality": comparisons(previous, prior[1], quotes),
    }
    try:
        capture = _fetch(client, now, prior, head, quotes[1], scopes, pages)
        _check_dictionary(prior[2], capture.codes)
        members = resolve_members(capture.raw, capture.codes)
        if not members.mapping_state.eq("mapped").any():
            raise SourceConflict("empty_mapped_members")
        if lost_levels(prior[1], members):
            raise SourceConflict("missing_previously_active_l1")
    except (SourceConflict, CollectionError) as exc:
        observation, failure = _record_failure(root, relative, entry, exc.reason, now)
        return head, observation, failure
    return _commit_observation(
        root, base, head, sessions, relative, entry, capture, members, prior, pages
    )


def _commit_observation(
    root: Path,
    base: Json,
    head: Json | None,
    sessions: list[str],
    relative: str,
    entry: Json,
    capture: Capture,
    members: pd.DataFrame,
    prior: tuple,
    pages: dict[str, pd.DataFrame],
) -> tuple[Json, Json, Json]:
    batch = _batch_id(base, capture, members)
    frames, info = _plan_frames(root, base, prior, capture, sessions, batch, members)
    observed = _stamp(capture.observed)
    entry = {
        **entry,
        **info,
        "status": "success",
        "finished_at": observed,
        "observed_at": observed,
        "observation_day": capture.observed.strftime("%Y%m%d"),
        "consecutive_gaps": 0,
        "preceding_gaps": entry["consecutive_gaps"] - 1,
        "batch_id": batch,
        "mode": capture.mode,
        "retries": capture.attempt - 1,
    }
    obs = _archive_attempt(root, relative, entry)
    meta = {
        **info,
        "base_ref": base,
        "parent_ref": head and head["generation_ref"],
        "attempt_ref": obs,
        "observed_at": observed,
        "observation_day": entry["observation_day"],
        "mode": capture.mode,
        "ranges": entry["ranges"],
    }
    ref, manifest = stage_generation(root, batch, {**frames, **pages}, meta)
    if manifest["attempt_ref"] != obs:
        obs = manifest["attempt_ref"]
        entry = read_json(root, obs["path"])
    return publish_head(root, ref, manifest), obs, entry


def _resolve_pending_head(
    root: Path,
    base: Json,
    head: Json,
    sessions: list[str],
) -> Json:
    """日历扩展后以原 O 解开待解析批次，并保留原观察水位。"""
    parent = head["generation_ref"]
    manifest = generation_manifest(root, parent, base)
    if not manifest["files"]["pending"]["rows"]:
        return head
    pending = frame_at(root, parent, manifest, "pending")
    first = pd.Timestamp(pending.observed_at.min())
    if first_close(sessions, first) is None:
        return head
    events, _, codes, _ = _prior_frames(root, base, head)
    history, base_codes = base_tables(root, base)
    resolved, waiting = _step_pending(pending, events, history, base_codes, codes, sessions)
    frames = {
        name: frame_at(root, parent, manifest, name)
        for name in manifest["files"]
        if name not in {"events", "pending"}
    }
    frames.update(events=resolved, pending=waiting)
    meta = {
        **manifest,
        "parent_ref": parent,
        "resolved_pending_events": len(resolved) - len(events),
    }
    batch = digest(json_bytes({"parent": parent, "sessions": sessions}))
    ref, stored = stage_generation(root, batch, frames, meta)
    return publish_head(root, ref, stored)


def _use_observation(
    root: Path,
    client: Any,
    day: str,
    sessions: list[str],
    now: Callable[[], pd.Timestamp],
) -> tuple[Json, Json | None, Json | None, Json]:
    started = shanghai(now())
    base = ensure_base(root, _stamp(started))
    head = read_head(root, base)
    if head is not None:
        head = _resolve_pending_head(root, base, head, sessions)
    if not _observation_target(day, sessions, started):
        return base, head, None, {"status": "historical"}
    if head and head["observation_day"] == started.strftime("%Y%m%d"):
        observation = head["attempt_ref"]
        return base, head, observation, read_json(root, observation["path"])
    if client is None:
        client = SwDailyClient(official_https=True)
    head, observation, entry = _observe(root, client, base, head, day, sessions, now, started)
    return base, head, observation, entry


def sync_day(
    root: Path,
    client: Any,
    *,
    day: str,
    sessions: list[str],
    now: Callable[[], pd.Timestamp] = now_shanghai,
    observation_only: bool = False,
) -> Json:
    """调用方持日更锁；纯观察重试不发布任何当日投影。"""
    base, head, observation, entry = _use_observation(root, client, day, sessions, now)
    if observation_only:
        return entry
    pinned = {"base_ref": base, "generation_ref": head and head["generation_ref"]}
    view = resolve_view(root, day, pinned=pinned)
    display = publish_projection(root, view)
    last_success = head and head["observed_at"] if entry["status"] != "historical" else None
    return {
        "schema_version": SCHEMA_VERSION,
        "provider": "tushare",
        "day": day,
        "status": entry["status"],
        "base_ref": base,
        "base_sha256": base["sha256"],
        "observation_ref": observation,
        "last_success_at": last_success,
        "view_ref": pinned,
        "visible_digest": view.visible_digest,
        "display_ref": display,
        "display_sha256": display["sha256"],
        "counts": entry.get("quality", {}),
        "gaps": {
            key: entry[key]
            for key in ("reason", "consecutive_gaps", "preceding_gaps")
            if key in entry
        },
    }
