"""E4-A 唯一命令入口，默认离线冻结，显式允许真实查询。"""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import pandas as pd
from loguru import logger
from pandas.testing import assert_frame_equal

from src.lazybull.common.config import get_logs_dir
from src.lazybull.data.sw_industry_pit import named_view, normalize_events, select_batch

from . import e4a_sw_artifacts as artifacts
from . import e4a_sw_audit as audit
from .e4a_sw_mapping import (
    CODE_FIELDS,
    MEMBER_FIELDS,
    SourceConflict,
    code_changes,
    normalize_codes,
    resolve_members,
)
from .e4a_sw_source import (
    READ_ERRORS,
    SHANGHAI,
    CollectionError,
    fetch_snapshot,
    pin_inputs,
    read_reference,
)
from .e4a_sw_transition import (
    DECISION_FIELDS,
    Clock,
    CodeViews,
    Plan,
    empty_deltas,
    groups_at,
    plan_transition,
)

TABLES = {
    "members": ["ts_code"],
    "deltas": list(empty_deltas().columns),
    "diff": list(audit.DIFF_SCHEMA),
    "exclusion_ledger": audit.LEDGER_COLUMNS,
    "code_changes": [
        *CODE_FIELDS[:3],
        "industry_name_old",
        "index_code_old",
        "industry_name_new",
        "index_code_new",
        "previous_code_for_index",
        "state",
    ],
    "transition_decisions": DECISION_FIELDS,
}
STABLE_KEYS = ["comparison", "day", "scope", "ts_code", "level", "industry_code", "state"]


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=SHANGHAI)


def _collect(run: Path) -> dict:
    # 正式客户端记录供应商异常原文。隔离该模块日志，仅留本工具的白名单回执。
    from src.lazybull.common.config import get_config
    from src.lazybull.data.tushare_client import TushareClient

    logger.disable("src.lazybull.data.tushare_client.core")
    logger.disable("src.lazybull.common.data_network")
    get_config()
    receipts = []

    def save(scope: str, frame: pd.DataFrame, record: dict) -> None:
        artifacts.write_frame(run / f"source/{scope}.parquet", frame)
        artifacts.write_json(run / f"source/{scope}.json", record)
        if "api" in record:
            receipts.append(record)

    try:
        capture = fetch_snapshot(TushareClient(official_https=True, verbose=False), _now, save)
    except CollectionError as exc:
        return {"state": exc.status, "reason": exc.reason, "scope": exc.scope, "receipts": receipts}
    except SourceConflict as exc:
        if exc.rows is not None:
            artifacts.write_frame(run / "source/conflict.parquet", exc.rows.astype("str"))
        return {"state": "blocked", "reason": exc.reason, "receipts": receipts}
    except ValueError:
        return {"state": "needs_evidence", "reason": "client_configuration", "receipts": receipts}

    prefix = f"attempt{capture.attempt}"
    first = [r["scope"] for r in receipts if r["scope"].startswith(f"{prefix}_l1_")]
    cross = [r["scope"] for r in receipts if r["scope"].startswith(f"{prefix}_l3_")]
    checked = cross or [f"{prefix}_market"]
    return {
        "state": "complete",
        "receipts": receipts,
        "observed_at": capture.observed.tz_convert(SHANGHAI).isoformat(),
        "original_observed_at": capture.observed.isoformat(),
        "original_timezone": str(capture.observed.tzinfo),
        "attempt": capture.attempt,
        "primary": first,
        "independent": checked,
        "code_scopes": [f"{prefix}_codes_{level}" for level in ("L1", "L2", "L3")],
    }


def _source_frames(run: Path, capture: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    records = {row["scope"]: row for row in capture["receipts"]}
    for scope in [*capture["primary"], *capture["independent"], *capture["code_scopes"]]:
        rec = records[scope]
        if rec["state"] != "complete" or not rec["page_rows"] or rec["page_rows"][-1] != 0:
            raise ValueError(f"来源未完结 {scope}")
        path = run / f"source/{scope}.parquet"
        if len(pd.read_parquet(path)) != sum(rec["page_rows"]):
            raise ValueError(f"来源页长不核平 {scope}")
    groups = [pd.read_parquet(run / f"source/{scope}.parquet") for scope in capture["code_scopes"]]
    codes = normalize_codes(groups)
    primary = pd.concat(
        [pd.read_parquet(run / f"source/{scope}.parquet") for scope in capture["primary"]],
        ignore_index=True,
    )
    independent = pd.concat(
        [pd.read_parquet(run / f"source/{scope}.parquet") for scope in capture["independent"]],
        ignore_index=True,
    )
    return primary, codes, _capture_counts(primary, independent, capture)


def _capture_counts(raw: pd.DataFrame, independent: pd.DataFrame, capture: dict) -> dict:
    keys = ["ts_code", "l1_code", "l2_code", "l3_code"]
    matched = (
        raw[keys]
        .drop_duplicates()
        .merge(
            independent[keys].drop_duplicates(),
            how="outer",
            on=keys,
            indicator=True,
        )
    )
    if matched["_merge"].ne("both").any():
        raise ValueError("离线重新核对两批来源的证券层级键不一致")
    all_pages = capture["receipts"]
    daily = [item for item in all_pages if item["scope"] in capture["primary"]]
    codes = [item for item in all_pages if item["scope"] in capture["code_scopes"]]
    return {
        "ranges": len(all_pages),
        "page_calls": sum(row["requests"] for row in all_pages),
        "pages": sum(row["pages"] for row in all_pages),
        "provider_scope_seconds": sum(row["seconds"] for row in all_pages),
        "daily_l1_ranges": len(daily),
        "daily_l1_page_calls": sum(row["requests"] for row in daily),
        "daily_l1_seconds": sum(row["seconds"] for row in daily),
        "classify_page_calls": sum(row["requests"] for row in codes),
        "primary_rows": len(raw),
        "independent_rows": len(independent),
        "exact_duplicate_rows": len(raw) - len(raw.drop_duplicates()),
        "caveat": "page_calls 为逻辑请求，客户端内部重试不计入",
    }


def _read_quotes(run: Path, frozen: dict, day: str | None) -> pd.DataFrame:
    sample = frozen["samples"].get(day)
    if sample is None:
        return pd.DataFrame({"ts_code": pd.Series(dtype="str")})
    return pd.read_parquet(run / sample["path"])


def _empty_tables() -> dict[str, pd.DataFrame]:
    out = {
        key: pd.DataFrame({column: pd.Series(dtype="str") for column in columns})
        for key, columns in TABLES.items()
    }
    out["deltas"] = empty_deltas()
    out["diff"] = out["diff"].astype(audit.DIFF_SCHEMA)
    out["exclusion_ledger"]["fixable"] = out["exclusion_ledger"]["fixable"].astype(bool)
    out["members"] = resolve_members(
        pd.DataFrame(columns=MEMBER_FIELDS), pd.DataFrame(columns=CODE_FIELDS)
    )
    out["coverage"] = pd.DataFrame(columns=audit.METRIC_COLUMNS)
    return out


def _code_views(
    old: pd.DataFrame,
    observed: pd.DataFrame,
    clock: Clock,
    members: pd.DataFrame,
) -> tuple[CodeViews, pd.DataFrame, pd.DataFrame]:
    changes = code_changes(old, observed)
    incompatible = changes.loc[~changes.state.isin(["unchanged", "added"])]
    members = members.copy()
    for level in ("l1", "l2", "l3"):
        affected = incompatible.loc[incompatible.level.eq(level.upper()), "index_code_new"]
        blocked = affected.dropna().unique()
        mask = members[f"{level}_code"].isin(blocked) & members.mapping_state.eq("mapped")
        members.loc[mask, "mapping_state"] = "changed_code_table"
    keys = CODE_FIELDS[:3]
    additions = observed.merge(changes.loc[changes.state.eq("added"), keys], on=keys)
    return CodeViews(old, additions, clock.observed), members, changes


def _checkpoint(
    history: pd.DataFrame,
    plan_codes: CodeViews,
    clock: Clock,
    members: pd.DataFrame,
    samples: pd.DataFrame,
) -> tuple[Plan, pd.DataFrame, pd.DataFrame, dict]:
    day = clock.checkpoint
    if day is None:
        previous = pd.DataFrame(
            columns=["ind_code", "sw_version"], index=pd.Index([], name="ts_code")
        )
        plan = plan_transition(previous, members, clock)
        return plan, previous, previous, {"state": "pending_calendar"}
    active = select_batch(history, day)
    index = (
        pd.Index(active.ts_code)
        .union(pd.Index(members.ts_code.dropna()))
        .union(pd.Index(samples.ts_code))
        .rename("ts_code")
    )
    old = named_view(active, plan_codes.old, index)
    plan = plan_transition(old, members, clock)
    new = groups_at(history, plan.deltas, plan_codes, day, index)
    repeated = plan_transition(new, members, clock, pending=plan.deltas)
    if not repeated.deltas.empty:
        raise AssertionError("重复观察生成第二次变化")
    assert_frame_equal(
        new, groups_at(history, plan.deltas, plan_codes, day, index), check_exact=True
    )
    changed = plan.deltas.set_index("ts_code", verify_integrity=True).ind_code
    if not new.ind_code.reindex(changed.index).eq(changed).all():
        raise AssertionError("接续日候选归属未应用")
    return (
        plan,
        old,
        new,
        {
            "state": (
                "real_same_day_quotes" if not samples.empty else "simulation_with_evidence_union"
            ),
            "day": day,
            "securities": len(index),
            "applied": len(changed),
            "idempotent": True,
        },
    )


def _compare(
    run: Path,
    frozen: dict,
    history: pd.DataFrame,
    archived: pd.DataFrame,
    observed_codes: pd.DataFrame,
    members: pd.DataFrame,
    clock: Clock,
    e_quotes: pd.DataFrame,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> list[audit.Comparison]:
    stock = pd.read_parquet(run / frozen["stocks"]["path"])
    comparisons = []
    day = frozen["D"]
    if day is not None:
        quotes = _read_quotes(run, frozen, day)
        stock_keys = pd.Index(members.ts_code.dropna())
        index = pd.Index(quotes.ts_code).union(stock_keys).rename("ts_code")
        old = named_view(select_batch(history, day), archived, index)
        current = audit.diagnostic_view(members, observed_codes, index, day, clock.observed)
        comparisons.append(audit.compare(old, current, members, stock, quotes, day))
    if clock.checkpoint is not None:
        tag = "E_same_day" if not e_quotes.empty else "E_simulated"
        comparisons.append(
            audit.compare(before, after, members, stock, e_quotes, clock.checkpoint, tag)
        )
    return comparisons


def _verification(
    run: Path,
    frozen: dict,
    source: dict,
    input_changed: bool,
) -> tuple[dict[str, pd.DataFrame], dict, dict, dict]:
    tables = _empty_tables()
    raw, archived, sessions = read_reference(run / "baseline")
    history = normalize_events(raw)
    clock = Clock(sessions, pd.Timestamp(source.get("observed_at", frozen["started_at"])), run.name)
    diagnostics = {"state": "no_complete_live_capture"}
    codes = CodeViews(archived)
    limitations = [] if frozen["receipt_verified"] else ["no_verified_D_receipt"]
    if source["state"] == "complete":
        primary, code_table, statistics = _source_frames(run, source)
        members = resolve_members(primary, code_table)
        codes, members, changes = _code_views(archived, code_table, clock, members)
        members["observed_at"], members["batch_id"] = clock.observed.isoformat(), clock.batch_id
        e_quotes = _read_quotes(run, frozen, clock.checkpoint)
        plan, before, after, diagnostics = _checkpoint(history, codes, clock, members, e_quotes)
        results = _compare(
            run, frozen, history, archived, code_table, members, clock, e_quotes, before, after
        )
        for item in ("detail", "coverage", "ledger"):
            name = {"detail": "diff", "coverage": "coverage", "ledger": "exclusion_ledger"}[item]
            if results:
                tables[name] = pd.concat([getattr(r, item) for r in results], ignore_index=True)
        tables.update(
            members=members,
            deltas=plan.deltas,
            code_changes=changes,
            transition_decisions=plan.decisions,
        )
        diagnostics.update(_mapping_metrics(primary, members, statistics))
        limitations.extend(_limitations(tables, diagnostics, frozen, clock))
    outcome = audit.history_check(
        run, frozen, history, tables["deltas"], codes, sessions, clock.observed
    )
    return (
        tables,
        outcome,
        diagnostics,
        audit.verdict(source["state"], outcome, limitations, input_changed),
    )


def _mapping_metrics(primary: pd.DataFrame, members: pd.DataFrame, statistics: dict) -> dict:
    mapped = members.mapping_state.eq("mapped")
    duplicates = statistics["exact_duplicate_rows"]
    if len(primary) != len(members) + duplicates:
        raise AssertionError("采集和映射行数未核平")
    return {
        "source": statistics,
        "mapped_rows": int(mapped.sum()),
        "isolated_rows": int((~mapped).sum()),
        "unique_stocks": int(members.ts_code.nunique()),
        "mapped_unique_stocks": int(members.loc[mapped, "ts_code"].nunique()),
        "mapping_states": {str(k): int(v) for k, v in members.mapping_state.value_counts().items()},
        "missing_vendor_in_date": int(members.vendor_in_date.fillna("").eq("").sum()),
    }


def _limitations(tables: dict, report: dict, frozen: dict, clock: Clock) -> list[str]:
    reasons = []
    if report["state"] != "real_same_day_quotes":
        reasons.append("no_real_E_quotes_or_calendar")
    if tables["exclusion_ledger"].state.eq("unresolved").any():
        reasons.append("unresolved_coverage")
    comparison = tables["diff"].loc[tables["diff"].comparison.eq("D")]
    if comparison.reason.astype("str").str.startswith("changed_", na=False).any():
        reasons.append("unattributed_snapshot_differences")
    if (
        tables["code_changes"]
        .state.isin(["missing_code", "renamed", "recoded", "index_changed", "parent_changed"])
        .any()
    ):
        reasons.append("unverified_code_table_change")
    if tables["transition_decisions"].state.eq("future_requires_confirmation").any():
        reasons.append("future_members_require_confirmation")
    if frozen["D"]:
        report["D_to_O_calendar_days"] = (
            clock.observed.date() - pd.Timestamp(frozen["D"]).date()
        ).days
    return reasons


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [key for key in STABLE_KEYS if key in frame]
    return frame.sort_values(keys, kind="stable", ignore_index=True) if keys else frame


def _write_results(
    run: Path,
    tables: dict[str, pd.DataFrame],
    history: dict,
    diagnostics: dict,
    outcome: dict,
) -> None:
    for name, frame in tables.items():
        if name == "coverage":
            artifacts.atomic(run / "coverage.csv", lambda p: _sorted(frame).to_csv(p, index=False))
        else:
            artifacts.write_frame(run / f"{name}.parquet", _sorted(frame))
    artifacts.write_json(run / "history_check.json", history)
    artifacts.write_json(run / "diagnostics.json", diagnostics)
    artifacts.write_json(run / "verdict.json", outcome)


def _fault_check(project: Path) -> dict:
    def interrupted(path: Path) -> None:
        path.write_bytes(b"incomplete")
        raise OSError("模拟写入中断")

    with TemporaryDirectory(prefix="e4a_fault_", dir=project / "temp") as tmp:
        sandbox = Path(tmp)
        target = sandbox / "capture.json"
        artifacts.write_json(target, {"generation": 1})
        try:
            artifacts.atomic(target, interrupted)
        except OSError:
            retained = artifacts.read_json(target) == {"generation": 1}
        if not retained or target.with_name("capture.json.tmp").exists():
            raise AssertionError("断点写入破坏上一完整代")
        try:
            artifacts.verify(sandbox)
        except ValueError:
            incomplete_rejected = True
        pins = pin_inputs([target])
        target.write_bytes(b"drift")
        drift = artifacts.changed_inputs(pins) == [str(target)]
        return {
            "basis": "synthetic_faults_in_temp",
            "interrupted_write_preserves_previous_generation": retained,
            "incomplete_manifest_rejected": incomplete_rejected,
            "input_drift_detected": drift,
            "other_scenarios": "定点测试覆盖来源错误、时钟、篡改、无网及重放",
        }


def _new_run(project: Path, run: Path, live: bool) -> dict:
    run.mkdir(parents=True, exist_ok=False)
    try:
        frozen, pins = artifacts.freeze(project, run, _now())
    except READ_ERRORS as exc:
        reason = str(exc)
        artifacts.write_json(
            run / "verdict.json",
            {
                "status": "blocked",
                "reasons": ["freeze_failed", reason],
                "production_enabled": False,
            },
        )
        raise
    source = _collect(run) if live else {"state": "offline_only", "receipts": []}
    changed = artifacts.changed_inputs(pins)
    artifacts.write_json(run / "source_status.json", source)
    try:
        results = _verification(run, frozen, source, bool(changed))
    except (AssertionError, *READ_ERRORS) as exc:
        artifacts.write_json(
            run / "verdict.json",
            {
                "status": "blocked",
                "reasons": ["verification_incomplete", type(exc).__name__],
                "production_enabled": False,
            },
        )
        raise
    final_drift = artifacts.changed_inputs(pins)
    if final_drift and not changed:
        changed = final_drift
        results = _verification(run, frozen, source, True)
    if source["state"] == "complete" and not changed:
        artifacts.write_json(run / "capture.json", source)
    artifacts.write_json(run / "input_check.json", {"changed": changed, "verified": not changed})
    artifacts.write_json(run / "fault_check.json", _fault_check(project))
    _write_results(run, *results)
    artifacts.seal(run, frozen)
    return results[-1]


def _replay(project: Path, run: Path) -> dict:
    artifacts.verify(run)
    frozen = artifacts.read_json(run / "freeze.json")
    source = artifacts.read_json(run / "source_status.json")
    changed = artifacts.read_json(run / "input_check.json")["changed"]
    results = _verification(run, frozen, source, bool(changed))
    root = project / "temp"
    destination = Path(mkdtemp(prefix=f"{run.name}_replay_", dir=root))
    _write_results(destination, *results)
    for name in results[0]:
        path = "coverage.csv" if name == "coverage" else f"{name}.parquet"
        read = pd.read_csv if name == "coverage" else pd.read_parquet
        assert_frame_equal(read(run / path), read(destination / path), check_exact=True)
    for name in ("history_check", "diagnostics", "verdict"):
        path = f"{name}.json"
        if artifacts.read_json(run / path) != artifacts.read_json(destination / path):
            raise AssertionError(f"复算指标变化 {path}")
    artifacts.verify(run)
    artifacts.write_json(destination / "replay_check.json", {"state": "exact", "run": run.name})
    logger.info("离线复算逐项一致 {}", destination)
    return results[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--fetch-live", action="store_true")
    command.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    project = Path(__file__).resolve().parents[2]
    try:
        run = artifacts.evidence_dir(project, args.run_id)
        mode = "replay" if args.replay else "capture"
        log = logger.add(
            Path(get_logs_dir()) / f"e4a_{run.name}_{mode}.log",
            level="INFO",
            encoding="utf-8",
            backtrace=False,
            diagnose=False,
        )
        try:
            outcome = (
                _replay(project, run) if args.replay else _new_run(project, run, args.fetch_live)
            )
            logger.info("E4-A {} {} {}", args.run_id, outcome["status"], outcome["reasons"])
        finally:
            logger.remove(log)
    except (AssertionError, *READ_ERRORS) as exc:
        logger.error("E4-A {} {}", args.run_id, exc)
        return 2
    return 2 if outcome["status"] == "blocked" else 0


if __name__ == "__main__":
    sys.exit(main())
