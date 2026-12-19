"""只读补验 E4-A 固定 r3，可独立封存行情及离线复算。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger
from pandas.testing import assert_frame_equal

from src.lazybull.common.config import get_logs_dir
from src.lazybull.data.sw_industry_pit import named_view, normalize_events, select_batch

from . import e4a_sw_artifacts as artifacts
from . import e4a_sw_attribution as attr
from . import e4a_sw_followup_inputs as inputs
from .e4a_sw_audit import diagnostic_view, history_check
from .e4a_sw_probe import _code_views, _now, _read_quotes, _source_frames
from .e4a_sw_source import READ_ERRORS, pin_inputs, read_reference
from .e4a_sw_transition import Clock, groups_at, visible_deltas

REQUIRED = {
    "freeze.json",
    "status_package.json",
    "verdict.json",
    "checks.json",
    "comparisons.parquet",
    "coverage.parquet",
    "coverage.csv",
    "exclusion_ledger.parquet",
    "status_conflicts.parquet",
    "attribution.parquet",
    "retained_sw2014.parquet",
    "parent_verdict.json",
}
PROTOCOL = Path("docs/plans/v2_stage2_e4a_r3_acceptance_followup_20261219.md")
BROKEN = (AssertionError, *READ_ERRORS)


def _verify(run: Path) -> dict:
    manifest = artifacts.read_json(run / "manifest.json")
    files = artifacts._files(run)
    frozen = artifacts.read_json(run / "freeze.json")
    if (
        manifest != {"schema": 1, "files": files, "identity": frozen}
        or not REQUIRED.issubset(files)
        or frozen["parent_sha256"] != inputs.PARENT_SHA
    ):
        raise ValueError("补验清单或文件摘要不符")
    return manifest


def _pin_project(project: Path) -> dict:
    paths = [project / PROTOCOL, project / artifacts.PROTOCOL]
    paths.extend(sorted((project / "scripts/v2_p7").glob("e4a_sw_*.py")))
    paths.extend(
        project / name
        for name in (
            "src/lazybull/data/sw_industry_pit.py",
            "src/lazybull/data/market_history.py",
            "src/lazybull/data/tushare_client/core.py",
        )
    )
    return {p.relative_to(project).as_posix(): h for p, h in pin_inputs(paths).items()}


def _freeze(project: Path, run: Path, now: pd.Timestamp, status_from: str | None) -> dict:
    root = project / "data"
    quotes = {d: inputs.capture_quote(root, run, d, now) for d in (inputs.PRE, inputs.E)}
    suspend = {
        d: inputs.capture_suspension(root, run, d, now) for d in (inputs.D, inputs.PRE, inputs.E)
    }
    return {
        "parent_run": inputs.PARENT,
        "parent_sha256": inputs.PARENT_SHA,
        "rules_version": 2,
        "D": inputs.D,
        "O": inputs.OBSERVED_AT,
        "E": inputs.E,
        "predecessor": inputs.PRE,
        "checked_at": now.isoformat(),
        "quotes": quotes,
        "suspend": suspend,
        "code": _pin_project(project),
        "status_from": status_from,
    }


def _reuse_status(project: Path, run: Path, frozen: dict, status_from: str) -> dict:
    source = artifacts.evidence_dir(project, status_from)
    manifest = _verify(source)
    package = artifacts.read_json(source / "status_package.json")
    frozen["status_from_manifest_sha256"] = pin_inputs([source / "manifest.json"])[
        source / "manifest.json"
    ]
    for name, entry in manifest["files"].items():
        if name.startswith("status/"):
            artifacts._copy_checked(source / name, run / name, entry["sha256"])
    if _verify(source) != manifest:
        raise ValueError("上市状态来源批次发生漂移")
    return package


def _read_sample(run: Path, record: dict, columns: list[str]) -> pd.DataFrame:
    if record["state"] != "captured":
        return pd.DataFrame({c: pd.Series(dtype="str") for c in columns})
    return pd.read_parquet(run / record["path"])


def _fixed_clock(parent: Path, identity: dict, sessions: list[str]) -> Clock:
    capture = artifacts.read_json(parent / "capture.json")
    clock = Clock(sessions, pd.Timestamp(capture["observed_at"]), parent.name)
    if (
        identity["D"] != inputs.D
        or clock.observed.isoformat() != inputs.OBSERVED_AT
        or clock.checkpoint != inputs.E
        or sessions[sessions.index(inputs.E) - 1] != inputs.PRE
    ):
        raise ValueError("r3 固定观察日或前一开市日不符")
    return clock


def _view_on(
    day: str,
    inputs_for_day: tuple[pd.DataFrame, pd.DataFrame],
    history: pd.DataFrame,
    deltas: pd.DataFrame,
    codes: object,
    observed_codes: pd.DataFrame,
    observation: pd.Timestamp,
    members: pd.DataFrame,
    stock: pd.DataFrame,
) -> pd.DataFrame:
    quotes, extra = inputs_for_day
    active = select_batch(history, day)
    keys = pd.Index(members.ts_code).union(pd.Index(quotes.ts_code))
    index = keys.union(pd.Index(extra.ts_code)).rename("ts_code")
    old = named_view(active, codes.old, index)
    current = diagnostic_view(members, observed_codes, index, day, observation)
    view = groups_at(history, deltas, codes, day, index)
    if day < inputs.E:
        assert_frame_equal(old, view, check_exact=True)
    tag = {inputs.D: "D_cross_date", inputs.PRE: "predecessor"}.get(day)
    tag = tag or ("E_same_day" if len(quotes) else "E_simulated")
    return attr.comparison(
        {"old": old, "source": current, "view": view}, members, quotes, stock, day, tag
    )


def _historical_check(
    parent: Path,
    identity: dict,
    history: pd.DataFrame,
    clock: Clock,
    deltas: pd.DataFrame,
    codes: object,
) -> dict:
    parent_check = history_check(
        parent, identity, history, deltas, codes, clock.sessions, clock.observed
    )
    if (
        parent_check != artifacts.read_json(parent / "history_check.json")
        or parent_check["future_leakage_days"]
        or not parent_check["event_clock_correct"]
        or any(row["state"] == "mismatch" for row in parent_check["samples"].values())
    ):
        raise AssertionError("r3 历史视图或时间边界复核失败")
    e = visible_deltas(deltas, inputs.E)
    if len(e) != 80 or e.ts_code.duplicated().any():
        raise AssertionError("r3 固定候选数或候选键不符")
    return parent_check


def _compare_days(
    parent: Path,
    run: Path,
    identity: dict,
    frozen: dict,
) -> tuple[dict, dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame]:
    raw, archived, sessions = read_reference(parent / "baseline")
    clock = _fixed_clock(parent, identity, sessions)
    history = normalize_events(raw)
    capture = artifacts.read_json(parent / "capture.json")
    _, observed, _ = _source_frames(parent, capture)
    members = pd.read_parquet(parent / "members.parquet")
    deltas = pd.read_parquet(parent / "deltas.parquet")
    stock = pd.read_parquet(parent / identity["stocks"]["path"])
    codes, mapped, _ = _code_views(archived, observed, clock, members)
    assert_frame_equal(members, mapped, check_exact=True)
    historical = _historical_check(parent, identity, history, clock, deltas, codes)
    quotes = {
        d: _read_sample(run, frozen["quotes"][d], artifacts.QUOTE_FIELDS)
        for d in (inputs.PRE, inputs.E)
    }
    quotes[inputs.D] = _read_quotes(parent, identity, inputs.D)
    extra = {
        inputs.D: members,
        inputs.PRE: select_batch(history, inputs.PRE),
        inputs.E: select_batch(history, inputs.E),
    }
    views = {
        d: _view_on(
            d, (q, extra[d]), history, deltas, codes, observed, clock.observed, members, stock
        )
        for d, q in quotes.items()
    }
    applied = views[inputs.E].set_index("ts_code").view_ind_code.reindex(deltas.ts_code)
    if not applied.eq(deltas.set_index("ts_code").ind_code).all():
        raise AssertionError("接续候选应用失败")
    return historical, quotes, views, pd.read_parquet(parent / "transition_decisions.parquet")


def _verdict(frozen: dict, status: dict, rows: pd.DataFrame, ledger: pd.DataFrame) -> dict:
    reasons = [
        frozen["quotes"][d]["state"] + "_" + d
        for d in (inputs.PRE, inputs.E)
        if frozen["quotes"][d]["state"] != "captured"
    ]
    if not status["complete"]:
        reasons.append("incomplete_listing_status")
    if status["blocked"]:
        reasons.append("status_conflict_or_pagination_violation")
    real_target = rows.disposition.eq("affects_target_slice") & rows.delta_or_d_change
    if (real_target & rows.change_disposition.eq("classification_cause_unverified")).any():
        reasons.append("unexplained_classification_difference_on_quoted_slice")
    target = ledger.scope.isin(["quotes", "main_board_quotes"])
    if (target & ledger.state.eq("unresolved")).any():
        reasons.append("unresolved_target_coverage")
    state = (
        "blocked" if status["blocked"] else ("needs_evidence" if reasons else "ready_for_review")
    )
    return {"status": state, "reasons": reasons, "production_enabled": False, "evidence_grade": "H"}


def _calculate(parent: Path, manifest: dict, run: Path, frozen: dict) -> tuple[dict, dict]:
    historical, quotes, views, decisions = _compare_days(parent, run, manifest["identity"], frozen)
    package = artifacts.read_json(run / "status_package.json")
    status, conflicts, facts = inputs.read_status(run, package, frozen.get("rules_version", 1))
    targets = attr.target_keys(views[inputs.D], decisions)
    events = {
        d: _read_sample(run, record, ["ts_code", "suspend_type"])
        for d, record in frozen["suspend"].items()
    }
    attribution = pd.concat(
        [
            attr.attribute(targets, status, views[d], quotes[d], events[d], d)
            for d in sorted(quotes)
        ],
        ignore_index=True,
    )
    all_views = pd.concat([views[d] for d in sorted(views)], ignore_index=True)
    listing = pd.concat(
        [
            attr.listing_at(
                views[d][["ts_code"]].merge(status, on="ts_code", how="left"), d, quotes[d]
            ).assign(day=d)
            for d in sorted(quotes)
        ]
    )
    coverage_input = (
        all_views if len(quotes[inputs.PRE]) else all_views.loc[all_views.day.ne(inputs.PRE)]
    )
    coverage, ledger = attr.coverage(coverage_input, listing)
    retained = attr.retention(views[inputs.E], decisions, views[inputs.D])
    if len(retained) != 1303:
        raise AssertionError("r3 同码旧版保留行数变化")
    tables = {
        "comparisons": all_views,
        "coverage": coverage,
        "exclusion_ledger": ledger,
        "retained_sw2014": retained,
        "attribution": attribution,
        "status_conflicts": conflicts,
    }
    checks = {
        "parent_history": historical,
        "status": facts,
        "quote_rows": {d: len(q) for d, q in quotes.items()},
        "predecessor_exact": bool(len(quotes[inputs.PRE])),
        "same_day_E": bool(len(quotes[inputs.E])),
        "r3_candidates": 80,
        "retained_sw2014": len(retained),
        "production_coverage_gate_registered": False,
    }
    outcome = _verdict(frozen, facts, attribution, ledger)
    return tables, {
        "parent_verdict": artifacts.read_json(parent / "verdict.json"),
        "checks": checks,
        "verdict": outcome,
    }


def _write_results(run: Path, tables: dict, records: dict) -> None:
    for name, frame in tables.items():
        artifacts.write_frame(run / f"{name}.parquet", frame)
    artifacts.atomic(run / "coverage.csv", lambda p: tables["coverage"].to_csv(p, index=False))
    for name, payload in records.items():
        artifacts.write_json(run / f"{name}.json", payload)


def new_run(project: Path, run: Path, status_from: str | None) -> dict:
    parent, manifest = inputs.verify_parent(project)
    run.mkdir(parents=True, exist_ok=False)
    try:
        frozen = _freeze(project, run, _now(), status_from)
        package = (
            _reuse_status(project, run, frozen, status_from)
            if status_from
            else inputs.fetch_status(run, _now)
        )
        artifacts.write_json(run / "freeze.json", frozen)
        artifacts.write_json(run / "status_package.json", package)
        tables, records = _calculate(parent, manifest, run, frozen)
        _write_results(run, tables, records)
        if inputs.verify_parent(project)[1] != manifest or _pin_project(project) != frozen["code"]:
            raise ValueError("补验输入或源码发生漂移")
        files = artifacts._files(run)
        if not REQUIRED.issubset(files):
            raise ValueError("补验证据未齐")
        artifacts.write_json(
            run / "manifest.json", {"schema": 1, "files": files, "identity": frozen}
        )
    except BROKEN as exc:
        artifacts.write_json(
            run / "verdict.json",
            {"status": "blocked", "production_enabled": False, "reasons": [str(exc)]},
        )
        raise
    return records["verdict"]


def replay(project: Path, run: Path) -> dict:
    parent, parent_manifest = inputs.verify_parent(project)
    manifest = _verify(run)
    tables, records = _calculate(parent, parent_manifest, run, manifest["identity"])
    with TemporaryDirectory(prefix=f"{run.name}_replay_", dir=project / "temp") as tmp:
        out = Path(tmp)
        _write_results(out, tables, records)
        for name in tables:
            path = f"{name}.parquet"
            assert_frame_equal(
                pd.read_parquet(run / path), pd.read_parquet(out / path), check_exact=True
            )
        for name in ["coverage.csv", *[f"{key}.json" for key in records]]:
            if (run / name).read_bytes() != (out / name).read_bytes():
                raise AssertionError(f"补验复算不一致 {name}")
    if _verify(run) != manifest or inputs.verify_parent(project)[1] != parent_manifest:
        raise ValueError("补验重放期间证据发生漂移")
    logger.info("{} 补验离线复算逐项一致", run.name)
    return records["verdict"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", choices=[inputs.PARENT])
    parser.add_argument("--run-id")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fetch-status", action="store_true")
    modes.add_argument("--status-from")
    modes.add_argument("--replay")
    args = parser.parse_args(argv)
    if args.replay is None and (args.run_id is None or args.parent is None):
        parser.error("新批次必须指定 --parent 和 --run-id")
    if args.replay and (args.run_id or args.parent):
        parser.error("离线复算只接受 --replay RUN_ID")
    project = Path(__file__).resolve().parents[2]
    try:
        run = artifacts.evidence_dir(project, args.replay or args.run_id)
        mode = "replay" if args.replay else "capture"
        sink = logger.add(
            Path(get_logs_dir()) / f"{run.name}_{mode}.log",
            encoding="utf-8",
            backtrace=False,
            diagnose=False,
        )
        try:
            outcome = (
                replay(project, run) if args.replay else new_run(project, run, args.status_from)
            )
            logger.info("{} {} {}", run.name, outcome["status"], outcome["reasons"])
        finally:
            logger.remove(sink)
    except BROKEN as exc:
        logger.error("补验失败 {}", exc)
        return 2
    return 2 if outcome["status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
