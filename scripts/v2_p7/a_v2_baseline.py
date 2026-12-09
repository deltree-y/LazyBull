"""在一个隔离研究目录内执行 P7 A 袖原 v2 基线第 0 步。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys

import psutil
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import N_FOLDS, PARENT, ROOT, bind_run, file_sha, write_json
from scripts.v2_p7.a_v2_baseline_inputs import END, materialize
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS, continuous_replay, replay_folds
from scripts.v2_p7.a_v2_baseline_report import check_pilot, publish_report
from scripts.v2_p7.a_v2_baseline_scores import score_all
from scripts.v2_p7.a_v2_baseline_tail import train_tail
from src.lazybull.v2.store.store_identity import workspace_identity


def run_fit(run: Path, pilot: bool) -> None:
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "scripts.v2_p7.a_v2_baseline_fit",
        run.name,
    ]
    if pilot:
        command.append("--pilot")
    subprocess.run(command, cwd=ROOT, check=True)


def run_phase(run: Path, phase: str) -> None:
    if phase in {"all", "pilot"}:
        run_fit(run, pilot=True)
        materialize(run, "20181126", "20190524")
        score_all(run, ("split00",))
        check_pilot(run)
        if phase == "pilot":
            return
    if phase in {"all", "inputs"}:
        materialize(run, "20181126", END)
    if phase in {"all", "fit"}:
        run_fit(run, pilot=False)
    if phase in {"all", "tail"}:
        train_tail(run)
    if phase in {"all", "scores"}:
        score_all(run, ALL_SEGMENTS)
    if phase in {"all", "replay"}:
        for mode in ("dated_st", "point_in_time"):
            replay_folds(run, mode, tuple(range(N_FOLDS)))
        continuous_replay(run)
    if phase in {"all", "report"}:
        publish_report(run)


def claim(path: Path, clear_stale: bool) -> None:
    if clear_stale and path.exists():
        pid = int(path.read_text(encoding="ascii"))
        if psutil.pid_exists(pid):
            raise RuntimeError(f"仍有进程 PID {pid} 持有 {path}")
        path.unlink()
    with path.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))


def snapshot_research_code(run: Path) -> None:
    identity = workspace_identity(ROOT)
    target = run / "code" / identity["source_digest"][:16]
    target.mkdir(parents=True, exist_ok=True)
    entries = {}
    for source in sorted(Path(__file__).parent.glob("a_v2_baseline*.py")):
        archived = target / source.name
        if not archived.exists():
            copyfile(source, archived)
        digest = file_sha(archived)
        if digest != file_sha(source):
            raise ValueError(f"取证源码复制后摘要不符：{archived}")
        entries[source.name] = digest
    write_json(target / "identity.json", {**identity, "research_sources": entries})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument(
        "--phase",
        default="all",
        choices=(
            "all", "pilot", "inputs", "fit", "tail", "scores", "replay", "report",
            "repair-pilot", "repair-all", "repair-scores", "repair-replay", "repair-report",
        ),
    )
    parser.add_argument("--parent-run", help="冻结权重修正阶段的只读父运行编号")
    parser.add_argument("--resume-after-interruption", action="store_true")
    args = parser.parse_args()
    ids = [args.run_id, *([args.parent_run] if args.parent_run else [])]
    if any(not value.isascii() or not value.replace("_", "").isalnum() for value in ids):
        parser.error("运行 ID 只允许 ASCII 字母、数字和下划线")
    repair = args.phase.startswith("repair-")
    if repair != bool(args.parent_run):
        parser.error("冻结权重修正阶段必须且只在该阶段指定 --parent-run")
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    run = PARENT / args.run_id
    if repair:
        from scripts.v2_p7.a_v2_baseline_repair import bind_repair, run_repair

        parent = bind_repair(run, args.parent_run)
        lock = run / "phase.pid"
        claim(lock, args.resume_after_interruption)
        try:
            run_repair(run, parent, args.phase)
        finally:
            lock.unlink()
        return
    bind_run(run)
    lock = run / "phase.pid"
    claim(lock, args.resume_after_interruption)
    try:
        snapshot_research_code(run)
        fit_lock = run / "fit.pid"
        if args.resume_after_interruption and fit_lock.exists():
            claim(fit_lock, True)
            fit_lock.unlink()
        run_phase(run, args.phase)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
