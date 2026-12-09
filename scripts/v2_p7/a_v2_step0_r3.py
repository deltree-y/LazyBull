"""P7 A 袖第 0 步第三轮研究入口，校验已完成分片后续跑。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import sleep

import psutil
from loguru import logger

from scripts.v2_p3.t05b_fingerprint import environment_identity
from scripts.v2_p7.a_v2_baseline_fit import ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS
from scripts.v2_p7.a_v2_baseline_scores import score_days_for_fold
from scripts.v2_p7.a_v2_step0_r3_fit import GROUPS, run_group
from scripts.v2_p7.a_v2_step0_r3_inputs import RUN, RUN_ID, frame_path, materialize
from src.lazybull.common.config import get_logs_dir
from src.lazybull.v2.store.store_identity import workspace_identity


@contextmanager
def phase_lock(name: str):
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / f"{name}.pid"
    if path.is_file():
        pid = int(path.read_text(encoding="ascii"))
        if psutil.pid_exists(pid):
            raise RuntimeError(f"{name} 仍由进程 {pid} 持有")
        path.unlink()
    with path.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def capture_code() -> None:
    target = RUN / "code"
    target.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path(__file__).parent.glob("a_v2_step0_r3*.py"))
    sources += sorted(Path(__file__).parent.glob("a_v2_baseline*.py"))
    hashes = {}
    for path in sources:
        copy = target / path.name
        copy.write_bytes(path.read_bytes())
        hashes[path.relative_to(ROOT).as_posix()] = file_sha(copy)
    identity = {
        "code_sha256": hashes,
        "workspace": workspace_identity(ROOT),
        "environment": environment_identity(),
    }
    pin = target / "identity.json"
    if pin.is_file() and read_json(pin) != identity:
        previous = read_json(pin)
        previous_hash = file_sha(pin)
        write_json(target / f"identity_{previous_hash[:16]}.json", previous)
    write_json(pin, identity)


def wait_for_inputs(days: list[str], producer: int | None) -> None:
    if producer is None:
        return
    sentinel = frame_path(RUN, max(days)).with_suffix(".json")
    while not sentinel.is_file():
        if not psutil.pid_exists(producer):
            raise RuntimeError(f"资料进程 {producer} 结束，缺 {sentinel.name}")
        sleep(30)


def fit_groups(pilot: bool = False, producer: int | None = None) -> None:
    logs = Path(get_logs_dir())
    logs.mkdir(parents=True, exist_ok=True)
    for name in GROUPS[:1] if pilot else GROUPS:
        wait_for_inputs(score_days_for_fold(name), producer)
        logfile = logs / f"{RUN_ID}_{name}.log"
        logger.info("拟合、早停、原校准及折外核验 {}，日志 {}", name, logfile)
        with logfile.open("a", encoding="utf-8") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.v2_p7.a_v2_step0_r3",
                    "group",
                    "--group",
                    name,
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )


def scores(frozen_only: bool = False, producer: int | None = None) -> None:
    from scripts.v2_p7.a_v2_step0_r3_score import write_segment_frozen, write_segment_refit

    for name in ALL_SEGMENTS:
        wait_for_inputs(score_days_for_fold(name), producer)
        write_segment_frozen(RUN, name)
        if not frozen_only:
            write_segment_refit(RUN, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("all", "inputs", "fit", "group", "scores", "accounts", "report")
    )
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--frozen-only", action="store_true")
    parser.add_argument("--input-producer", type=int)
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="INFO", colorize=False)
    logger.disable("src.lazybull.factors.consensus")
    phase = args.phase
    if phase == "group" and args.group is None:
        parser.error("group 阶段须指定组")
    with phase_lock(args.group if phase == "group" else phase):
        if phase in ("all", "fit"):
            capture_code()
        if phase in ("all", "inputs") and args.input_producer is None:
            materialize(RUN, pilot=args.pilot)
        if phase == "group":
            run_group(RUN, args.group)
        if phase in ("all", "fit") and not (phase == "all" and args.pilot):
            fit_groups(args.pilot, args.input_producer)
        if phase in ("all", "scores") and not args.pilot:
            scores(args.frozen_only, args.input_producer)
        if phase in ("all", "accounts") and not args.pilot:
            from scripts.v2_p7.a_v2_step0_r3_accounts import replay_accounts

            replay_accounts(
                RUN,
                (
                    ("r2", "events", "input")
                    if args.frozen_only
                    else ("r2", "events", "input", "refit")
                ),
            )
        if phase in ("all", "report") and not (args.pilot or args.frozen_only):
            if phase == "all":
                subprocess.run(
                    [sys.executable, "-m", "scripts.v2_p7.a_v2_step0_r3", "report"],
                    cwd=ROOT,
                    check=True,
                )
            else:
                from scripts.v2_p7.a_v2_step0_r3_report import publish

                publish(RUN)
        logger.info("{} 阶段 {} 完成", RUN_ID, phase)


if __name__ == "__main__":
    main()
