"""P7 A 袖两档组合筛选，首段过预定门才允许延长。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from time import perf_counter

from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import open_days, trade_calendar
from scripts.v2_p7.a_v2_joint_accounts import run_accounts
from scripts.v2_p7.a_v2_joint_cases import prove_cases
from scripts.v2_p7.a_v2_joint_fit import matrices_and_fit, score_segment
from scripts.v2_p7.a_v2_joint_inputs import EXT_GROUPS, FIRST_GROUPS, RUN, build_sources
from scripts.v2_p7.a_v2_joint_report import EXT_END, FIRST_END, publish


@contextmanager
def phase_lock():
    RUN.mkdir(parents=True, exist_ok=True)
    lock = RUN / "process.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def stage(name: str, *, inputs_ready: bool) -> None:
    started = perf_counter()
    if name == "extend" and not read_json(RUN / f"result_{FIRST_END}.json")["continue"]:
        raise ValueError("第一段两档未通过同一路径，禁止延长")
    groups = FIRST_GROUPS if name == "first" else EXT_GROUPS
    end = FIRST_END if name == "first" else EXT_END
    segments = groups if name == "first" else (*FIRST_GROUPS, "split12", "split13", "seam", "tail")
    code = ROOT / "scripts/v2_p7"
    write_json(
        RUN / f"code_{name}.json",
        {
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "files": {path.name: file_sha(path) for path in code.glob("a_v2_*.py")},
        },
    )
    clock = open_days(trade_calendar())
    if not inputs_ready:
        build_sources(RUN, groups)
    if not (RUN / f"inputs/complete_{end}.json").is_file():
        raise ValueError(f"{end} 公告资料未完成")
    prove_cases(RUN, clock)
    for group in groups:
        matrices_and_fit(RUN, group)
        score_segment(RUN, group)
        logger.info(
            "{} 组完工，用时 {:.2f} 分钟",
            group,
            read_json(RUN / "groups" / group / "complete.json")["seconds"] / 60,
        )
    if name == "extend":
        score_segment(RUN, "seam")
    run_accounts(RUN, segments, clock, end)
    write_json(
        RUN / f"wall_{name}.json",
        {"seconds": perf_counter() - started, "includes_inputs": not inputs_ready},
    )
    result = publish(RUN, end, segments)
    logger.info(
        "{} 研究净账已完成，{}，模型拟合 {} 次", name, result["decision"], result["new_fits"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs", "first", "extend"))
    parser.add_argument("--inputs-ready", action="store_true")
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="INFO", colorize=False)
    with phase_lock():
        if args.stage == "inputs":
            build_sources(RUN, FIRST_GROUPS)
        else:
            stage(args.stage, inputs_ready=args.inputs_ready)


if __name__ == "__main__":
    main()
