"""A2.0-Q（E2 季频滚动重训）隔离路径、协议冻结、SHA-256 校验与共享常量。"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.v2_p7.a20_earnings_source import BASE, R3, ROOT, YEAR, check_pin, read_json, sha

OUT = ROOT / "data/reports/v2_a20_quarterly_refit_20261218"
WORK = ROOT / "temp/a20q_work_20261218"
PROTO = ROOT / "docs/experiments/v2_a20_quarterly_refit_protocol_20261218.md"
STATE_FILE = ROOT / "temp/a20q_state_20261218.md"
METHODS = BASE / "methods"

USES = ("fit", "early_stop", "calibration")
SEEDS = (42, 61, 82)
BLOCK_DAYS = 20
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 42
CAPITAL = 1_000_000
TAIL_MID14_IDX = 40
TAIL_MID15_IDX = 105


def save_json(path: Path, obj: Any) -> None:
    """原子写入 JSON 文件（禁止 NaN）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def enter_methods() -> None:
    """将底层共享方法目录加入 sys.path。"""
    sys.dont_write_bytecode = True
    if str(METHODS) not in sys.path:
        sys.path.insert(0, str(METHODS))


def freeze() -> dict:
    """开工前冻结 E2 协议与上游收据 SHA-256；若已存在则严格验签。"""
    file = OUT / "freeze.json"
    if file.is_file():
        proof = read_json(file)
        for name, digest in proof["sha256"].items():
            check_pin(ROOT / name, digest)
        return proof
    paths = (
        PROTO,
        ROOT / "docs/experiments/a_full_source_rebuild_structured_continuation_20261124.md",
        BASE / "delivery.json",
        BASE / "input_inventory.json",
        BASE / "matrix_source_check.json",
        BASE / "history_sources.json",
        BASE / "history_source_files.json",
        BASE / "sample_check.json",
        YEAR / "fit/plan.json",
        YEAR / "fit/receipt.json",
        YEAR / "scores/receipt.json",
        YEAR / "accounts/receipt.json",
        R3 / "inputs/identity.json",
    )
    proof = {
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "candidate": "A2.0-Q",
        "control": "A2.0",
        "protocol": "E2",
        "capital": CAPITAL,
        "seeds": list(SEEDS),
        "tail_split_indices": [TAIL_MID14_IDX, TAIL_MID15_IDX],
        "bootstrap": {
            "block_days": BLOCK_DAYS,
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
        },
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    }
    save_json(file, proof)
    return proof


def update_state(
    completed: list[str], pending: list[str], notes: list[str], next_step: str
) -> None:
    """更新长任务外部化状态文档。"""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# A2.0-Q（E2 季频滚动重训）执行状态记录（2026-12-18）",
        "",
        f"更新时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 已完成",
        *(f"- {item}" for item in completed),
        "",
        "## 未完成",
        *(f"- {item}" for item in pending),
        "",
        "## 踩过的坑 / 核验备注",
        *(f"- {item}" for item in (notes or ["暂无"])),
        "",
        "## 下一步",
        f"- {next_step}",
        "",
    ]
    STATE_FILE.write_text("\n".join(lines), encoding="utf8")


__all__ = [
    "BASE",
    "BLOCK_DAYS",
    "BOOTSTRAP_REPEATS",
    "BOOTSTRAP_SEED",
    "CAPITAL",
    "METHODS",
    "OUT",
    "PROTO",
    "R3",
    "ROOT",
    "SEEDS",
    "STATE_FILE",
    "TAIL_MID14_IDX",
    "TAIL_MID15_IDX",
    "USES",
    "WORK",
    "YEAR",
    "check_pin",
    "enter_methods",
    "freeze",
    "read_json",
    "save_json",
    "sha",
    "update_state",
]
