"""A2.6 研究隔离路径、协议冻结、SHA-256 校验与共享常量。"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.v2_p7.a20_earnings_source import BASE, R3, ROOT, YEAR, check_pin, read_json, sha

OUT = ROOT / "data/reports/v2_a26_overnight_intraday_20261218"
WORK = ROOT / "temp/a26_overnight_intraday_work_20261218"
PROTO = ROOT / "docs/experiments/v2_a26_overnight_intraday_refit_protocol_20261218.md"
STATE_FILE = ROOT / "temp/a26_state_20261218.md"
METHODS = BASE / "methods"

NEW_RAW = ["intra_minus_ov_20", "intra_ret_10", "ov_ret_20"]
NEW_Z = [f"zscore_{col}" for col in NEW_RAW]
NEW_SZ = [f"{col}_sz" for col in NEW_Z]
ADDED_COLUMNS = [*NEW_Z, *NEW_SZ]

FEATURE_START = "20120901"
FEATURE_END = "20261030"
SEEDS = (42, 61, 82)
BLOCK_DAYS = 20
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 42


def save(path: Path, obj: Any) -> None:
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
    """开工前冻结协议与上游收据 SHA-256；若已存在则严格验签。"""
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
        "candidate": "A2.6",
        "control": "A2.0",
        "capital": 1_000_000,
        "seeds": list(SEEDS),
        "new_raw": list(NEW_RAW),
        "added_columns": list(ADDED_COLUMNS),
        "feature_range": [FEATURE_START, FEATURE_END],
        "bootstrap": {
            "block_days": BLOCK_DAYS,
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
        },
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    }
    save(file, proof)
    return proof


def update_state(
    completed: list[str], pending: list[str], notes: list[str], next_step: str
) -> None:
    """更新长任务外部化状态文档。"""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# A2.6 执行状态记录（2026-12-18）",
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
    "ADDED_COLUMNS",
    "BASE",
    "BLOCK_DAYS",
    "BOOTSTRAP_REPEATS",
    "BOOTSTRAP_SEED",
    "FEATURE_END",
    "FEATURE_START",
    "METHODS",
    "NEW_RAW",
    "NEW_SZ",
    "NEW_Z",
    "OUT",
    "PROTO",
    "R3",
    "ROOT",
    "SEEDS",
    "STATE_FILE",
    "WORK",
    "YEAR",
    "check_pin",
    "enter_methods",
    "freeze",
    "read_json",
    "save",
    "sha",
    "update_state",
]
