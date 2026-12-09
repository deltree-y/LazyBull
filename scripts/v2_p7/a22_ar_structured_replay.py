"""在只装入登记结构化输入的临时目录离线重算 A2.2、A2.3，并按字节核对。"""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

from scripts.v2_p7 import a22_ar_clock as clock
from scripts.v2_p7 import a22_ar_panel as panel
from scripts.v2_p7 import a22_ar_revisions as revisions
from scripts.v2_p7 import a22_ar_source as source
from scripts.v2_p7 import a22_ar_tables as tables
from scripts.v2_p7 import a23_ar_filed as filed

ROOT, OUT, BASE = source.ROOT, source.OUT, source.BASE
UPSTREAM = ROOT / "data/reports/v2_a_size_specialist_20261207/upstream"
AMENDMENT = ROOT / "docs/experiments/v2_a22_a23_structured_sources_20261208.md"


def input_paths() -> set[Path]:
    direct = {OUT / "freeze.json", OUT / "as_filed_freeze.json", OUT / "source_receipt.json",
              OUT / "tables/receipt.json", OUT / "versions_at_a23_freeze.md", UPSTREAM / "receipt.json",
              UPSTREAM / "receivables_samples.parquet", BASE / "panel_receipt.json"}
    for name in ("freeze.json", "as_filed_freeze.json"):
        for rel in source.read_json(OUT / name)["sha256"]:
            direct.add(ROOT / rel)
    # 两项均须由本次结构化复跑生成，此处不得复制旧答案。
    direct -= {OUT / "source_gate.json", OUT / "revision_receipt.json"}
    direct.update(OUT / "tables" / f"{name}.parquet" for name in source.FIELDS)
    direct.update(BASE / "panel" / name for name in source.read_json(BASE / "panel_receipt.json")["panel"])
    for period in source.PERIODS:
        day = f"{period[:4]}-{period[4:6]}-{period[6:8]}.parquet"
        direct.update(ROOT / "data/raw" / family / day for family in ("fina_indicator", "income"))
    return direct


def permitted_path(path: Path, staging: Path) -> bool:
    resolved = path.resolve()
    if resolved.suffix.lower() in {".pdf", ".html", ".htm", ".jpg", ".jpeg", ".png"}:
        return False
    if resolved.is_relative_to(staging):
        return True
    if resolved.is_relative_to(ROOT):
        code = (ROOT / "scripts", ROOT / "src", ROOT / "data/reports/v2_a_industry_macd_clock_20261207/methods")
        return resolved.suffix.lower() in {".py", ".pyc", ".pyd"} and any(resolved.is_relative_to(d) for d in code)
    return any(resolved.is_relative_to(Path(d).resolve()) for d in (sys.prefix, sys.base_prefix))


def isolated_run(staging: Path) -> set[str]:
    dest = staging / OUT.relative_to(ROOT)
    base = staging / BASE.relative_to(ROOT)
    reads: set[str] = set()
    active = [True]

    def validate(path: Path) -> None:
        if not permitted_path(path, staging):
            raise PermissionError(f"复跑访问了清单外的项目文件 {path}")
        if path.is_relative_to(staging):
            reads.add(path.relative_to(staging).as_posix())

    def audit(event: str, args: tuple) -> None:
        if not active[0]:
            return
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise PermissionError("来源核验必须离线")
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
            validate(p)

    original_read = pd.read_parquet

    def parquet(path: Path, *args, **kwargs) -> pd.DataFrame:
        validate(Path(path).resolve())
        return original_read(path, *args, **kwargs)

    sys.addaudithook(audit)
    try:
        with (patch.multiple(source, OUT=dest, ROOT=staging, BASE=base),
              patch.multiple(tables, OUT=dest, INPUT=dest / "tables"), patch.object(clock, "OUT", dest),
              patch.multiple(panel, OUT=dest, BASE=base), patch.multiple(revisions, OUT=dest, ROOT=staging),
              patch.multiple(filed, OUT=dest, ROOT=staging, BASE=base, DEST=dest / "as_filed"),
              patch.object(pd, "read_parquet", parquet)):
            clock.run()
            panel.run()
            revisions.run()
            filed.build()
    finally:
        active[0] = False
    return reads


def preserve_receipt(path: Path, receipt: dict) -> None:
    """重复运行不得改动已被后续研究引用的首次证明。"""
    if not path.exists():
        source.write_json(path, receipt)
        return
    existing = source.read_json(path)
    identity = {"run_at", "method_sha256"}
    if {k: v for k, v in existing.items() if k not in identity} != {
            k: v for k, v in receipt.items() if k not in identity}:
        raise ValueError("结构化复算的输入或产物与首次证明有变，原收据已保留")
    if existing["method_sha256"] != receipt["method_sha256"]:
        source.check_pin(path.with_name("structured_replay_at_first_verification.py"), existing["method_sha256"])


def run() -> None:
    inputs = input_paths()
    staging = ROOT / "temp" / f"a22_structured_replay_{uuid4().hex}"
    staging.mkdir()
    temp_root = (ROOT / "temp").resolve()
    if staging.resolve().parent != temp_root or staging.is_symlink():
        raise ValueError("结构化复算临时目录越界")
    try:
        for path in sorted(inputs):
            replica = staging / path.relative_to(ROOT)
            replica.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, replica)
        accessed = isolated_run(staging)
        dest = staging / OUT.relative_to(ROOT)
        generated = sorted(p for p in dest.rglob("*") if p.is_file()
                           and ROOT / p.relative_to(staging) not in inputs)
        compared = {}
        for p in generated:
            relative = p.relative_to(dest)
            compared[relative.as_posix()] = source.check_pin(OUT / relative, source.sha(p))
        if {f"{d}/{y}.parquet" for d in ("panel", "as_filed/panel") for y in range(2018, 2027)} - compared.keys():
            raise ValueError("两版的九个年度面板未全部重算")
        if {"clock_receipt.json", "source_gate.json", "revision_receipt.json", "as_filed/panel_receipt.json"} - compared.keys():
            raise ValueError("研究时钟、来源或修订报告未重算")
        receipt = {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "amendment_sha256": source.sha(AMENDMENT), "network": "blocked_during_rebuild",
                   "source_tables": list(source.FIELDS), "source_inputs": {
                   p.relative_to(ROOT).as_posix(): source.sha(p) for p in sorted(inputs)},
                   "staging_paths_accessed": sorted(accessed), "generated_sha256_equal": compared,
                   "method_sha256": source.sha(Path(__file__))}
        preserve_receipt(OUT / "structured_replay.json", receipt)
        print(f"{len(inputs)} 份限定输入，{len(compared)} 份重算产物逐字节一致")
    finally:
        shutil.rmtree(staging)


if __name__ == "__main__":
    run()
