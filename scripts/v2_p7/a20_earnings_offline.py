"""在仅装入结构化原料的临时目录重算公告版本、披露时钟与快报单位证据。"""

from __future__ import annotations

import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import pandas as pd

from scripts.v2_p7 import a20_earnings_events as events
from scripts.v2_p7 import a20_earnings_source as source
from scripts.v2_p7 import a20_earnings_units as units
from scripts.v2_p7.a22_ar_structured_replay import permitted_path

PRODUCTS = (
    "forecast_versions.parquet",
    "express_versions.parquet",
    "formal_dates.parquet",
    "events_receipt.json",
    "express_unit_comparison.parquet",
    "units.json",
)


def inputs() -> set[Path]:
    paths = {
        source.OUT / "freeze.json",
        source.OUT / "api_receipt.json",
        source.OLD_CAL / "disclosure_date.parquet",
    }
    paths.update(source.ROOT / n for n in source.frozen()["sha256"])
    for family in ("forecast", "express", "income"):
        paths.update((source.ROOT / "data/raw" / family).glob("*.parquet"))
    for rec in source.read_json(source.OUT / "api_receipt.json")["parts"]:
        paths.add(source.OUT / "api" / rec["api"] / (rec["period"] + ".parquet"))
    return paths


def allowed(path: Path, stage: Path, registered: set[Path]) -> bool:
    resolved = path.resolve()
    if not permitted_path(resolved, stage):
        return False
    return resolved in registered if resolved.is_relative_to(stage) else True


def isolated(stage: Path, files: set[Path]) -> set[str]:
    root = source.ROOT
    out = stage / source.OUT.relative_to(root)
    r3, cal = stage / source.R3.relative_to(root), stage / source.OLD_CAL.relative_to(root)
    registered = {stage / p.relative_to(root) for p in files} | {out / p for p in PRODUCTS}
    active = [True]
    reads = set()

    def validate(path: Path) -> None:
        p = path.resolve()
        if not allowed(p, stage, registered):
            raise PermissionError(f"离线复算访问未登记输入 {p}")
        if p.is_relative_to(stage):
            reads.add(p.relative_to(stage).as_posix())

    def guard(event: str, args: tuple) -> None:
        if not active[0]:
            return
        if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request"}:
            raise PermissionError("离线计算阶段禁止网络访问")
        if event == "open" and isinstance(args[0], (str, bytes)):
            validate(Path(args[0].decode() if isinstance(args[0], bytes) else args[0]))

    parquet = pd.read_parquet

    def read_parquet(path: str | Path, *args: Any, **kwargs: Any) -> pd.DataFrame:
        validate(Path(path))
        return parquet(path, *args, **kwargs)

    with ExitStack() as stack:
        for module in (source, events, units):
            stack.enter_context(patch.multiple(module, ROOT=stage, OUT=out))
        stack.enter_context(patch.multiple(events, R3=r3, OLD_CAL=cal))
        stack.enter_context(patch.object(pd, "read_parquet", read_parquet))
        sys.addaudithook(guard)
        try:
            events.build()
            units.audit()
        finally:
            active[0] = False
    return reads


def run() -> None:
    root, out = source.ROOT, source.OUT
    paths = inputs()
    manifest = {p.relative_to(root).as_posix(): source.sha(p) for p in sorted(paths)}
    temp = (root / "temp").resolve()
    with TemporaryDirectory(dir=temp, prefix="a20_earnings_structured_") as directory:
        stage = Path(directory).resolve()
        if stage.parent != temp or stage.is_symlink():
            raise ValueError("复算临时目录越界")
        for rel, h in manifest.items():
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, dest)
            source.check_pin(dest, h)
        accessed = isolated(stage, paths)
        compared = {
            n: source.check_pin(stage / out.relative_to(root) / n, source.sha(out / n))
            for n in PRODUCTS
        }
    source.write_json(
        out / "structured_replay.json",
        {
            "network_during_computation": "blocked",
            "source_inputs": manifest,
            "paths_accessed": sorted(accessed),
            "exact_outputs": compared,
            "method_sha256": source.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    run()
