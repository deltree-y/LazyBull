"""由原存档与复建日表恢复 A2.0 实收矩阵，逐文件精确核对后供候选改值。"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import pyarrow as pa
from loguru import logger

from scripts.v2_p7.a24_inputs import (
    BASE,
    OUT,
    WORK,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)

enter_methods()
import history_matrices as original

USES = ("fit", "early_stop", "calibration", "oos")


def wait_file(path: Path) -> None:
    while not path.is_file():
        time.sleep(12)


def run() -> None:
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    published = OUT / "base_rebuild"
    original.RUN = published
    original.WORK = WORK
    sources = original.MatrixSources()
    read_market = sources.market

    def with_ready(clock: str, day: str, cols: tuple):
        wait_file(WORK / "daily" / clock / (day + ".json"))
        return read_market(clock, day, cols)

    sources.market = with_ready
    spec = read_json(BASE / "input_inventory.json")["groups"]
    bindings = read_json(BASE / "matrix_source_check.json")["matrices"]
    checks = {}
    for g, config in spec.items():
        for use in USES:
            key = f"{g}/{use}"
            if key not in bindings:
                assert (g, use) == ("tail", "oos")
                continue
            old = BASE / "matrix_receipts/maintenance" / g / (use + ".json")
            base = read_json(old)
            if use != "oos":
                model = read_json(BASE / "models/maintenance" / g / "receipt.json")
                check_pin(old, model["identity"]["inputs"][use]["receipt_sha256"])
            marker = OUT / "matrices" / g / (use + ".json")
            preserved = published / "matrix_receipts/maintenance" / g / (use + ".json")
            original.RUN = published
            path = WORK / "matrices/maintenance" / g / (use + ".parquet")
            if marker.is_file():
                prior = read_json(marker)
                check_pin(preserved, prior["rebuilt_receipt"])
                check_pin(old, prior["parent_receipt"])
                if path.is_file():
                    check_pin(path, prior["sha256"])
                    checks[key] = prior
                    continue
            if preserved.is_file() and not path.is_file():
                original.RUN = Path(tempfile.mkdtemp(dir=WORK, prefix=f"rebuild_{g}_{use}_"))
            fresh = original.create_matrix(
                "maintenance",
                g,
                use,
                config,
                bindings[key],
                sources,
                sha(BASE / "sample_check.json"),
            )
            for field in (
                "input",
                "rows",
                "bounds",
                "keys_sha256",
                "label_sha256",
                "weight_sha256",
                "maturity",
                "cutoff",
                "full",
                "day_columns",
                "missing_by_column",
                "matrix_file_sha256",
            ):
                if fresh[field] != base[field]:
                    raise ValueError(f"{key} 重建对照矩阵不符 {field}")
            checks[key] = {
                "parent_receipt": sha(old),
                "sha256": fresh["matrix_file_sha256"],
                "rows": fresh["rows"],
                "rebuilt_receipt": sha(preserved),
            }
            if marker.is_file():
                assert checks[key] == read_json(marker)
            else:
                save(marker, checks[key])
    save(OUT / "matrices.json", checks)


if __name__ == "__main__":
    run()
