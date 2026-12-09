"""按 A2.0 的行、列、目标和种子重训 A2.4，包括独立的 2025 年底固定模型。"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import pandas as pd
from loguru import logger

from scripts.v2_p7.a24_inputs import (
    BASE,
    CHANGED,
    OUT,
    WORK,
    YEAR,
    Values,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    replace_inputs,
    save,
    sha,
)
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha

enter_methods()
import train_models as native

USES = ("fit", "early_stop", "calibration")


def tables(
    name: str, group: str, columns: list[str], source: Values, asof: str
) -> tuple[dict, dict]:
    frames, pins = {}, {}
    yearly = name == "yearend_2025"
    for use in USES:
        marker = OUT / "matrices" / group / (use + ".json")
        while not marker.is_file():
            time.sleep(12)
        h = read_json(marker)
        base = BASE / "matrix_receipts/maintenance" / group / (use + ".json")
        pin = read_json(base)
        if yearly:
            name_in_fit = f"audit/matrix_receipts/maintenance/tail/{use}.json"
            fixed = YEAR / "fit" / name_in_fit
            check_pin(fixed, read_json(YEAR / "fit/receipt.json")["files"][name_in_fit])
            pin = read_json(fixed)
            assert pin["cutoff"] == asof
        assert (
            pin["full"] == columns
            and pin["maturity"] <= asof
            and pin["matrix_file_sha256"] == h["sha256"]
        )
        path = WORK / "matrices/maintenance" / group / (use + ".parquet")
        check_pin(path, h["sha256"])
        frame = pd.read_parquet(path)
        assert len(frame) == pin["rows"] and native.keys_sha(frame) == pin["keys_sha256"]
        assert matrix_sha(frame._label) == pin["label_sha256"]
        if use == "fit":
            assert matrix_sha(frame._weight) == pin["weight_sha256"]
        others = {c: matrix_sha(frame[c]) for c in columns if c not in CHANGED}
        change = replace_inputs(frame, columns, source, decayed=True)
        assert all(matrix_sha(frame[c]) == h0 for c, h0 in others.items())
        frames[use] = frame
        pins[use] = {
            **{
                k: pin[k]
                for k in (
                    "rows",
                    "bounds",
                    "maturity",
                    "label_sha256",
                    "weight_sha256",
                    "keys_sha256",
                )
            },
            "a20_matrix_sha256": h["sha256"],
            "parent_receipt": sha(fixed if yearly else base),
            "changed": change,
            "unchanged_columns": others,
        }
    return frames, pins


def group_fit(name: str, group: str, spec: dict, asof: str, machine: dict, source: Values) -> None:
    root = OUT / "models" / name
    note = root / "receipt.json"
    parent = YEAR / "fit" if name == "yearend_2025" else BASE / "models/maintenance" / group
    original = read_json(parent / "receipt.json")
    columns = original["arms"]["full"]["columns"]
    assert spec["full"] == columns and original["identity"]["asof"] == asof
    if note.exists():
        saved = read_json(note)
        assert saved["parent_receipt"] == sha(parent / "receipt.json") and saved["events"] == sha(
            OUT / "events.parquet"
        )
        for f, digest in saved["files"].items():
            check_pin(root / f, digest)
        return
    start = time.perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "full"
    folder.mkdir(exist_ok=True)
    frames, pins = tables(name, group, columns, source, asof)
    save(root / "matrix_inputs.json", pins)
    tag = {
        "version": "A2.4",
        "group": name,
        "clock": "maintenance",
        "asof": asof,
        "matrix_inputs": sha(root / "matrix_inputs.json"),
        "freeze": sha(OUT / "freeze.json"),
        "events": sha(OUT / "events.parquet"),
        "recipe": spec["recipe"],
    }
    trained = []
    print(f"{name} 三段实收矩阵对齐，开始三种子拟合", flush=True)
    for seed in native.SEEDS:
        fitted = native.fit_seed(folder, seed, columns, spec["recipe"], frames, machine)
        before = read_json(parent / "full" / f"seed{seed}.json")["input"]
        after = read_json(folder / f"seed{seed}.json")["input"]
        mutable = {"train_matrix_sha256", "validation_matrix_sha256"}
        assert {k: v for k, v in before.items() if k not in mutable} == {
            k: v for k, v in after.items() if k not in mutable
        }
        trained.append(fitted)
    calibrated = native.order_by_calibration(
        native.EnsembleModel(trained), frames["calibration"], columns, folder
    )
    meta = read_json(parent / "full/registry/v1_metadata.json")
    params = meta["train_params"].copy()
    for key in (
        "feature_missing_rate",
        "feature_missing_rate_stat",
        "best_iteration",
        "best_iteration_floor_triggered",
        "shared_input",
    ):
        params.pop(key, None)
    params["best_iterations_by_seed"] = {
        str(seed): m.best_iteration for seed, m in zip(native.SEEDS, trained, strict=True)
    }
    native.register_research_model(
        folder, calibrated, columns, pins["fit"], {**meta, "train_params": params}, tag
    )
    data = frames["calibration"]
    pred = native.seed_scores(calibrated, data[columns])
    assert not pred.fallback.any()
    native.parquet_atomic(
        pd.concat([data[["trade_date", "ts_code", "_label"]], pred], axis=1),
        folder / "calibration_scores.parquet",
    )
    desc = read_json(folder / "model.json")
    files = {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != note
    }
    save(
        note,
        {
            "identity": tag,
            "asof": asof,
            "parent_receipt": sha(parent / "receipt.json"),
            "events": tag["events"],
            "arms": {"full": desc},
            "fit_count": 3,
            "hardware": machine,
            "files": files,
            "seconds": time.perf_counter() - start,
        },
    )
    print(f"{name} 已封存三种子和校准顺序，用时 {time.perf_counter()-start:.1f} 秒", flush=True)


def run() -> None:
    logger.remove()
    freeze()
    inv = read_json(BASE / "input_inventory.json")
    plan = read_json(YEAR / "fit/plan.json")
    source = Values()
    with native.training_slot():
        machine = native.hardware_identity()
        for group, spec in inv["groups"].items():
            group_fit(group, group, spec, spec["asof"], machine, source)
            gc.collect()
        spec = inv["groups"]["tail"]
        assert (
            plan["columns"] == spec["full"]
            and plan["recipe"] == spec["recipe"]
            and plan["asof"] == "20251231"
        )
        group_fit("yearend_2025", "tail", spec, plan["asof"], machine, source)
    groups = [*inv["groups"], "yearend_2025"]
    save(
        OUT / "training.json",
        {
            "group_receipts": {g: sha(OUT / "models" / g / "receipt.json") for g in groups},
            "fits": 3 * len(groups),
        },
    )


if __name__ == "__main__":
    run()
