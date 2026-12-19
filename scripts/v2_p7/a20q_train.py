"""A2.0-Q（E2）16 个新增季度截点 × 3 种子 RTX 5070 Ti GPU 串行重训与校准封装。"""

from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a20q_common import (
    BASE,
    OUT,
    ROOT,
    SEEDS,
    USES,
    WORK,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save_json,
    sha,
)
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha

enter_methods()
import train_models as native  # noqa: E402


def _load_mid_tables(mid_name: str, mid_spec: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """加载并验签单个季度组的 fit/early_stop/calibration 三段矩阵。"""
    frames, pins = {}, {}
    asof = mid_spec["asof"]
    columns = mid_spec["columns"]
    for use in USES:
        marker = OUT / "matrices" / mid_name / f"{use}.json"
        rec = read_json(marker)
        if rec["asof"] != asof or rec["maturity"] > asof or rec["columns"] != columns:
            raise ValueError(f"{mid_name}/{use} 矩阵收据元数据异常")
        pq_path = WORK / "matrices" / mid_name / f"{use}.parquet"
        check_pin(pq_path, rec["matrix_file_sha256"])
        frame = pd.read_parquet(pq_path)
        assert len(frame) == rec["rows"] and native.keys_sha(frame) == rec["keys_sha256"]
        assert matrix_sha(frame["_label"]) == rec["label_sha256"]
        assert np.isfinite(frame["_label"]).all()
        if use == "fit":
            assert matrix_sha(frame["_weight"]) == rec["weight_sha256"]
            assert np.isfinite(frame["_weight"]).all() and frame["_weight"].gt(0).all()
        frames[use] = frame
        pins[use] = {
            "receipt_sha256": sha(marker),
            **{
                k: rec[k]
                for k in (
                    "rows",
                    "bounds",
                    "days",
                    "maturity",
                    "keys_sha256",
                    "label_sha256",
                    "weight_sha256",
                    "matrix_file_sha256",
                )
            },
        }
    return frames, pins


def _clean_train_params(meta: dict, trained: list) -> dict:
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
        str(seed): m.best_iteration for seed, m in zip(SEEDS, trained, strict=True)
    }
    return params


def fit_mid_group(mid_name: str, mid_spec: dict, machine: dict) -> dict:
    """单组 3 种子 GPU 拟合、校准排序与收据落盘（支持断点续传）。"""
    root = OUT / "models" / mid_name
    note = root / "receipt.json"
    freeze_sha = sha(OUT / "freeze.json")
    schedule_sha = sha(OUT / "quarterly_schedule.json")

    if note.is_file():
        saved = read_json(note)
        assert saved["identity"]["freeze"] == freeze_sha
        assert saved["identity"]["schedule"] == schedule_sha
        assert saved["asof"] == mid_spec["asof"]
        for rel, digest in saved["files"].items():
            check_pin(root / rel, digest)
        print(f"{mid_name} 已通过 SHA-256 校验，跳过", flush=True)
        return saved

    start = time.perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "full"
    folder.mkdir(exist_ok=True)
    frames, pins = _load_mid_tables(mid_name, mid_spec)
    save_json(root / "matrix_inputs.json", pins)

    columns = mid_spec["columns"]
    recipe = mid_spec["recipe"]
    tag = {
        "version": "A2.0-Q",
        "group": mid_name,
        "parent_group": mid_spec["parent_group"],
        "clock": "maintenance",
        "asof": mid_spec["asof"],
        "first_oos": mid_spec["first_oos"],
        "matrix_inputs": sha(root / "matrix_inputs.json"),
        "freeze": freeze_sha,
        "schedule": schedule_sha,
        "recipe": recipe,
    }

    trained = []
    print(f"{mid_name}（asof={mid_spec['asof']}，{len(columns)} 列）开始 3 种子 GPU 拟合", flush=True)
    for seed in SEEDS:
        fitted = native.fit_seed(folder, seed, columns, recipe, frames, machine)
        trained.append(fitted)

    calibrated = native.order_by_calibration(
        native.EnsembleModel(trained), frames["calibration"], columns, folder
    )
    parent_meta_path = (
        BASE / "models/maintenance" / mid_spec["parent_group"] / "full/registry/v1_metadata.json"
    )
    if parent_meta_path.is_file():
        meta = read_json(parent_meta_path)
    else:
        meta = read_json(ROOT / mid_spec["metadata_file"])
    params = _clean_train_params(meta, trained)
    native.register_research_model(
        folder, calibrated, columns, pins["fit"], {**meta, "train_params": params}, tag
    )

    cal = frames["calibration"]
    pred = native.seed_scores(calibrated, cal[columns])
    assert not pred["fallback"].any()
    native.parquet_atomic(
        pd.concat([cal[["trade_date", "ts_code", "_label"]], pred], axis=1),
        folder / "calibration_scores.parquet",
    )
    desc = read_json(folder / "model.json")
    files = {
        p.relative_to(root).as_posix(): sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != note
    }
    receipt = {
        "identity": tag,
        "asof": mid_spec["asof"],
        "best_iterations_by_seed": params["best_iterations_by_seed"],
        "calibration_order": read_json(folder / "calibration_order.json"),
        "arms": {"full": desc},
        "fit_count": len(SEEDS),
        "hardware": machine,
        "files": files,
        "seconds": time.perf_counter() - start,
    }
    save_json(note, receipt)
    print(f"{mid_name} 完成，用时 {receipt['seconds']:.1f}s", flush=True)
    return receipt


def run() -> None:
    """串行训练 16 组季度中间截点模型（mid00..mid15，共 48 次 GPU 拟合）。"""
    logger.remove()
    freeze()
    schedule = read_json(OUT / "quarterly_schedule.json")
    mid_groups = schedule["mid_groups"]
    receipts = {}
    with native.training_slot():
        machine = native.hardware_identity()
        for mid_name, mid_spec in mid_groups.items():
            fit_mid_group(mid_name, mid_spec, machine)
            receipts[mid_name] = sha(OUT / "models" / mid_name / "receipt.json")
            gc.collect()
    save_json(
        OUT / "training.json",
        {
            "group_receipts": receipts,
            "n_groups": len(receipts),
            "fits": len(SEEDS) * len(receipts),
        },
    )
    print(f"全部 {len(receipts)} 组（{len(SEEDS) * len(receipts)} 次）GPU 拟合完成", flush=True)


if __name__ == "__main__":
    run()
