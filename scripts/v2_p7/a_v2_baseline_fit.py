"""A 袖第 0 步历史折训练，由原 v2 编排器负责切分、拟合和回放。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger

from scripts.v2_p3.t05b_fingerprint import environment_identity
from scripts.v2_p3.t05b_isolated_root import build_isolated_root
from scripts.v2_p3.t5_arm_assembly import assemble_arm_orchestrator
from scripts.v2_p3.t5_arm_executors import _ledger_versions
from scripts.v2_p3.t5_arm_runner import build_arm_config_payload
from src.lazybull.v2.store.store_identity import workspace_identity
from src.lazybull.v2.train.walk_forward import training_core

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PARENT = DATA / (
    "reports/p7_a_full_source_rebuild_20261124/a_rebuild_v1/baseline_recovery/v2_panel"
)
REFERENCE = DATA / "frozen_reference/v2_p3/t5_arm3_v2_panel_20261025"
SOURCE = "v2_panel"
N_FOLDS = 14
FINAL = "20260105"
MONTHS = 6
SEEDS = (42, 61, 82)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def matrix_sha(value: Any) -> str:
    array = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str((array.shape, array.dtype.str)).encode())
    digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def fit_input_receipt(
    train: pd.DataFrame,
    train_y: pd.Series,
    validation: pd.DataFrame,
    validation_y: pd.Series,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    weights = kwargs["sample_weight"]
    validation_keys = kwargs["df_val_for_group"][["trade_date", "ts_code"]]
    ordered_keys = pd.util.hash_pandas_object(validation_keys, index=False).to_numpy()
    return {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "columns": list(train.columns),
        "train_matrix_sha256": matrix_sha(train),
        "validation_matrix_sha256": matrix_sha(validation),
        "train_index_sha256": matrix_sha(train.index),
        "validation_keys_sha256": matrix_sha(ordered_keys),
        "train_label_sha256": matrix_sha(train_y),
        "validation_label_sha256": matrix_sha(validation_y),
        "weight_sha256": matrix_sha(weights),
    }


class SeedFit:
    """记录实际交给 XGBoost 的矩阵，允许同输入恢复已完成的种子。"""

    def __init__(self, path: Path, expected: dict[str, Any] | None):
        self.path = path
        self.expected = expected
        self.fit = training_core.train_xgboost_model

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        seed = kwargs["random_state"]
        receipt = fit_input_receipt(*args, kwargs)
        if self.expected and (
            len(receipt["columns"]) != self.expected["columns"]
            or receipt["columns"] != self.expected["ordered_columns"]
            or receipt["train_rows"] != self.expected["train_samples"]
            or receipt["validation_rows"] != self.expected["val_es_samples"]
        ):
            raise ValueError(f"冻结折训练输入边界不符，种子 {seed}，见 {self.path}")
        model_path = self.path / f"seed{seed}.joblib"
        receipt_path = self.path / f"seed{seed}.json"
        if receipt_path.is_file():
            saved = read_json(receipt_path)
            if saved["input"] != receipt or saved["file_sha256"] != file_sha(model_path):
                raise ValueError(f"种子 {seed} 的恢复输入或模型指纹不一致")
            logger.info("恢复已拟合种子 {}，证据 {}", seed, receipt_path)
            return joblib.load(model_path)

        started = perf_counter()
        result = self.fit(*args, **kwargs)
        model = result[0]
        booster = model.get_booster()
        config = json.loads(booster.save_config())
        device = config["learner"]["generic_param"]["device"]
        if not device.startswith("cuda"):
            raise RuntimeError(f"种子 {seed} 未在 CUDA 上训练，实际设备 {device}")
        temporary = model_path.with_suffix(".tmp")
        joblib.dump(result, temporary)
        temporary.replace(model_path)
        write_json(
            receipt_path,
            {
                "seed": seed,
                "input": receipt,
                "file_sha256": file_sha(model_path),
                "booster_sha256": hashlib.sha256(booster.save_raw()).hexdigest(),
                "device": device,
                "best_iteration": model.best_iteration,
                "rounds": booster.num_boosted_rounds(),
                "evaluation": model.evals_result(),
                "wall_seconds": perf_counter() - started,
            },
        )
        logger.info("种子 {} 已拟合并封存，最佳轮 {}", seed, model.best_iteration)
        return result


def bind_run(run: Path) -> Path:
    config = build_arm_config_payload(SOURCE, N_FOLDS, FINAL, MONTHS, tuple(range(N_FOLDS)))
    reference_config = read_json(REFERENCE / "t5_arm_evidence.json")["config_payload"]
    if config != reference_config:
        raise RuntimeError("当前 v2 装配与归档配置不一致")
    inputs = {
        name: file_sha(DATA / name)
        for name in (
            "features/manifest.json",
            "clean/stock_basic.parquet",
            "raw/trade_cal.parquet",
        )
    }
    identity = {
        "workspace": workspace_identity(ROOT),
        "training_source_sha256": file_sha(Path(__file__)),
        "config": config,
        "environment": environment_identity(),
        "inputs": inputs,
        "reference_input_snapshot": file_sha(REFERENCE / "consumption_snapshot.json"),
        "continuous_account": {
            "anchor": "20190329",
            "start": "20190401",
            "end": "20261029",
            "initial_cash": [1000000, 2000000],
            "seam_start": "20260106",
            "tail_start": "20260203",
            "trading_days_per_year": 252,
            "baseline_inputs_sha256": file_sha(
                DATA / "reports/p7_operating_monthly_economic_20261116/run_r3/baseline_inputs.json"
            ),
        },
    }
    path = run / "identity.json"
    if path.is_file():
        saved = read_json(path)
        # 账户和报告可在 GPU 拟合期间开发，训练源码与输入仍须保持一致。
        if {**saved, "workspace": identity["workspace"]} != identity:
            raise RuntimeError(f"恢复时训练身份已变化，见 {path}")
        return run / "root"
    if run.exists():
        raise FileExistsError(f"运行目录存在且缺身份清单：{run}")
    root = build_isolated_root(run, DATA, extra_fresh_dirs=("runs",))
    write_json(path, identity)
    return root


def run_fold(run: Path, root: Path, index: int) -> None:
    name = f"split{index:02d}"
    fold = run / "folds" / name
    fold.mkdir(parents=True, exist_ok=True)
    complete = fold / "fit_replay.json"
    if complete.exists():
        return
    expected = read_json(REFERENCE / "folds" / name / "boundary.json")
    ordered = read_json(
        REFERENCE / "root/models/stock_selection" / f"v{index + 1}_features.json"
    )
    expected.update(columns=len(ordered), ordered_columns=ordered)
    registered = _ledger_versions(root, (index,))[index]
    if registered is not None and not all((fold / f"seed{seed}.json").is_file() for seed in SEEDS):
        raise RuntimeError(f"{name} 已有模型，但种子训练证据不全")
    assembly = assemble_arm_orchestrator(
        SOURCE, root, run / "runs", run_name=name, summary_name=name, write_batch=True
    )
    started = perf_counter()
    seed_fit = SeedFit(fold, expected)
    with patch.object(training_core, "train_xgboost_model", seed_fit):
        wf_id = assembly.orchestrator.run(
            assembly.config,
            N_FOLDS,
            FINAL,
            assembly.trainer,
            assembly.store,
            test_window_months=MONTHS,
            selected_split_indices=[index],
            skip_training=registered is not None,
            start_model_version=None if registered is None else registered - index,
            skip_training_eval=True,
        )
    batch = run / "runs" / wf_id
    if not (batch / "folds" / name / "daily.parquet").is_file():
        raise RuntimeError(f"{name} 未产生回测账本，运行 {wf_id}")
    version = _ledger_versions(root, (index,))[index]
    model_path = root / "models/stock_selection" / f"v{version}_model.joblib"
    write_json(
        complete,
        {
            "wf_run_id": wf_id,
            "model_version": version,
            "model_sha256": file_sha(model_path),
            "wall_seconds": perf_counter() - started,
            "reference_boundary": expected,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not args.run_id.isascii() or not args.run_id.replace("_", "").isalnum():
        parser.error("运行 ID 只允许 ASCII 字母、数字和下划线")
    if not xgb.build_info()["USE_CUDA"]:
        raise RuntimeError("当前 XGBoost 构建缺少 CUDA")
    run = PARENT / args.run_id
    root = bind_run(run)
    pid = run / "fit.pid"
    with pid.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        for index in range(1 if args.pilot else N_FOLDS):
            run_fold(run, root, index)
    finally:
        pid.unlink()


if __name__ == "__main__":
    main()
