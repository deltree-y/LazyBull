"""按既定 2026 年接缝，用 v2 训练器拟合研究账户的尾段模型。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

from scripts.v2_p3.t5_arm_assembly import assemble_arm_orchestrator
from scripts.v2_p7.a_v2_baseline_fit import (
    SEEDS,
    SOURCE,
    SeedFit,
    file_sha,
    read_json,
    write_json,
)
from scripts.v2_p7.a_v2_baseline_inputs import TAIL, open_days, trade_calendar
from src.lazybull.v2.train.trainer import params_from_config
from src.lazybull.v2.train.walk_forward import training_core
from src.lazybull.v2.train.walk_forward.split_training import _label_delta
from src.lazybull.v2.train.walk_forward.utils import resolve_deploy_train_window


def tail_boundary(assembly: Any) -> dict[str, Any]:
    """尾段首信号日前一交易日为标签兑现上界。"""
    cal = trade_calendar()
    days = open_days(cal)
    before = days.index(TAIL) - 1
    params = params_from_config(assembly.config)
    delta = _label_delta(params.label_column)
    latest_mature = days[before - delta]
    start, end = resolve_deploy_train_window(
        cal, latest_mature, assembly.config.train_window_months // 12
    )
    if not start or end != latest_mature:
        raise ValueError("尾段外层训练窗无法由既定换模日对齐")
    dates = training_core.resolve_explicit_split_dates(start, end, params.val_ratio, days, delta)
    return {
        "dates": dates,
        "asof": days[before],
        "label_horizon_plus_entry": delta,
        "latest_mature_signal": latest_mature,
        "first_oos": TAIL,
    }


class TailSeedFit(SeedFit):
    """在实际拟合入口确认早停标签也已成熟。"""

    def __init__(self, path: Path, boundary: dict[str, Any]):
        super().__init__(path, None)
        self.boundary = boundary

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        latest = str(kwargs["df_val_for_group"]["trade_date"].max())
        if latest > self.boundary["latest_mature_signal"]:
            raise ValueError(f"尾段早停标签未兑现：{latest}，边界 {self.boundary}")
        return super().__call__(*args, **kwargs)


def train_tail(run: Path) -> None:
    folder = run / "folds/tail"
    folder.mkdir(parents=True, exist_ok=True)
    assembly = assemble_arm_orchestrator(
        SOURCE, run / "root", run / "runs", run_name="tail", write_batch=False
    )
    boundary = tail_boundary(assembly)
    boundary["dates"] = list(boundary["dates"])
    pin = folder / "boundary.json"
    if pin.exists() and read_json(pin) != boundary:
        raise ValueError("已登记的尾段训练边界有变")
    write_json(pin, boundary)
    result_path = folder / "fit_replay.json"
    if result_path.exists():
        version = read_json(result_path)["model_version"]
        path = assembly.registry.models_dir / f"v{version}_model.joblib"
        if file_sha(path) != read_json(result_path)["model_sha256"]:
            raise ValueError("尾段注册权重摘要变化")
        return
    started = perf_counter()
    with patch.object(training_core, "train_xgboost_model", TailSeedFit(folder, boundary)):
        version = int(
            assembly.trainer.train_fold(assembly.config, *boundary["dates"], assembly.store)
        )
    result = assembly.trainer.last_fold_result
    if result is None or result.model_version != version:
        raise RuntimeError("尾段注册后缺少同版本训练证据")
    stats = result.data_stats
    if stats["val_calib_end_date"] > boundary["latest_mature_signal"]:
        raise ValueError("尾段校准使用了换模前尚未兑现的标签")
    if not all((folder / f"seed{s}.json").is_file() for s in SEEDS):
        raise ValueError("尾段拟合缺种子证据")
    path = assembly.registry.models_dir / f"v{version}_model.joblib"
    write_json(
        result_path,
        {
            "model_version": version,
            "model_sha256": file_sha(path),
            "boundary": boundary,
            "train_rows": result.X_train_len,
            "validation_rows": result.X_val_len,
            "columns": result.feature_columns,
            "calibration_end": stats["val_calib_end_date"],
            "wall_seconds": perf_counter() - started,
        },
    )
