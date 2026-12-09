"""在原 v2 拟合入口取证、比较并派发每折三个种子。"""

from __future__ import annotations

import gc
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from loguru import logger

from scripts.v2_p3.t5_arm_assembly import assemble_arm_orchestrator
from scripts.v2_p3.t5_arm_runner import build_arm_config_payload
from scripts.v2_p7.a_v2_baseline_fit import (
    FINAL,
    MONTHS,
    N_FOLDS,
    REFERENCE,
    SEEDS,
    SOURCE,
    SeedFit,
    file_sha,
    fit_input_receipt,
    matrix_sha,
    read_json,
    write_json,
)
from scripts.v2_p7.a_v2_baseline_inputs import open_days, trade_calendar
from scripts.v2_p7.a_v2_baseline_repair_scores import verify_files
from scripts.v2_p7.a_v2_baseline_tail import tail_boundary
from scripts.v2_p7.a_v2_step0_r3_inputs import KEYS, R1, frame_path, input_spec, parquet_atomic
from scripts.v2_p7.a_v2_step0_r3_store import stable_panel_reads
from src.lazybull.v2.common.model_registry import ModelRegistry
from src.lazybull.v2.train.trainer import params_from_config
from src.lazybull.v2.train.walk_forward import split_training, training_core
from src.lazybull.v2.train.walk_forward.split_training import _label_delta, evaluate_test_window
from src.lazybull.v2.train.walk_forward.utils import WalkForwardSplit

GROUPS = tuple(f"split{i:02d}" for i in range(N_FOLDS)) + ("tail",)
MODEL_PATH = Path("root/models/stock_selection")


def materialized_window(
    run: Path, start: str, end: str, fields: list[str], clock: list[str]
) -> tuple[pd.DataFrame, dict]:
    paths = [frame_path(run, day) for day in clock if start <= day <= end]
    if not paths:
        raise ValueError(f"没有公告源日期 {start} 至 {end}")
    hashes = {}
    for path in paths:
        digest = file_sha(path)
        if digest != read_json(path.with_suffix(".json"))["file_sha256"]:
            raise ValueError(f"{path.name} 公告源身份漂移")
        hashes[path.stem] = digest
    table = ds.dataset([str(p) for p in paths], format="parquet").to_table(columns=KEYS + fields)
    return table.to_pandas().set_index(KEYS, verify_integrity=True), hashes


def overlay(frame: pd.DataFrame, source: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """保留标签封存域和原行序，仅覆盖指定公告字段。"""
    keys = pd.MultiIndex.from_frame(frame[KEYS])
    if not keys.is_unique:
        raise ValueError("原训练帧日股键重复")
    positions = source.index.get_indexer(keys)
    missing = positions < 0
    output = frame.copy(deep=False)
    for name in fields:
        if name in frame:
            values = source[name].to_numpy(dtype=float)[np.maximum(positions, 0)]
            values[missing] = np.nan
            output[name] = values
    if missing.any():
        logger.warning(
            "统一公告源缺证键 {} 行，仅隔离公告字段，例 {}",
            int(missing.sum()),
            keys[missing][:3].tolist(),
        )
    return output


def decision(old: dict, corrected: dict, frozen: list[dict]) -> tuple[str, str]:
    if not all(old["upstream"] == receipt["input"] for receipt in frozen):
        return "refit", "R1 的实际输入散列未能完全复证"
    if all(old[name] == corrected[name] for name in ("fit", "early_stop", "config")):
        return "reuse", "实际拟合、早停和配方全同"
    return "refit", "实际拟合、早停或配方发生变化"


def row_matrix(
    path: Path, matrix: pd.DataFrame, keys: pd.DataFrame, label: pd.Series, weights: Any = None
) -> dict:
    frame = matrix.copy(deep=False)
    frame["_label"] = label.to_numpy()
    if weights is not None:
        frame["_weight"] = np.asarray(weights)
    for col in KEYS:
        frame[col] = keys[col].to_numpy()
    boundary = [str(keys["trade_date"].min()), str(keys["trade_date"].max())]
    parquet_atomic(frame, path)
    return {
        "rows": len(frame),
        "keys_sha256": keys_sha(keys),
        "bounds": boundary,
        "columns": matrix.columns.to_list(),
        "dtypes": [str(d) for d in matrix.dtypes],
        "matrix_sha256": matrix_sha(matrix),
        "missing_counts": matrix.isna().sum().to_dict(),
        "label_sha256": matrix_sha(label),
        "weights_sha256": None if weights is None else matrix_sha(weights),
        "file_sha256": file_sha(path),
    }


def keys_sha(frame: pd.DataFrame) -> str:
    return matrix_sha(pd.util.hash_pandas_object(frame[KEYS], index=False).to_numpy())


def compare_matrices(left: Path, right: Path, old: dict, corrected: dict) -> dict:
    if old["rows"] != corrected["rows"] or old["keys_sha256"] != corrected["keys_sha256"]:
        return {"type": "row_domain", "old_rows": old["rows"], "new_rows": corrected["rows"]}
    if old["columns"] != corrected["columns"]:
        return {
            "type": "columns",
            "old_only": sorted(set(old["columns"]) - set(corrected["columns"])),
            "new_only": sorted(set(corrected["columns"]) - set(old["columns"])),
        }
    if (
        old["matrix_sha256"] == corrected["matrix_sha256"]
        and old["label_sha256"] == corrected["label_sha256"]
        and old["weights_sha256"] == corrected["weights_sha256"]
    ):
        return {"type": "same"}
    columns = (
        old["columns"] + ["_label"] + (["_weight"] if old["weights_sha256"] is not None else [])
    )
    old_batches = pq.ParquetFile(left).iter_batches(batch_size=32768, columns=KEYS + columns)
    new_batches = pq.ParquetFile(right).iter_batches(batch_size=32768, columns=KEYS + columns)
    counts = np.zeros(len(columns), dtype=np.int64)
    missing = counts.copy()
    first = None
    affected = 0
    offset = 0
    for old_part, new_part in zip(old_batches, new_batches, strict=True):
        lframe, rframe = old_part.to_pandas(), new_part.to_pandas()
        x, y = lframe[columns].to_numpy(), rframe[columns].to_numpy()
        delta = (x != y) & ~(np.isnan(x) & np.isnan(y))
        counts += delta.sum(axis=0)
        missing += (np.isnan(x) != np.isnan(y)).sum(axis=0)
        affected += int(delta.any(axis=1).sum())
        if first is None and delta.any():
            row, col = np.argwhere(delta)[0]

            def finite_or_none(value: float) -> float | None:
                return float(value) if np.isfinite(value) else None

            first = {
                **lframe.iloc[row][KEYS].to_dict(),
                "row": int(offset + row),
                "column": columns[col],
                "old": finite_or_none(x[row, col]),
                "new": finite_or_none(y[row, col]),
                "reason": "公告可用版本、字段补齐或财报截面派生",
            }
        offset += len(lframe)
    return {
        "type": "values",
        "first": first,
        "rows": affected,
        "changes_by_column": dict(zip(columns, counts.tolist())),
        "missing_changes_by_column": dict(zip(columns, missing.tolist())),
    }


class CaptureComplete(Exception):
    """拟合入参已封存，原权重帧的取证在真正拟合前返回。"""


class MatrixCapture:
    def __init__(self, folder: Path, prefix: str, cutoff: str, clock: list[str], delta: int):
        self.folder, self.prefix = folder, prefix
        self.cutoff, self.clock, self.delta = cutoff, clock, delta
        self.keys: dict[str, pd.DataFrame] = {}
        self.calibration: dict = {}
        self.prepare = training_core.prepare_training_data
        self.weights = training_core._build_sample_weights

    def mature(self, latest: str) -> str:
        if latest not in self.clock:
            raise ValueError(f"无法核实标签上界 {latest}")
        mature = self.clock[self.clock.index(latest) + self.delta]
        if mature > self.cutoff:
            raise ValueError(f"标签于 {mature} 成熟，晚于可用边界 {self.cutoff}")
        return mature

    def prepare_data(self, *args: Any, **kwargs: Any) -> Any:
        result = self.prepare(*args, **kwargs)
        if not self.calibration:
            columns, stats, calib = result[4], result[7], result[8]
            if calib.empty:
                raise ValueError("原配方的历史校准窗为空")
            label = args[1] if len(args) > 1 else kwargs["label_column"]
            path = self.folder / f"{self.prefix}_calibration.parquet"
            props = row_matrix(path, calib[columns], calib[KEYS], calib[label])
            props["label_maturity"] = self.mature(props["bounds"][1])
            self.calibration = {
                "matrix": props,
                "split_protocol": {k: v for k, v in stats.items() if k.startswith("val_")},
            }
        return result

    def build_weights(self, frame: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        self.keys["fit"] = frame[KEYS]
        return self.weights(frame, *args, **kwargs)

    def capture(
        self, fit: pd.DataFrame, y: pd.Series, val: pd.DataFrame, val_y: pd.Series, kwargs: dict
    ) -> dict:
        self.keys["early_stop"] = kwargs["df_val_for_group"][KEYS]
        snapshots = {
            "upstream": fit_input_receipt(fit, y, val, val_y, kwargs),
            "config": {
                k: v
                for k, v in kwargs.items()
                if k
                not in {"sample_weight", "df_val_for_group", "df_train_for_group", "random_state"}
            },
            "calibration": self.calibration,
        }
        for purpose, matrix, target, weights in (
            ("fit", fit, y, kwargs["sample_weight"]),
            ("early_stop", val, val_y, None),
        ):
            receipt = row_matrix(
                self.folder / f"{self.prefix}_{purpose}.parquet",
                matrix,
                self.keys[purpose],
                target,
                weights,
            )
            receipt["label_maturity"] = self.mature(receipt["bounds"][1])
            snapshots[purpose] = receipt
        return snapshots

    def old_call(self, *args: Any, **kwargs: Any) -> Any:
        record = self.capture(*args, kwargs)
        write_json(self.folder / "r1_matrix.json", record)
        raise CaptureComplete


class RefitCapture(MatrixCapture):
    def __init__(
        self,
        folder: Path,
        cutoff: str,
        clock: list[str],
        delta: int,
        old: dict,
        frozen: list[dict],
        parent: Path,
    ):
        super().__init__(folder, "corrected", cutoff, clock, delta)
        self.old, self.frozen, self.parent = old, frozen, parent
        self.route = None
        self.compared_input: dict | None = None
        self.fit = SeedFit(folder, expected=None)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        seed = kwargs["random_state"]
        if seed not in SEEDS:
            raise ValueError(f"未授权拟合种子 {seed}")
        if self.route is None:
            actual = self.capture(*args, kwargs)
            self.compared_input = actual["upstream"]
            self.route, reason = decision(self.old, actual, self.frozen)
            comparisons = {
                name: compare_matrices(
                    self.folder / f"r1_{name}.parquet",
                    self.folder / f"corrected_{name}.parquet",
                    self.old[name],
                    actual[name],
                )
                for name in ("fit", "early_stop")
            }
            write_json(
                self.folder / "comparison.json",
                {
                    "route": self.route,
                    "reason": reason,
                    "actual": actual,
                    "comparison": comparisons,
                    "frozen_verified": all(self.old["upstream"] == r["input"] for r in self.frozen),
                },
            )
            logger.info(
                "{} 原与修正输入比对完成，派发 {}，首个差异 {}",
                self.folder.name,
                self.route,
                comparisons["fit"].get("first"),
            )
        elif fit_input_receipt(*args, kwargs) != self.compared_input:
            raise ValueError(f"{self.folder.name} 种子 {seed} 的实际矩阵与该组已判定输入不同")
        if self.route == "reuse":
            expected = next(row for row in self.frozen if row["seed"] == seed)
            model = self.parent / f"seed{seed}.joblib"
            if file_sha(model) != expected["file_sha256"]:
                raise ValueError(f"{model} 旧权重散列漂移")
            return joblib.load(model)
        if not (self.folder / f"seed{seed}.json").is_file():
            marker = self.folder / f"seed{seed}.started"
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"seed": seed, "input": fit_input_receipt(*args, kwargs)}, stream)
        return self.fit(*args, **kwargs)


def group_boundary(assembly: Any, name: str, dates: list[str], params: Any) -> dict:
    if name == "tail":
        boundary = tail_boundary(assembly)
        if list(boundary["dates"]) != read_json(R1 / "folds/tail/boundary.json")["dates"]:
            raise ValueError("尾段原配方边界不符")
        return {**boundary, "dates": list(boundary["dates"])}
    frozen = read_json(REFERENCE / "folds" / name / "boundary.json")
    outer_start, outer_end = frozen["outer_train_start"], frozen["outer_train_end"]
    return {
        "dates": list(
            training_core.resolve_explicit_split_dates(
                outer_start, outer_end, params.val_ratio, dates, _label_delta(params.label_column)
            )
        ),
        "asof": outer_end,
        "first_oos": frozen["test_start"],
        "test_end": frozen["test_end"],
    }


def corrected_provider(
    original: Any, run: Path, clock: list[str], fields: list[str], hashes: dict
) -> Any:
    def provider(start: str, end: str) -> Any:
        frame = original(start, end)
        versions, used = materialized_window(run, start, end, fields, clock)
        hashes[f"{start}-{end}"] = used
        return replace(frame, df=overlay(frame.df, versions, fields))

    return provider


def load_assembly(run: Path) -> Any:
    config = build_arm_config_payload(SOURCE, N_FOLDS, FINAL, MONTHS, tuple(range(N_FOLDS)))
    if config != read_json(R1 / "identity.json")["config"]:
        raise ValueError("原配方签名和 R1 不一致")
    assembly = assemble_arm_orchestrator(
        SOURCE, R1 / "root", run / "runs", run_name="r3", write_batch=False
    )
    assembly.trainer._registry = ModelRegistry(str(run / MODEL_PATH))
    return assembly


def run_oos(
    folder: Path,
    name: str,
    boundary: dict,
    inputs: Any,
    trainer: Any,
    model: Any,
    features: list[str],
    params: Any,
) -> None:
    first, last = boundary["first_oos"], boundary["test_end"]
    dates = boundary["dates"]
    split = WalkForwardSplit(int(name[5:]), dates[0], dates[-1], first, last)
    frame = inputs(first, last)
    predict = split_training._predict_eval_scores

    def record_matrix(data: pd.DataFrame, estimator: Any, columns: list[str], recipe: Any) -> str:
        proof = row_matrix(
            folder / "corrected_oos.parquet", data[columns], data[KEYS], data[recipe.label_column]
        )
        write_json(folder / "oos_matrix.json", proof)
        return predict(data, estimator, columns, recipe)

    with patch.object(split_training, "_predict_eval_scores", record_matrix):
        result = evaluate_test_window(
            split,
            model,
            features,
            frame=frame,
            params=params,
            main_board_codes=trainer._main_board_codes,
            topk_values=[20, 30],
        )
    parquet_atomic(result.pop("topk_detail_df"), folder / "oos_daily_topk.parquet")
    write_json(folder / "oos.json", result)


def preserve_oos_matrix(run: Path, name: str) -> Path:
    """为已封存首折读回实际折外矩阵，继续使用该折登记权重。"""
    folder = run / "groups" / name
    direct = folder / "corrected_oos.parquet"
    recovered = folder / "oos_evidence" / "corrected_oos.parquet"
    if direct.is_file() or name == "tail":
        return direct
    if recovered.is_file() and recovered.with_name("oos_matrix.json").is_file():
        recovered_hash = read_json(recovered.with_name("oos_matrix.json"))["file_sha256"]
        if file_sha(recovered) != recovered_hash:
            raise ValueError(f"{name} 折外补充取证表摘要漂移")
        return recovered
    receipt = read_json(folder / "completed.json")
    assembly = load_assembly(run)
    trainer = assembly.trainer
    params = params_from_config(assembly.config)
    calendar = open_days(trade_calendar())
    original = trainer.make_frame_provider(assembly.config, params, assembly.store)
    events, reports = input_spec()
    revised = corrected_provider(
        original, run, calendar, [*events, *sum(events.values(), []), *reports], {}
    )
    model_file = run / receipt["model_file"]
    if file_sha(model_file) != receipt["files"][receipt["model_file"]]:
        raise ValueError(f"{name} 折外取证时权重散列漂移")
    model = joblib.load(model_file)
    features = read_json(model_file.with_name(f"v{receipt['model_version']}_features.json"))
    recovered.parent.mkdir(parents=True, exist_ok=True)
    with stable_panel_reads(assembly.store):
        run_oos(
            recovered.parent, name, receipt["boundary"], revised, trainer, model, features, params
        )
    pd.testing.assert_frame_equal(
        pd.read_parquet(recovered.parent / "oos_daily_topk.parquet"),
        pd.read_parquet(folder / "oos_daily_topk.parquet"),
        rtol=1e-6,
        atol=1e-10,
        check_exact=False,
    )
    return recovered


def verified_original(folder: Path) -> dict:
    old = read_json(folder / "r1_matrix.json")
    files = {
        "r1_fit.parquet": old["fit"]["file_sha256"],
        "r1_early_stop.parquet": old["early_stop"]["file_sha256"],
        "r1_calibration.parquet": old["calibration"]["matrix"]["file_sha256"],
    }
    verify_files(folder, files)
    return old


def run_group(run: Path, name: str, *, compare_only: bool = False) -> None:
    if name not in GROUPS:
        raise ValueError(f"未授权拟合组 {name}")
    started = perf_counter()
    parent = R1 / "folds" / name
    folder = run / "groups" / name
    folder.mkdir(parents=True, exist_ok=True)
    pin = folder / "completed.json"
    if pin.is_file():
        verify_files(run, read_json(pin)["files"])
        return
    assembly = load_assembly(run)
    trainer = assembly.trainer
    params = params_from_config(assembly.config)
    clock = open_days(trade_calendar())
    boundary = group_boundary(assembly, name, clock, params)
    if boundary["asof"] >= boundary["first_oos"]:
        raise ValueError(f"{name} 模型首次可用日不晚于边界")
    delta = _label_delta(params.label_column)
    dates = boundary["dates"]
    original_provider = trainer.make_frame_provider(assembly.config, params, assembly.store)

    def provider(start: str, end: str) -> Any:
        with stable_panel_reads(assembly.store, run / "readiness"):
            return original_provider(start, end)

    raw_pin = folder / "r1_matrix.json"
    if not raw_pin.is_file():
        raw = MatrixCapture(folder, "r1", boundary["asof"], clock, delta)
        try:
            with (
                patch.object(training_core, "prepare_training_data", raw.prepare_data),
                patch.object(training_core, "_build_sample_weights", raw.build_weights),
                patch.object(training_core, "train_xgboost_model", raw.old_call),
            ):
                original = provider(dates[0], dates[-1])
                training_core._train_model_on_window(
                    original,
                    params,
                    trainer._main_board_codes,
                    explicit_train_end=dates[1],
                    explicit_val_start=dates[2],
                )
        except CaptureComplete:
            del original
    if compare_only:
        return
    old = verified_original(folder)
    frozen = [read_json(parent / f"seed{seed}.json") for seed in SEEDS]
    events, reports = input_spec()
    fields = [*events, *sum(events.values(), []), *reports]
    hashes: dict = {}
    revised_provider = corrected_provider(provider, run, clock, fields, hashes)
    refit = RefitCapture(folder, boundary["asof"], clock, delta, old, frozen, parent)
    # 捕捉原真实入口时保留 prepare、权重、校准和训练器注册原配方。
    with (
        patch.object(trainer, "make_frame_provider", return_value=revised_provider),
        patch.object(training_core, "prepare_training_data", refit.prepare_data),
        patch.object(training_core, "_build_sample_weights", refit.build_weights),
        patch.object(training_core, "train_xgboost_model", refit),
    ):
        version = int(trainer.train_fold(assembly.config, *dates, assembly.store))
    fitted = trainer.last_fold_result
    trainer.frame_cache.clear()
    gc.collect()
    if len(fitted.model.models) != len(SEEDS):
        raise ValueError(f"{name} 注册集成成员数不符")
    if name != "tail":
        run_oos(
            folder,
            name,
            boundary,
            revised_provider,
            trainer,
            fitted.model,
            fitted.feature_columns,
            params,
        )
    files = [
        *folder.glob("*.json"),
        *folder.glob("*.parquet"),
        *folder.glob("*.joblib"),
        *(run / MODEL_PATH).glob(f"v{version}_*"),
    ]
    write_json(
        pin,
        {
            "group": name,
            "route": refit.route,
            "model_version": version,
            "model_file": (MODEL_PATH / f"v{version}_model.joblib").as_posix(),
            "seeds": list(SEEDS),
            "new_fits": len(SEEDS) if refit.route == "refit" else 0,
            "boundary": boundary,
            "source_files": hashes,
            "files": {p.relative_to(run).as_posix(): file_sha(p) for p in files},
            "seconds": perf_counter() - started,
        },
    )
