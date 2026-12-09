"""在 R3 已封存的真实拟合边界上配对重训并保存原分。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from loguru import logger

from scripts.v2_p3.t05b_fingerprint import resolve_sub_model_seed
from scripts.v2_p7.a_v2_baseline_fit import (
    SEEDS,
    SeedFit,
    file_sha,
    matrix_sha,
    read_json,
    write_json,
)
from scripts.v2_p7.a_v2_baseline_inputs import open_days, trade_calendar
from scripts.v2_p7.a_v2_baseline_scores import model_signal
from scripts.v2_p7.a_v2_joint_disclosure import FUND, HOLDER
from scripts.v2_p7.a_v2_joint_financial import CASH_SUPPORT, PROFIT_AGE
from scripts.v2_p7.a_v2_joint_inputs import (
    DEDT,
    EVENT_AGES,
    KEYS,
    NEW,
    R3,
    compare_columns,
    read_source,
)
from scripts.v2_p7.a_v2_step0_r3_fit import MODEL_PATH, keys_sha
from scripts.v2_p7.a_v2_step0_r3_inputs import R1, parquet_atomic
from src.lazybull.v2.common.freshness import apply_event_freshness_decay
from src.lazybull.v2.common.model_registry import ModelRegistry
from src.lazybull.v2.train.ensemble import EnsembleModel
from src.lazybull.v2.train.walk_forward.training_core import (
    _evaluate_train_result_val_daily,
    _seed_model_sort_score,
)

CHANGED = [DEDT, *HOLDER, *FUND]
PURPOSES = ("fit", "early_stop", "calibration", "oos")
SEED_COLUMNS = [f"seed_{seed}" for seed in SEEDS]


def paths_for(group: str, purpose: str) -> tuple[Path, dict]:
    folder = R3 / "groups" / group
    if purpose == "oos":
        proof = read_json(folder / "oos_matrix.json")
    else:
        proof = read_json(folder / "comparison.json")["actual"][purpose]
        if purpose == "calibration":
            proof = proof["matrix"]
    path = folder / f"corrected_{purpose}.parquet"
    if file_sha(path) != proof["file_sha256"]:
        raise ValueError(f"{group} {purpose} 的 R3 实收矩阵散列漂移")
    return path, proof


@lru_cache(maxsize=None)
def verify_ready_day(day: str) -> tuple[str, str]:
    receipts = list((R3 / "readiness").glob(f"*/{day}.json"))
    if len(receipts) != 1:
        raise ValueError(f"{day} 缺少唯一的父标签就绪证据")
    receipt = receipts[0]
    data = read_json(receipt)["ready"]
    if not data["ready"] or data["trade_date"] != day or data["status"] != "sealed":
        raise ValueError(f"{day} 原始标签尚未封存")
    label = R1 / "root/labels/y_ret_20" / f"{day}.parquet"
    digest = file_sha(label)
    if not digest.startswith(data["output_fingerprints"]["y_ret_20"]):
        raise ValueError(f"{day} y_ret_20 与父就绪分区不一致")
    return file_sha(receipt), digest


class MatrixInput:
    def __init__(self, run: Path, group: str):
        self.run, self.group = run, group
        registry = read_json(run / "inputs/registered_columns.json")
        self.columns = registry["groups"][group]
        self.checked = sorted(set(self.columns).intersection(registry["disclosure_columns"]))
        self.changed = sorted(set(self.columns).intersection(CHANGED))
        self.read_day = lru_cache(maxsize=18)(lambda day: read_source(run, day))

    def patch(self, frame: pd.DataFrame, *, decay: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        changed = pd.DataFrame(np.nan, index=frame.index, columns=self.changed + NEW)
        counts = {c: 0 for c in self.checked}
        absence = 0
        for day, rows in frame.groupby("trade_date", sort=False):
            source = self.read_day(day)
            index = pd.Index(rows["ts_code"], name="ts_code")
            absence += int((~index.isin(source.index)).sum())
            expected = source.reindex(index)
            cols = self.checked + EVENT_AGES
            expected_values = expected[list(dict.fromkeys(cols))].copy()
            if decay:
                expected_values, _ = apply_event_freshness_decay(expected_values, EVENT_AGES, 120.0)
            original = rows.set_index("ts_code")
            for col in self.changed:
                if col not in original:
                    raise ValueError(f"{day} {index[0]} {col} 实收矩阵漏列")
                original[col] = expected_values[col].astype(original[col].dtype)
            record = compare_columns(original, expected_values, self.checked)
            for col, count in record["missing_by_column"].items():
                counts[col] += count
            changed.loc[rows.index, :] = expected[self.changed + NEW].to_numpy(dtype=float)
        if absence:
            raise ValueError(f"{self.group} 实收矩阵有 {absence} 个键在完整源母表中不存在")
        values = frame.copy(deep=False)
        for col in self.changed:
            values[col] = changed[col].astype(frame[col].dtype)
        return (
            values,
            changed[NEW],
            {
                "rows": len(frame),
                "checked_columns": self.checked,
                "checked_cells": len(frame) * len(self.checked),
                "source_missing_by_column": counts,
                "omitted_keys": absence,
            },
        )

    def materialize(self, purpose: str) -> dict:
        folder = self.run / "groups" / self.group
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{purpose}_overlay.parquet"
        audit = out.with_suffix(".json")
        source, proof = paths_for(self.group, purpose)
        if audit.is_file():
            pin = read_json(audit)
            if pin["parent_sha256"] != proof["file_sha256"] or file_sha(out) != pin["sha256"]:
                raise ValueError(f"{self.group} {purpose} 断点散列漂移")
            return pin
        total = {c: 0 for c in self.checked}
        pieces = []
        selected = list(dict.fromkeys(KEYS + self.checked))
        for batch in pq.ParquetFile(source).iter_batches(batch_size=65536, columns=selected):
            base = batch.to_pandas()
            control, additional, record = self.patch(base, decay=True)
            for col, count in record["source_missing_by_column"].items():
                total[col] += count
            pieces.append(pd.concat([control[KEYS + self.changed], additional], axis=1))
        overlays = pd.concat(pieces, ignore_index=True)
        if len(overlays) != proof["rows"] or keys_sha(overlays) != proof["keys_sha256"]:
            raise ValueError(f"{self.group} {purpose} 股票日键或行序改变")
        parquet_atomic(overlays, out)
        pin = {
            "parent_sha256": proof["file_sha256"],
            "sha256": file_sha(out),
            "bounds": proof["bounds"],
            "rows": len(overlays),
            "keys_sha256": keys_sha(overlays),
            "cols": self.checked,
            "cells": len(overlays) * len(self.checked),
            "missing": total,
            "omitted": 0,
            "premature": 0,
            "differences": 0,
        }
        write_json(audit, pin)
        logger.info(
            "{} {} 实收公告核验 {} 行、{} 列", self.group, purpose, len(overlays), len(self.checked)
        )
        return pin


def load_matrix(run: Path, group: str, purpose: str, columns: list[str]) -> pd.DataFrame:
    path, proof = paths_for(group, purpose)
    table = pd.read_parquet(path)
    if (
        table[columns].columns.to_list() != proof["columns"]
        or keys_sha(table) != proof["keys_sha256"]
    ):
        raise ValueError(f"{group} {purpose} 基础列、原域或行序变化")
    for name, field in [("_label", "label_sha256"), ("_weight", "weights_sha256")]:
        if name in table and matrix_sha(table[name]) != proof[field]:
            raise ValueError(f"{group} {purpose} {name} 散列不一致")
    changed = pd.read_parquet(run / "groups" / group / f"{purpose}_overlay.parquet")
    pd.testing.assert_frame_equal(table[KEYS], changed[KEYS], check_exact=True)
    for name in changed.columns.drop(KEYS):
        table[name] = changed[name]
    return table


def coverage(run: Path, group: str, purpose: str) -> dict:
    path, _ = paths_for(group, purpose)
    proof = pd.read_parquet(path, columns=["fundamental_freshness_days", "cashflow_freshness_days"])
    added = pd.read_parquet(run / "groups" / group / f"{purpose}_overlay.parquet")
    support, age = added[CASH_SUPPORT], added[PROFIT_AGE]
    available = support.notna()
    versions: set[tuple] = set()
    support_versions: set[tuple] = set()
    different_versions: set[tuple] = set()
    clock_fields = {
        "fundamental_freshness_days": "fina__first",
        "cashflow_freshness_days": "cash__first",
    }
    usable_differences = dict.fromkeys(clock_fields, 0)
    both_different_days = 0
    for day, frame in added.groupby("trade_date", sort=False):
        src = read_source(run, day).reindex(frame["ts_code"])
        profit_versions = src["profit_evidence__first"]
        different_days = pd.Series(True, index=src.index)
        for existing, field in clock_fields.items():
            old = src[field]
            differing = profit_versions.ne(old) & (profit_versions.notna() | old.notna())
            usable_differences[existing] += int(differing.sum())
            different_days &= differing
        both_different_days += int(different_days.sum())
        for code, version in profit_versions.loc[profit_versions.notna()].items():
            versions.add((code, version))
        different_versions.update(
            profit_versions.loc[profit_versions.notna() & different_days].items()
        )
        for code, version in src.loc[
            src[CASH_SUPPORT].notna(), "cash_evidence_cash_versions"
        ].items():
            support_versions.add((code, version))
    contrasts = {col: age.ne(proof[col]) & (age.notna() | proof[col].notna()) for col in proof}
    different = {col: int(mask.sum()) for col, mask in contrasts.items()}
    return {
        "rows": len(added),
        "support_zero": int(support.eq(0).sum()),
        "support_nonzero": int((available & support.ne(0)).sum()),
        "support_missing": int((~available).sum()),
        "support_versions": len(support_versions),
        "age_present": int(age.notna().sum()),
        "age_versions": len(versions),
        "age_usable_clock_distinct_from": usable_differences,
        "age_usable_clock_distinct_both": both_different_days,
        "age_distinct_versions": len(different_versions),
        "age_distinct_from": different,
        "age_distinct_from_both": int(pd.DataFrame(contrasts).all(axis=1).sum()),
        "a_learnable": support.nunique(dropna=True) > 1,
        "age_learnable": age.nunique(dropna=False) > 1 and bool(different_versions),
    }


def ensemble_fit(
    folder: Path, train: pd.DataFrame, es: pd.DataFrame, columns: list[str], config: dict
) -> EnsembleModel:
    folder.mkdir(parents=True, exist_ok=True)
    fit = SeedFit(folder, expected=None)
    models = []
    for seed in SEEDS:
        result = fit(
            train[columns],
            train["_label"],
            es[columns],
            es["_label"],
            **config,
            random_state=seed,
            sample_weight=train["_weight"].to_numpy(),
            df_val_for_group=es[KEYS],
        )
        models.append(result[0])
    return EnsembleModel(models)


def register_research_model(
    target: Path,
    model: EnsembleModel,
    columns: list[str],
    fit: dict,
    parent_metadata: dict,
    shared: dict,
) -> None:
    registry_dir = target / "registry"
    registry = ModelRegistry(str(registry_dir))
    latest = registry.get_latest_version()
    if latest is None:
        latest = registry.register_model(
            model,
            parent_metadata["model_type"],
            *fit["bounds"],
            columns,
            parent_metadata["label_column"],
            fit["rows"],
            {**parent_metadata["train_params"], "shared_input": shared},
        )
    loaded, metadata = registry.load_model(latest)
    if metadata["feature_columns"] != columns or metadata["train_params"]["shared_input"] != shared:
        raise ValueError(f"{target} 研究模型注册身份变化")
    for original, restored in zip(model.models, loaded.models, strict=True):
        if original.get_booster().save_raw() != restored.get_booster().save_raw():
            raise ValueError(f"{target} 已注册模型的实际 Booster 不一致")
    artifact = registry_dir / metadata["model_file"]
    write_json(
        target / "model.json",
        {
            "version": latest,
            "file": artifact.relative_to(target).as_posix(),
            "sha256": file_sha(artifact),
            "columns": columns,
            "trees": [estimator.best_iteration + 1 for estimator in model.models],
        },
    )


def order_by_calibration(
    model: EnsembleModel, frame: pd.DataFrame, columns: list[str], target: Path
) -> EnsembleModel:
    """沿用原校准期 Top30 中位数和 RankIC IR 规则，保留全部三个种子。"""
    rows = []
    for estimator in model.models:
        metrics = _evaluate_train_result_val_daily(
            {"model": estimator, "df_val_split_original": frame, "feature_columns": columns},
            "_label",
            "regression",
            [30],
            emit_logs=False,
        )
        rows.append((_seed_model_sort_score(metrics), resolve_sub_model_seed(estimator), estimator))
    rows.sort(key=lambda item: item[0], reverse=True)
    write_json(
        target / "calibration_order.json",
        [
            {"seed": seed, "key": [float(x) if np.isfinite(x) else None for x in key]}
            for key, seed, _ in rows
        ],
    )
    return EnsembleModel([estimator for _, _, estimator in rows])


def matrices_and_fit(run: Path, group: str) -> None:
    started = perf_counter()
    job = MatrixInput(run, group)
    folder = run / "groups" / group
    completed = folder / "complete.json"
    if completed.is_file():
        for relative, digest in read_json(completed)["files"].items():
            if file_sha(folder / relative) != digest:
                raise ValueError(f"{group} 已封存产物变化 {relative}")
        return
    purposes = [p for p in PURPOSES if p != "oos" or group != "tail"]
    audits = {p: job.materialize(p) for p in purposes}
    availability = {p: coverage(run, group, p) for p in purposes}
    chosen = [
        name
        for name, check in [(CASH_SUPPORT, "a_learnable"), (PROFIT_AGE, "age_learnable")]
        if availability["fit"][check]
    ]
    write_json(folder / "coverage.json", {"purposes": availability, "included": chosen})
    train = load_matrix(run, group, "fit", job.columns)
    es = load_matrix(run, group, "early_stop", job.columns)
    parent = read_json(R3 / "groups" / group / "comparison.json")["actual"]
    parent_result = read_json(R3 / "groups" / group / "completed.json")
    delivery = read_json(R3 / "delivery_receipt.json")
    if file_sha(R3 / "groups" / group / "completed.json") != delivery["sha256"]["groups"][group]:
        raise ValueError(f"{group} 父运行组摘要与交付收据不一致")
    boundary = parent_result["boundary"]
    metadata_path = (R3 / parent_result["model_file"]).with_name(
        f"v{parent_result['model_version']}_metadata.json"
    )
    if file_sha(metadata_path) != parent_result["files"][metadata_path.relative_to(R3).as_posix()]:
        raise ValueError(f"{group} 父模型配方登记散列变化")
    parent_metadata = read_json(metadata_path)
    clock = open_days(trade_calendar())
    fit_start, fit_stop = boundary["dates"][0], boundary["dates"][-1]
    readiness = {day: verify_ready_day(day) for day in clock if fit_start <= day <= fit_stop}
    write_json(folder / "readiness.json", readiness)
    for purpose in ["fit", "early_stop", "calibration"]:
        _, proof = paths_for(group, purpose)
        mature = clock[clock.index(proof["bounds"][1]) + 21]
        if mature != proof["label_maturity"] or mature > boundary["asof"]:
            raise ValueError(f"{group} {purpose} 标签成熟越过历史边界")
    common = {
        p: {
            "base_sha256": matrix_sha(f[job.columns]),
            "keys_sha256": keys_sha(f),
            "label_sha256": matrix_sha(f["_label"]),
        }
        for p, f in [("fit", train), ("early_stop", es)]
    }
    common["fit"]["weight_sha256"] = matrix_sha(train["_weight"])
    control = ensemble_fit(folder / "control", train, es, job.columns, parent["config"])
    combo = (
        ensemble_fit(folder / "combo", train, es, job.columns + chosen, parent["config"])
        if chosen
        else control
    )
    del train, es
    calibration = load_matrix(run, group, "calibration", job.columns)
    for arm, model, columns in [
        ("control", control, job.columns),
        ("combo", combo, job.columns + chosen),
    ]:
        target = folder / arm
        target.mkdir(exist_ok=True)
        model = order_by_calibration(model, calibration, columns, target)
        register_research_model(target, model, columns, audits["fit"], parent_metadata, common)
        for purpose in ("calibration", "oos"):
            if purpose not in purposes:
                continue
            frame = (
                calibration
                if purpose == "calibration"
                else load_matrix(run, group, purpose, job.columns)
            )
            result = seed_scores(model, frame[columns])
            parquet_atomic(
                pd.concat([frame[KEYS + ["_label"]], result], axis=1),
                target / f"{purpose}_scores.parquet",
            )
    write_json(
        completed,
        {
            "group": group,
            "audits": audits,
            "new_fits": 6 if chosen else 3,
            "shared_input": common,
            "boundary": boundary,
            "recipe": parent["config"],
            "files": {
                p.relative_to(folder).as_posix(): file_sha(p)
                for p in folder.rglob("*")
                if p.is_file()
            },
            "seconds": perf_counter() - started,
        },
    )


def seed_scores(
    model: EnsembleModel, matrix: pd.DataFrame, fallback: pd.Series | None = None
) -> pd.DataFrame:
    predictions, seeds = [], []
    for estimator in model.models:
        raw = estimator.predict(matrix)
        bad = ~np.isfinite(raw)
        if bad.any():
            raw[bad] = estimator.predict(matrix.loc[bad])
        predictions.append(raw)
        seeds.append(f"seed_{resolve_sub_model_seed(estimator)}")
    if set(seeds) != set(SEED_COLUMNS) or len(seeds) != len(SEED_COLUMNS):
        raise ValueError(f"模型种子与登记 42/61/82 不同，实际 {seeds}")
    members = np.stack(predictions)
    missing = ~np.isfinite(members).all(axis=0)
    avg, median = members.mean(axis=0), np.median(members, axis=0)
    if missing.any():
        if fallback is None or missing.all() or not np.isfinite(fallback.loc[missing]).all():
            raise ValueError("真实种子预测含未恢复的非有限值，须恢复该段对应种子")
        avg[missing] = median[missing] = fallback.loc[missing]
    return pd.DataFrame(members.T, index=matrix.index, columns=seeds)[SEED_COLUMNS].assign(
        mean=avg, median=median, fallback=missing
    )


def score_segment(run: Path, segment: str) -> None:
    group = "split13" if segment == "seam" else segment
    folder = run / "groups" / group
    output = run / "scores" / segment
    output.mkdir(parents=True, exist_ok=True)
    baseline = MatrixInput(run, group)
    source = R3 / "folds" / segment / "corrected_scoring_input.parquet"
    receipt = read_json(source.with_name("frozen_scores.json"))
    if file_sha(source) != receipt["scoring_input_sha256"]:
        raise ValueError(f"{segment} R3 资格域评分文件散列变化")
    parent_id = read_json(R3 / "groups" / group / "completed.json")["model_version"]
    signal = model_signal(R3 / MODEL_PATH, parent_id)
    all_rows = pd.read_parquet(source)
    items = {arm: [] for arm in ("control", "combo")}
    score_audits = []
    identities = {arm: read_json(folder / arm / "model.json") for arm in items}
    files = {arm: folder / arm / identities[arm]["file"] for arm in items}
    for arm, path in files.items():
        if file_sha(path) != identities[arm]["sha256"]:
            raise ValueError(f"{segment} {arm} 权重摘要漂移")
    saved = output / "receipt.json"
    if saved.is_file():
        pin = read_json(saved)
        if (
            pin["models"] != identities
            or pin["r3_input"] != receipt["scoring_input_sha256"]
            or pin["scoring_audit_sha256"] != file_sha(output / "scoring_audit.json")
            or any(file_sha(output / name) != value for name, value in pin["files"].items())
        ):
            raise ValueError(f"{segment} 评分断点证据变化")
        return
    models = {arm: joblib.load(path) for arm, path in files.items()}
    columns = {arm: identities[arm]["columns"] for arm in items}
    if sorted(all_rows["trade_date"].unique()) != receipt["days"]:
        raise ValueError(f"{segment} 排名日历与父收据不同")
    for day, frame in all_rows.groupby("trade_date", sort=False):
        clean, extra, audit = baseline.patch(frame, decay=False)
        data = signal._build_model_input(pd.Timestamp(day), clean)
        if data is None:
            raise ValueError(f"{day} 原评分数值门拒绝干净矩阵")
        _, original = data
        table = pd.concat([original, extra], axis=1)
        raw = baseline.read_day(day).reindex(clean["ts_code"])
        expected_fields = list(dict.fromkeys(baseline.checked + EVENT_AGES))
        expected, _ = apply_event_freshness_decay(raw[expected_fields].copy(), EVENT_AGES, 120.0)
        scored_input = original.copy(deep=False).set_axis(expected.index)
        compare_columns(scored_input, expected, baseline.checked)
        score_audits.append(
            {
                "day": day,
                **audit,
                "base_sha256": matrix_sha(original),
                "new_sha256": matrix_sha(extra),
                "support_zero": int(extra[CASH_SUPPORT].eq(0).sum()),
                "support_nonzero": int(
                    (extra[CASH_SUPPORT].notna() & extra[CASH_SUPPORT].ne(0)).sum()
                ),
                "support_missing": int(extra[CASH_SUPPORT].isna().sum()),
                "age_present": int(extra[PROFIT_AGE].notna().sum()),
            }
        )
        clean_scores = seed_scores(models["control"], table[columns["control"]])
        for arm in items:
            predictions = (
                clean_scores
                if arm == "control"
                else seed_scores(models[arm], table[columns[arm]], clean_scores["mean"])
            )
            rollup = "mean" if arm == "control" else "median"
            part = pd.concat([clean[KEYS], predictions], axis=1).assign(score=predictions[rollup])
            ranked = part.sort_values("score", ascending=False)
            items[arm].append(ranked.assign(rank=np.arange(1, len(ranked) + 1)))
    for arm, parts in items.items():
        parquet_atomic(pd.concat(parts, ignore_index=True), output / f"{arm}.parquet")
    write_json(output / "scoring_audit.json", score_audits)
    write_json(
        output / "receipt.json",
        {
            "days": receipt["days"],
            "r3_input": receipt["scoring_input_sha256"],
            "files": {p.name: file_sha(p) for p in output.glob("*.parquet")},
            "models": identities,
            "scoring_audit_sha256": file_sha(output / "scoring_audit.json"),
        },
    )
