"""A2.6 16 组 × 3 种子 RTX 5070 Ti GPU 串行重训与新增 6 列 Gain 重要性汇总。"""

from __future__ import annotations

import gc
import time

import pandas as pd
from loguru import logger

from scripts.v2_p7.a26_common import (
    ADDED_COLUMNS,
    BASE,
    OUT,
    SEEDS,
    WORK,
    YEAR,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a26_features import AddedFeatureStore
from scripts.v2_p7.a26_matrices import USES, attach_added_columns
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha

enter_methods()
import train_models as native  # noqa: E402


def load_group_tables(
    name: str,
    group: str,
    columns_a20: list[str],
    store: AddedFeatureStore,
    asof: str,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """加载 A2.0 三段实收矩阵，验签后左连接新增 6 列并做逐列零变化断言。"""
    frames, pins = {}, {}
    yearly = name == "yearend_2025"
    for use in USES:
        marker = OUT / "matrices" / group / f"{use}.json"
        h = read_json(marker)
        base_pin_path = BASE / "matrix_receipts/maintenance" / group / f"{use}.json"
        pin = read_json(base_pin_path)
        parent_pin_path = base_pin_path
        if yearly:
            rel = f"audit/matrix_receipts/maintenance/tail/{use}.json"
            parent_pin_path = YEAR / "fit" / rel
            check_pin(parent_pin_path, read_json(YEAR / "fit/receipt.json")["files"][rel])
            pin = read_json(parent_pin_path)
            assert pin["cutoff"] == asof
        assert pin["full"] == columns_a20
        assert pin["maturity"] <= asof
        assert pin["matrix_file_sha256"] == h["sha256"]
        pq_path = WORK / "matrices/maintenance" / group / f"{use}.parquet"
        check_pin(pq_path, h["sha256"])
        frame = pd.read_parquet(pq_path)
        assert len(frame) == pin["rows"] and native.keys_sha(frame) == pin["keys_sha256"]
        assert matrix_sha(frame["_label"]) == pin["label_sha256"]
        if use == "fit":
            assert matrix_sha(frame["_weight"]) == pin["weight_sha256"]

        dates = frame["trade_date"].astype(str).unique().tolist()
        added_df = store.for_dates(dates)
        joined, join_stats = attach_added_columns(
            frame,
            added_df,
            columns_a20,
            has_label=True,
            has_weight=(use == "fit"),
        )
        frames[use] = joined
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
            "parent_receipt": sha(parent_pin_path),
            "added_stats": join_stats,
        }
    return frames, pins


def compute_gain_share(models: list, columns: list[str]) -> dict:
    """统计 3 种子模型中新增 6 列占全部特征 total_gain 的份额。"""
    per_seed = {}
    mean_share = {col: 0.0 for col in ADDED_COLUMNS}
    for seed, model in zip(SEEDS, models, strict=True):
        scores = model.get_booster().get_score(importance_type="total_gain")
        total = float(sum(scores.values()))
        shares = {
            col: (float(scores.get(col, 0.0)) / total if total > 0 else 0.0)
            for col in ADDED_COLUMNS
        }
        shares["added_6_total_share"] = float(sum(shares.values()))
        per_seed[str(seed)] = {
            "total_gain_all": total,
            "num_features": len(columns),
            "shares": shares,
        }
        for col in ADDED_COLUMNS:
            mean_share[col] += shares[col] / len(SEEDS)
    mean_share["added_6_total_share"] = float(sum(mean_share[c] for c in ADDED_COLUMNS))
    return {"mean_share": mean_share, "by_seed": per_seed}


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


def group_fit(
    name: str,
    group: str,
    spec: dict,
    asof: str,
    machine: dict,
    store: AddedFeatureStore,
) -> dict:
    """单组 3 种子 GPU 拟合、校准排序与收据落盘（支持断点续传）。"""
    root = OUT / "models" / name
    note = root / "receipt.json"
    parent = YEAR / "fit" if name == "yearend_2025" else BASE / "models/maintenance" / group
    original = read_json(parent / "receipt.json")
    columns_a20 = original["arms"]["full"]["columns"]
    assert spec["full"] == columns_a20 and original["identity"]["asof"] == asof
    columns_a26 = [*columns_a20, *ADDED_COLUMNS]
    added_meta_sha = sha(OUT / "added_features.json")

    if note.is_file():
        saved = read_json(note)
        assert saved["parent_receipt"] == sha(parent / "receipt.json")
        assert saved["added_features"] == added_meta_sha
        for rel, digest in saved["files"].items():
            check_pin(root / rel, digest)
        print(f"{name} 已通过 SHA-256 校验，跳过", flush=True)
        return saved

    start = time.perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    folder = root / "full"
    folder.mkdir(exist_ok=True)
    frames, pins = load_group_tables(name, group, columns_a20, store, asof)
    save(root / "matrix_inputs.json", pins)

    tag = {
        "version": "A2.6",
        "group": name,
        "clock": "maintenance",
        "asof": asof,
        "matrix_inputs": sha(root / "matrix_inputs.json"),
        "freeze": sha(OUT / "freeze.json"),
        "added_features": added_meta_sha,
        "added_columns": list(ADDED_COLUMNS),
        "recipe": spec["recipe"],
    }
    trained = []
    print(f"{name} 三段矩阵已拼接（{len(columns_a26)} 列），开始 3 种子 GPU 拟合", flush=True)
    for seed in SEEDS:
        fitted = native.fit_seed(folder, seed, columns_a26, spec["recipe"], frames, machine)
        before = read_json(parent / "full" / f"seed{seed}.json")["input"]
        after = read_json(folder / f"seed{seed}.json")["input"]
        mutable = {"columns", "train_matrix_sha256", "validation_matrix_sha256"}
        assert {k: v for k, v in before.items() if k not in mutable} == {
            k: v for k, v in after.items() if k not in mutable
        }
        assert after["columns"] == columns_a26
        trained.append(fitted)

    calibrated = native.order_by_calibration(
        native.EnsembleModel(trained), frames["calibration"], columns_a26, folder
    )
    meta = read_json(parent / "full/registry/v1_metadata.json")
    params = _clean_train_params(meta, trained)
    gain_share = compute_gain_share(trained, columns_a26)
    native.register_research_model(
        folder, calibrated, columns_a26, pins["fit"], {**meta, "train_params": params}, tag
    )

    cal = frames["calibration"]
    pred = native.seed_scores(calibrated, cal[columns_a26])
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
        "asof": asof,
        "parent_receipt": sha(parent / "receipt.json"),
        "added_features": added_meta_sha,
        "best_iterations_by_seed": params["best_iterations_by_seed"],
        "gain_share": gain_share,
        "arms": {"full": desc},
        "fit_count": 3,
        "hardware": machine,
        "files": files,
        "seconds": time.perf_counter() - start,
    }
    save(note, receipt)
    tot = gain_share["mean_share"]["added_6_total_share"] * 100
    print(
        f"{name} 完成，用时 {receipt['seconds']:.1f}s，新增 6 列平均 Gain 占比 {tot:.2f}%",
        flush=True,
    )
    return receipt


def run() -> None:
    """串行训练 16 组 A2.6 模型并汇总 feature_gain_share.csv。"""
    logger.remove()
    freeze()
    inv = read_json(BASE / "input_inventory.json")
    plan = read_json(YEAR / "fit/plan.json")
    store = AddedFeatureStore()
    gain_rows = []
    with native.training_slot():
        machine = native.hardware_identity()
        for group, spec in inv["groups"].items():
            rec = group_fit(group, group, spec, spec["asof"], machine, store)
            gain_rows.append(
                {"group": group, "asof": spec["asof"], **rec["gain_share"]["mean_share"]}
            )
            gc.collect()
        tail_spec = inv["groups"]["tail"]
        assert plan["columns"] == tail_spec["full"]
        assert plan["recipe"] == tail_spec["recipe"]
        assert plan["asof"] == "20251231"
        rec_yr = group_fit("yearend_2025", "tail", tail_spec, plan["asof"], machine, store)
        gain_rows.append(
            {"group": "yearend_2025", "asof": plan["asof"], **rec_yr["gain_share"]["mean_share"]}
        )
        gc.collect()

    gain_df = pd.DataFrame(gain_rows)
    gain_csv = OUT / "feature_gain_share.csv"
    gain_df.to_csv(gain_csv, index=False, encoding="utf-8-sig")
    groups = [*inv["groups"], "yearend_2025"]
    save(
        OUT / "training.json",
        {
            "group_receipts": {g: sha(OUT / "models" / g / "receipt.json") for g in groups},
            "feature_gain_share_sha256": sha(gain_csv),
            "fits": 3 * len(groups),
        },
    )
    print(f"全部 {len(groups)} 组（{3 * len(groups)} 次）GPU 拟合完成", flush=True)


if __name__ == "__main__":
    run()
