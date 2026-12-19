"""A2.6 全窗口逐日评分（先复现 A2.0 原榜，再拼接 6 列由 A2.6 三种子计算排名）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a26_common import (
    ADDED_COLUMNS,
    OUT,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a26_features import AddedFeatureStore
from scripts.v2_p7.a26_matrices import routes, score_frame_path, source_model
from scripts.v2_p7.a_v2_baseline_scores import model_signal
from scripts.v2_p7.a_v2_joint_fit import seed_scores
from scripts.v2_p7.a_v2_step0_r3_inputs import parquet_atomic
from src.lazybull.v2.core.signal.ml_signal import MLSignal

enter_methods()
import score_models as native  # noqa: E402


def load_signal(directory: Path) -> MLSignal:
    """加载签名模型并验证特征列与文件摘要。"""
    desc = read_json(directory / "receipt.json")["arms"]["full"]
    path = directory / "full" / desc["file"]
    check_pin(path, desc["sha256"])
    sig = model_signal(path.parent, desc["version"])
    assert list(sig.feature_columns) == desc["columns"]
    for estimator in sig.model.models:
        estimator.set_params(n_jobs=2)
    return sig


def score_batch(
    sig: MLSignal, samples: dict[str, pd.DataFrame], excluded: dict
) -> list[pd.DataFrame]:
    """批量构造模型输入并计算 3 种子集成排名。"""
    matrices, keys = [], []
    for day, frame in samples.items():
        if frame.empty:
            excluded[day] = {"reason": "no_eligible_stocks", "qualified": 0}
            continue
        prepared = sig._build_model_input(pd.Timestamp(day), frame.copy())
        if prepared is None:
            excluded[day] = {
                "reason": "model_input_quality",
                "qualified": len(frame),
                "all_missing_fields": [c for c in sig.feature_columns if frame[c].isna().all()],
            }
            continue
        given, x = prepared
        pd.testing.assert_frame_equal(given[native.KEYS], frame[native.KEYS], check_exact=True)
        assert list(x) == sig.feature_columns
        keys.append(frame[native.KEYS])
        matrices.append(x)
    out = []
    if matrices:
        results = seed_scores(sig.model, pd.concat(matrices, ignore_index=True))
        assert not results["fallback"].any()
        offset = 0
        for label in keys:
            end = offset + len(label)
            out.append(native.rank_result(label, results.iloc[offset:end]))
            offset = end
        assert offset == len(results)
    return out


def _append_day_added(frame: pd.DataFrame, day: str, store: AddedFeatureStore) -> pd.DataFrame:
    """在单日横截面上按 ts_code 左连接新增 6 列，确保无 inf 且行键不变。"""
    if frame.empty:
        out = frame.copy()
        for col in ADDED_COLUMNS:
            out[col] = np.nan
        return out
    added_day = store.for_day(day)
    aligned = added_day.reindex(frame["ts_code"].astype(str).to_numpy())
    out = frame.copy()
    for col in ADDED_COLUMNS:
        vals = aligned[col].to_numpy(dtype="float64")
        if np.isinf(vals).any():
            raise ValueError(f"{day} 评分拼接后 {col} 出现无穷值")
        out[col] = vals
    return out


def _assert_same_universe(original: pd.DataFrame, ranked: pd.DataFrame) -> None:
    """断言 A2.6 与 A2.0 逐日逐股合格股票集合 100% 相同。"""
    assert len(original) == len(ranked)
    orig_keys = original[native.KEYS].sort_values(native.KEYS, kind="mergesort").reset_index(
        drop=True
    )
    new_keys = ranked[native.KEYS].sort_values(native.KEYS, kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(orig_keys, new_keys, check_exact=True)


def score_route(
    route: str, group: str, where: Path, store: AddedFeatureStore, inputs: dict
) -> None:
    """对单条路由执行 A2.0 A/A 核对 + A2.6 评分（支持断点续传）。"""
    dest = OUT / "scores" / route
    record = dest / "receipt.json"
    old = read_json(where / "receipt.json")
    days = old["dates"]
    candidate = OUT / "models" / group
    control = source_model(group)
    check_pin(control / "receipt.json", old["models_sha256"])
    model_pin = sha(candidate / "receipt.json")
    original_pin = check_pin(where / "full.parquet", old["files"]["full.parquet"])

    if record.is_file():
        prior = read_json(record)
        assert (
            prior["models_sha256"] == model_pin and prior["original_score_sha256"] == original_pin
        )
        check_pin(dest / "full.parquet", prior["files"]["full.parquet"])
        return

    original = pd.read_parquet(where / "full.parquet")
    sig_ctrl = load_signal(control)
    sig_cand = load_signal(candidate)
    assert sig_cand.feature_columns == [*sig_ctrl.feature_columns, *ADDED_COLUMNS]

    pieces_ctrl, pieces_cand = [], []
    absent_ctrl, absent_cand = {}, {}
    for i in range(0, len(days), 12):
        frames = {}
        for day in days[i:i + 12]:
            p = score_frame_path(day)
            check_pin(p, inputs[day])
            frames[day] = pd.read_parquet(p)
        pieces_ctrl.extend(score_batch(sig_ctrl, frames, absent_ctrl))
        frames_a26 = {d: _append_day_added(f, d, store) for d, f in frames.items()}
        pieces_cand.extend(score_batch(sig_cand, frames_a26, absent_cand))

    board_ctrl = (
        pd.concat(pieces_ctrl, ignore_index=True)
        if pieces_ctrl
        else pd.DataFrame(columns=native.SCORE_COLUMNS)
    )
    board_cand = (
        pd.concat(pieces_cand, ignore_index=True)
        if pieces_cand
        else pd.DataFrame(columns=native.SCORE_COLUMNS)
    )
    pd.testing.assert_frame_equal(board_ctrl, original, check_exact=True)
    assert absent_ctrl == old["unscorable_days"]["full"]
    assert absent_cand == absent_ctrl
    assert not board_cand.duplicated(native.KEYS).any()
    assert np.isfinite(board_cand["score"]).all()
    assert board_cand["trade_date"].drop_duplicates().tolist() == [
        d for d in days if d not in absent_cand
    ]
    _assert_same_universe(original, board_cand)

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "full.parquet"
    parquet_atomic(board_cand, path)
    save(
        record,
        {
            "clock": "maintenance",
            "group": group,
            "asof": old["asof"],
            "dates": days,
            "models_sha256": model_pin,
            "day_sources": {
                d: {
                    "qualification": old["day_sources"][d]["qualification"],
                    "eligible_rows": old["day_sources"][d]["eligible_rows"],
                    "input_sha256": inputs[d],
                }
                for d in days
            },
            "original_score_sha256": original_pin,
            "original_receipt": sha(where / "receipt.json"),
            "aa_rows": len(original),
            "new_rows": len(board_cand),
            "original_no_score": absent_ctrl,
            "unscorable_days": {"full": absent_cand},
            "files": {"full.parquet": sha(path)},
        },
    )
    print(f"{route} A2.0 精确一致({len(original)}行)，A2.6 完成({len(board_cand)}行)", flush=True)


def run() -> None:
    """执行全部 24 条路由的逐日评分并落盘 scores.json。"""
    freeze()
    logger.remove()
    store = AddedFeatureStore()
    inputs = read_json(OUT / "score_inputs.json")["dates"]
    plan = routes()
    groups = list(dict.fromkeys(g for _, g, _ in plan))
    for route, group, where in sorted(plan, key=lambda item: groups.index(item[1])):
        score_route(route, group, where, store, inputs)
    save(
        OUT / "scores.json",
        {route: sha(OUT / "scores" / route / "receipt.json") for route, _, _ in plan},
    )
    print(f"全部 {len(plan)} 条评分路由完成", flush=True)


if __name__ == "__main__":
    run()
