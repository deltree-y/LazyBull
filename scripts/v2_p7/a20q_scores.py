"""A2.0-Q（E2）前半季封存评分复用验签、16 个后半季新模型逐日评分与 31 段日榜汇总。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a20q_common import (
    BASE,
    OUT,
    ROOT,
    YEAR,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save_json,
    sha,
)
from scripts.v2_p7.a20q_matrices import score_frame_path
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


def _score_batch(
    sig: MLSignal, samples: dict[str, pd.DataFrame], excluded: dict
) -> list[pd.DataFrame]:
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


def _assert_same_universe(original: pd.DataFrame, ranked: pd.DataFrame) -> None:
    assert len(original) == len(ranked)
    orig_keys = original[native.KEYS].sort_values(native.KEYS, kind="mergesort").reset_index(
        drop=True
    )
    new_keys = ranked[native.KEYS].sort_values(native.KEYS, kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(orig_keys, new_keys, check_exact=True)


def _reuse_segment(seg: dict) -> str:
    """复用并验签 A2.0 或 yearend_2025 已封存评分的日期子集。"""
    seg_name = seg["segment"]
    dest = OUT / "scores" / seg_name
    record = dest / "receipt.json"
    src_dir = ROOT / seg["source_score_dir"]
    old_pin = read_json(src_dir / "receipt.json")
    orig_file = src_dir / "full.parquet"
    claimed = old_pin["files"]["full.parquet"]
    orig_sha = check_pin(orig_file, claimed if isinstance(claimed, str) else claimed["sha256"])

    if record.is_file():
        saved = read_json(record)
        assert saved["source_score_sha256"] == orig_sha and saved["dates"] == seg["dates"]
        check_pin(dest / "full.parquet", saved["files"]["full.parquet"])
        return sha(record)

    days = seg["dates"]
    day_set = set(days)
    full_df = pd.read_parquet(orig_file)
    sub = full_df.loc[full_df["trade_date"].isin(day_set)].reset_index(drop=True)

    # 对 seam_tail_q1 额外核验 yearend_2025 与 tail 在 tail[:40] 上逐值一致
    if seg_name == "seam_tail_q1":
        tail_dir = BASE / "scores/maintenance/rolling/tail"
        tail_df = pd.read_parquet(tail_dir / "full.parquet")
        overlap_days = set(tail_df["trade_date"].unique()) & day_set
        a = sub.loc[sub["trade_date"].isin(overlap_days)].reset_index(drop=True)
        b = tail_df.loc[tail_df["trade_date"].isin(overlap_days)].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)

    absent = {d: v for d, v in old_pin["unscorable_days"]["full"].items() if d in day_set}
    assert sub["trade_date"].drop_duplicates().tolist() == [d for d in days if d not in absent]
    dest.mkdir(parents=True, exist_ok=True)
    out_pq = dest / "full.parquet"
    parquet_atomic(sub, out_pq)
    save_json(
        record,
        {
            "segment": seg_name,
            "source": seg["source"],
            "clock": "maintenance",
            "group": seg["model_group"],
            "asof": seg["asof"],
            "dates": days,
            "models_sha256": old_pin["models_sha256"],
            "source_score_sha256": orig_sha,
            "source_receipt_sha256": sha(src_dir / "receipt.json"),
            "day_sources": {
                d: {
                    "qualification": old_pin["day_sources"][d]["qualification"],
                    "eligible_rows": old_pin["day_sources"][d]["eligible_rows"],
                }
                for d in days
            },
            "rows": len(sub),
            "unscorable_days": {"full": absent},
            "files": {"full.parquet": sha(out_pq)},
        },
    )
    print(f"复用段 {seg_name} ({seg['model_group']}) 完成，{len(days)} 日 / {len(sub)} 行", flush=True)
    return sha(record)


def _score_new_segment(seg: dict, inputs: dict) -> str:
    """对后半季段运行新增季度模型推理，并断言合格股票池与原 A2.0 100% 一致。"""
    seg_name = seg["segment"]
    mid_name = seg["model_group"]
    dest = OUT / "scores" / seg_name
    record = dest / "receipt.json"
    src_dir = ROOT / seg["source_score_dir"]
    old_pin = read_json(src_dir / "receipt.json")
    orig_file = src_dir / "full.parquet"
    orig_sha = check_pin(orig_file, old_pin["files"]["full.parquet"])
    model_dir = OUT / "models" / mid_name
    model_sha = sha(model_dir / "receipt.json")

    if record.is_file():
        saved = read_json(record)
        assert saved["models_sha256"] == model_sha and saved["source_score_sha256"] == orig_sha
        check_pin(dest / "full.parquet", saved["files"]["full.parquet"])
        return sha(record)

    days = seg["dates"]
    day_set = set(days)
    original_sub = pd.read_parquet(orig_file)
    original_sub = original_sub.loc[original_sub["trade_date"].isin(day_set)].reset_index(drop=True)
    old_absent = {d: v for d, v in old_pin["unscorable_days"]["full"].items() if d in day_set}

    sig = load_signal(model_dir)
    pieces = []
    absent = {}
    for i in range(0, len(days), 12):
        frames = {}
        for day in days[i:i + 12]:
            p = score_frame_path(day)
            check_pin(p, inputs[day])
            frames[day] = pd.read_parquet(p)
        pieces.extend(_score_batch(sig, frames, absent))

    board = (
        pd.concat(pieces, ignore_index=True)
        if pieces
        else pd.DataFrame(columns=native.SCORE_COLUMNS)
    )
    assert absent == old_absent
    assert not board.duplicated(native.KEYS).any()
    assert np.isfinite(board["score"]).all()
    assert board["trade_date"].drop_duplicates().tolist() == [d for d in days if d not in absent]
    _assert_same_universe(original_sub, board)

    dest.mkdir(parents=True, exist_ok=True)
    out_pq = dest / "full.parquet"
    parquet_atomic(board, out_pq)
    save_json(
        record,
        {
            "segment": seg_name,
            "source": seg["source"],
            "clock": "maintenance",
            "group": mid_name,
            "asof": seg["asof"],
            "dates": days,
            "models_sha256": model_sha,
            "source_score_sha256": orig_sha,
            "source_receipt_sha256": sha(src_dir / "receipt.json"),
            "day_sources": {
                d: {
                    "qualification": old_pin["day_sources"][d]["qualification"],
                    "eligible_rows": old_pin["day_sources"][d]["eligible_rows"],
                    "input_sha256": inputs[d],
                }
                for d in days
            },
            "rows": len(board),
            "unscorable_days": {"full": absent},
            "files": {"full.parquet": sha(out_pq)},
        },
    )
    print(f"新评段 {seg_name} ({mid_name}) 完成，{len(days)} 日 / {len(board)} 行", flush=True)
    return sha(record)


def run() -> None:
    """执行全部 31 段评分（15 段复用验签 + 16 段新模型推理）并落盘 scores.json。"""
    freeze()
    logger.remove()
    schedule = read_json(OUT / "quarterly_schedule.json")
    inputs = read_json(OUT / "score_inputs.json")["dates"]
    receipts = {}
    for seg in schedule["segments"]:
        if seg["source"] == "new_quarterly":
            receipts[seg["segment"]] = _score_new_segment(seg, inputs)
        else:
            receipts[seg["segment"]] = _reuse_segment(seg)
    save_json(
        OUT / "scores.json",
        {
            "n_segments": len(receipts),
            "yearend_receipt": sha(YEAR / "scores/receipt.json"),
            "segments": receipts,
        },
    )
    print(f"全部 {len(receipts)} 段日榜完成并落盘 scores.json", flush=True)


if __name__ == "__main__":
    run()
