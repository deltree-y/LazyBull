"""用同一批当日输入复现 A2.0 原榜，再由 A2.4 三种子计算可交易排名。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a24_inputs import (
    OUT,
    Values,
    check_pin,
    freeze,
    read_json,
    replace_inputs,
    save,
    sha,
)
from scripts.v2_p7.a24_score_inputs import frame_path, native, routes, source_model
from scripts.v2_p7.a_v2_baseline_scores import model_signal
from scripts.v2_p7.a_v2_joint_fit import seed_scores
from scripts.v2_p7.a_v2_step0_r3_inputs import parquet_atomic
from src.lazybull.v2.core.signal.ml_signal import MLSignal


def signal(directory: Path) -> MLSignal:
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
    matrices, keys = [], []
    for d, frame in samples.items():
        if frame.empty:
            excluded[d] = {"reason": "no_eligible_stocks", "qualified": 0}
            continue
        prepared = sig._build_model_input(pd.Timestamp(d), frame.copy())
        if prepared is None:
            excluded[d] = {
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
        assert not results.fallback.any()
        offset = 0
        for label in keys:
            end = offset + len(label)
            out.append(native.rank_result(label, results.iloc[offset:end]))
            offset = end
        assert offset == len(results)
    return out


def one(route: str, group: str, where: Path, values: Values, inputs: dict) -> None:
    dest = OUT / "scores" / route
    record = dest / "receipt.json"
    old = read_json(where / "receipt.json")
    days = old["dates"]
    candidate = OUT / "models" / group
    control = source_model(group)
    assert check_pin(control / "receipt.json", old["models_sha256"])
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
    signals = [signal(control), signal(candidate)]
    assert signals[0].feature_columns == signals[1].feature_columns
    pieces = [[], []]
    absent = [{}, {}]
    for i in range(0, len(days), 12):
        frames = {}
        for day in days[i : i + 12]:
            p = frame_path(day)
            check_pin(p, inputs[day])
            frames[day] = pd.read_parquet(p)
        pieces[0].extend(score_batch(signals[0], frames, absent[0]))
        for frame in frames.values():
            replace_inputs(frame, signals[1].feature_columns, values, decayed=False)
        pieces[1].extend(score_batch(signals[1], frames, absent[1]))
    boards = [
        pd.concat(p, ignore_index=True) if p else pd.DataFrame(columns=native.SCORE_COLUMNS)
        for p in pieces
    ]
    pd.testing.assert_frame_equal(boards[0], original, check_exact=True)
    assert absent[0] == old["unscorable_days"]["full"]
    ranked = boards[1]
    assert not ranked.duplicated(native.KEYS).any()
    assert np.isfinite(ranked.score).all()
    assert ranked.trade_date.drop_duplicates().tolist() == [d for d in days if d not in absent[1]]
    assert len(ranked) == sum(
        old["day_sources"][d]["eligible_rows"] for d in days if d not in absent[1]
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "full.parquet"
    parquet_atomic(ranked, path)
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
            "aa_seeds": 3 * len(original),
            "new_rows": len(ranked),
            "original_no_score": absent[0],
            "unscorable_days": {"full": absent[1]},
            "files": {"full.parquet": sha(path)},
        },
    )
    print(f"{route} A2.0 原榜 {len(original)} 行三种子精确一致，A2.4 {len(ranked)} 行", flush=True)


def ready(path: Path, follow: bool) -> None:
    while not path.is_file():
        if not follow:
            raise FileNotFoundError(f"等待前一阶段签发 {path}")
        time.sleep(12)


def run(follow: bool = False) -> None:
    freeze()
    logger.remove()
    values = Values()
    ready(OUT / "score_inputs.json", follow)
    inputs = read_json(OUT / "score_inputs.json")["dates"]
    plan = routes()
    groups = list(dict.fromkeys(g for _, g, _ in plan))
    for route, g, where in sorted(plan, key=lambda task: groups.index(task[1])):
        ready(OUT / "models" / g / "receipt.json", follow)
        one(route, g, where, values, inputs)
    save(
        OUT / "scores.json",
        {route: sha(OUT / "scores" / route / "receipt.json") for route, _, _ in plan},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="随训练收据就绪依次计算各组")
    run(parser.parse_args().follow)
