"""用登记的 A2.0 模型核对原榜，给扩大的 A2.5 股票池评分。"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from scripts.v2_p7.a24_score_inputs import native, routes, source_model
from scripts.v2_p7.a24_scores import score_batch, signal
from scripts.v2_p7.a25_financial_universe import (
    OUT,
    check_pin,
    frame_path,
    freeze,
    preserve_ties,
    qualified_path,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a_v2_step0_r3_inputs import parquet_atomic


def one(route: str, group: str, original: Path, inputs: dict) -> None:
    destination = OUT / "scores" / route
    receipt = read_json(original / "receipt.json")
    days = receipt["dates"]
    model = source_model(group)
    model_hash = check_pin(model / "receipt.json", receipt["models_sha256"])
    parent_hash = check_pin(original / "full.parquet", receipt["files"]["full.parquet"])
    if (destination / "receipt.json").is_file():
        rec = read_json(destination / "receipt.json")
        assert rec["original_score_sha256"] == parent_hash and rec["models_sha256"] == model_hash
        assert rec["freeze"] == sha(OUT / "freeze.json")
        check_pin(destination / "full.parquet", rec["files"]["full.parquet"])
        return
    sig = signal(model)
    archived = pd.read_parquet(original / "full.parquet")
    old_days = dict(tuple(archived.groupby("trade_date", sort=False)))
    old_absent, new_absent, parts = {}, {}, []
    for i in range(0, len(days), 10):
        base, new = {}, {}
        for day in days[i : i + 10]:
            src = inputs[day]
            p = frame_path(day)
            check_pin(p, src["input_sha256"])
            frame = pd.read_parquet(p)
            path = qualified_path(day)
            check_pin(path, src["sha256"])
            flags = pd.read_parquet(path, columns=["ts_code", "eligible", "finance_state"])
            codes = flags.loc[flags.eligible & flags.finance_state.eq("non_financial"), "ts_code"]
            assert len(frame) == src["eligible_rows"] and len(codes) == src["original_rows"]
            base[day] = frame.loc[frame.ts_code.isin(codes)].reset_index(drop=True)
            new[day] = frame
        for reproduced in score_batch(sig, base, old_absent):
            day = reproduced.trade_date.iat[0]
            pd.testing.assert_frame_equal(
                reproduced, old_days[day].reset_index(drop=True), check_exact=True
            )
        for expanded in score_batch(sig, new, new_absent):
            day = expanded.trade_date.iat[0]
            parts.append(preserve_ties(expanded, old_days.get(day, archived.iloc[:0])))
    assert old_absent == receipt["unscorable_days"]["full"]
    assert set(old_days) | set(old_absent) == set(days)
    ranked = pd.concat(parts, ignore_index=True) if parts else archived.iloc[:0].copy()
    assert ranked.trade_date.drop_duplicates().tolist() == [d for d in days if d not in new_absent]
    assert len(ranked) == sum(inputs[d]["eligible_rows"] for d in days if d not in new_absent)
    assert not ranked.duplicated(native.KEYS).any() and np.isfinite(ranked.score).all()
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "full.parquet"
    parquet_atomic(ranked, path)
    rec = {
        "clock": "maintenance",
        "group": group,
        "asof": receipt["asof"],
        "dates": days,
        "freeze": sha(OUT / "freeze.json"),
        "models_sha256": model_hash,
        "original_score_sha256": parent_hash,
        "original_receipt": sha(original / "receipt.json"),
        "aa_rows": len(archived),
        "common_verified": sum(len(old_days[d]) for d in old_days if d not in new_absent),
        "new_rows": len(ranked),
        "original_no_score": old_absent,
        "unscorable_days": {"full": new_absent},
        "day_sources": {
            d: {
                "qualification": inputs[d]["sha256"],
                "original_qualification": inputs[d]["old_qualification"],
                "eligible_rows": inputs[d]["eligible_rows"],
                "input_sha256": inputs[d]["input_sha256"],
            }
            for d in days
        },
        "files": {path.name: sha(path)},
    }
    save(destination / "receipt.json", rec)
    print(f"{route} 完成，原榜 {len(archived)} 行，新榜 {len(ranked)} 行", flush=True)


def run(follow: bool) -> None:
    logger.remove()
    pa.set_cpu_count(2)
    freeze()
    pending = {
        route: (group, folder, read_json(folder / "receipt.json")["dates"])
        for route, group, folder in routes()
    }
    inputs, chunks = {}, set()
    while pending:
        for path in sorted((OUT / "days").glob("*.json")):
            if path not in chunks:
                note = read_json(path)
                assert note["freeze"] == sha(OUT / "freeze.json") and set(inputs).isdisjoint(
                    note["days"]
                )
                inputs.update(note["days"])
                chunks.add(path)
        for route, (group, folder, days) in list(pending.items()):
            if set(days).issubset(inputs):
                one(route, group, folder, inputs)
                del pending[route]
                gc.collect()
        if pending:
            if (
                not follow
                or (OUT / "days.json").is_file()
                and len(inputs) == read_json(OUT / "days.json")["count"]
            ):
                raise ValueError(f"尚缺评分输入 {list(pending)}")
            time.sleep(10)
    save(OUT / "scores.json", {r: sha(OUT / "scores" / r / "receipt.json") for r, _, _ in routes()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    run(parser.parse_args().follow)
