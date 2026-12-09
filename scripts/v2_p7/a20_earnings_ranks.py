"""复现原模型三种子榜单，再仅屏蔽同报告期被后续披露取代的公告输入。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a20_earnings_lookup import EarningsSources, supersession
from scripts.v2_p7.a20_earnings_matrix import compare
from scripts.v2_p7.a20_earnings_panel import clocks
from scripts.v2_p7.a20_earnings_source import (
    BASE,
    FIELDS,
    OUT,
    R3,
    ROOT,
    SAMPLES,
    YEAR,
    check_pin,
    frozen,
    read_json,
    sha,
    write_json,
)
from scripts.v2_p7.a_v2_joint_fit import seed_scores
from scripts.v2_p7.a_v2_step0_r3_inputs import frame_path, input_spec

WORK = ROOT / "temp/a20_earnings_rank_20261208"


def reconstruction_tools() -> ModuleType:
    delivery = read_json(BASE / "delivery.json")
    for name, pin in delivery["methods"].items():
        check_pin(BASE / "methods" / name, pin)
    check_pin(BASE / "sample_check.json", delivery["sample_check_sha256"])
    check_pin(
        YEAR / "scores/year_scores.py", read_json(YEAR / "scores/receipt.json")["source_program"]
    )
    sys.path[:0] = [str(BASE / "methods"), str(YEAR / "scores")]
    import year_scores as methods

    return methods


def rebuild(
    day: str, group: str, original: dict, yearly: bool, methods: ModuleType, disclosure: tuple
) -> tuple[pd.DataFrame, dict]:
    from finance import RAW_FIELDS, REPORT_AGES

    checks = read_json(BASE / "sample_check.json")["checks"]
    ind = checks["industry_and_qualification"]
    check_pin(BASE / ind["file"], ind["sha256"])
    q = BASE / "sample_industry_detail.parquet"
    check_pin(q, read_json(BASE / ind["file"])["products"][q.name])
    accepted = pd.read_parquet(
        q, filters=[("trade_date", "=", day), ("clock", "=", "maintenance")]
    ).set_index("ts_code")
    mark = BASE / f"sample_market_base_{day}.parquet"
    base_pin = checks["market_both_clocks"]["days"][day]["maintenance"]["market_base_sha256"]
    check_pin(mark, base_pin)
    base = pd.read_parquet(mark)
    assert (
        base.index.is_unique and accepted.index.is_unique and set(accepted.index) == set(base.index)
    )
    accepted = accepted.reindex(base.index)
    recent = frame_path(R3, day)
    check_pin(recent, original["announcements"])
    signed = (
        pd.read_parquet(recent, columns=["ts_code", *RAW_FIELDS, *REPORT_AGES])
        .set_index("ts_code")
        .loc[base.index]
    )
    market = methods.market_features(base, accepted)[methods.COLUMNS]
    fin = methods.project_finance(signed, base, base.total_mv, accepted)
    features = pd.concat([market, fin], axis=1)
    directory = WORK / day
    methods.write_repair(directory, "daily", day, features, base_pin)
    qhash = methods.write_repair(
        directory, "qualification", day, accepted[methods.QUAL_FIELDS], base_pin
    )
    specs = read_json(BASE / "models/maintenance" / group / "receipt.json")["arms"]["full"][
        "columns"
    ]
    if yearly:
        specs = list(
            dict.fromkeys(
                [*specs, *read_json(YEAR / "fit/receipt.json")["arms"]["full"]["columns"]]
            )
        )
    families, reports = input_spec()
    announcements = list(dict.fromkeys([*families, *sum(families.values(), []), *reports]))
    with patch.object(
        methods.old, "work_file", lambda area, clock, day: directory / area / f"{day}.parquet"
    ):
        stock, pin = methods.old.prep_source(
            day, "maintenance", [*specs, *families], announcements, disclosure
        )
    for key in ("mother", "announcements", "eligible_rows"):
        assert pin[key] == original[key]
    pool = pd.read_parquet(
        OUT / "panel" / f"{day[:4]}.parquet", columns=["ts_code"], filters=[("date", "=", int(day))]
    )
    assert len(pool) == len(stock) and set(pool.ts_code) == set(stock.ts_code) == set(
        accepted.index[accepted.eligible]
    )
    return stock, {
        "rebuilt_qualification_sha256": qhash,
        "signed_qualification_sha256": original["qualification"],
        "qualification_rows_equal": True,
        "mother_sha256": pin["mother"],
        "raw_sha256": pin["announcements"],
        "market_base_sha256": base_pin,
        "signed_industry_detail": sha(q),
    }


def mask_old(matrix: pd.DataFrame, states: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    changed = matrix.copy()
    masks = {}
    for family, fields in FIELDS.items():
        rows = supersession(states, family)[family + "_successor"].notna()
        used = [n for n in fields if n in matrix]
        masks[family] = {n: int(matrix.loc[rows, n].notna().sum()) for n in used}
        changed.loc[rows, used] = np.nan
    return changed, masks


def paired(
    day: str,
    group: str,
    stock: pd.DataFrame,
    source: EarningsSources,
    directory: Path,
    model_dir: Path,
    methods: ModuleType,
) -> tuple[pd.DataFrame, dict]:
    reference = read_json(directory / "receipt.json")
    expected_model = check_pin(model_dir / "receipt.json", reference["models_sha256"])
    score_pin = check_pin(directory / "full.parquet", reference["files"]["full.parquet"])
    stored = pd.read_parquet(
        directory / "full.parquet", filters=[("trade_date", "=", day)]
    ).reset_index(drop=True)
    product = read_json(model_dir / "receipt.json")["arms"]["full"]
    signal = methods.read_signal(model_dir / "full", product)
    prepared = signal._build_model_input(pd.Timestamp(day), stock.copy())
    if stored.empty:
        gate = reference["unscorable_days"]["full"][day]
        assert (
            prepared is None
            and gate["reason"] == "model_input_quality"
            and gate["qualified"] == len(stock)
        )
        assert gate["all_missing_fields"] == [
            n for n in signal.feature_columns if stock[n].isna().all()
        ]
        return pd.DataFrame(), {
            "date": day,
            "group": group,
            "model_receipt": expected_model,
            "score_file_sha256": score_pin,
            "rows": 0,
            "seeds_exact": 0,
            "quality_gate": gate,
        }
    assert prepared is not None
    given, matrix = prepared
    pd.testing.assert_frame_equal(
        given[methods.old.KEYS], stock[methods.old.KEYS], check_exact=True
    )
    baseline = seed_scores(signal.model, matrix)
    assert not baseline.fallback.any()
    scores = methods.old.rank_result(given, baseline)
    pd.testing.assert_frame_equal(scores, stored, check_exact=True)
    timestamped = stock[["ts_code"]].assign(date=int(day))
    states = pd.concat([timestamped, source.query(timestamped, details=True)], axis=1)
    pd.testing.assert_index_equal(matrix.index, states.index)
    numeric = {
        n: compare(matrix[n], states[n])
        for fields in FIELDS.values()
        for n in fields
        if n in matrix
    }
    assert all(v["outside_tolerance"] == 0 for v in numeric.values())
    changed, masks = mask_old(matrix, states)
    alternative = seed_scores(signal.model, changed)
    assert not alternative.fallback.any()
    second = methods.old.rank_result(given, alternative)
    paired = scores.merge(
        second, on=methods.old.KEYS, suffixes=("_original", "_masked"), validate="one_to_one"
    )
    movement = (paired.rank_masked - paired.rank_original).abs()
    original_top, masked_top = paired.rank_original.le(20), paired.rank_masked.le(20)
    diff = (paired.score_original - paired.score_masked).abs()
    info = {
        "date": day,
        "group": group,
        "model_receipt": expected_model,
        "score_file_sha256": score_pin,
        "rows": len(scores),
        "seeds_exact": 3 * len(scores),
        "masks": masks,
        "actual_model_inputs": numeric,
        "directly_masked_rows": int((matrix.notna() & changed.isna()).any(axis=1).sum()),
        "score_changed": int(diff.gt(0).sum()),
        "max_absolute_score_change": float(diff.max()),
        "rank_changed": int(movement.gt(0).sum()),
        "median_abs_rank_change": float(movement.median()),
        "top20_scores_changed": int((original_top & diff.gt(0)).sum()),
        "top20_ranks_changed": int((original_top & movement.gt(0)).sum()),
        "top20_out": paired.loc[original_top & ~masked_top, "ts_code"].tolist(),
        "top20_in": paired.loc[~original_top & masked_top]
        .sort_values("rank_masked")
        .ts_code.tolist(),
    }
    paired["model_group"] = group
    return paired, info


def run() -> None:
    logger.remove()
    frozen()
    dates, fixed, _ = clocks()
    source, methods = EarningsSources(), reconstruction_tools()
    disclosure = methods.old.disclosure_source()
    reports, frames = [], []
    inventory = read_json(BASE / "input_inventory.json")["segments"]
    for day in SAMPLES:
        group, pin = dates[day]
        segment = next(s["segment"] for s in inventory if day in s["dates"])
        include_fixed = day in fixed["dates"]
        frame, reconstruction = rebuild(day, group, pin, include_fixed, methods, disclosure)
        samples = [
            (
                group,
                BASE / "scores/maintenance/rolling" / segment,
                BASE / "models/maintenance" / group,
            )
        ]
        if include_fixed:
            samples.append(("yearend_2025", YEAR / "scores", YEAR / "fit"))
        for name, scores, model in samples:
            rows, proof = paired(day, name, frame, source, scores, model, methods)
            reports.append({**proof, "reconstruction": reconstruction})
            if not rows.empty:
                frames.append(rows)
    path = OUT / "sample_rank_pairs.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False, compression="zstd")
    write_json(OUT / "sample_ranks.json", {"samples": reports, "paired_sha256": sha(path)})


if __name__ == "__main__":
    run()
