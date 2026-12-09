"""冻结模型的第 0 步配对评分与逐日证据。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p3.t05b_fingerprint import resolve_sub_model_seed
from scripts.v2_p7.a_v2_baseline_fit import DATA, ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import (
    INDUSTRY,
    apply_selection,
    day_frame,
    historical_industry,
)
from scripts.v2_p7.a_v2_baseline_repair_age import (
    AnnouncementSources,
    daily_sources,
    dependencies,
    matched_ages,
    repair_family,
)
from scripts.v2_p7.a_v2_baseline_scores import model_signal, predict, score_days_for_fold
from src.lazybull.v2.common.freshness import (
    FRESHNESS_STRATEGY_STATE_KEEP_EVENT_DECAY,
    apply_event_freshness_decay,
)
from src.lazybull.v2.train.walk_forward.split_training import _apply_eval_freshness

ARMS = ("original", "finance", "finance_age")
MODELS = Path("root/models/stock_selection")
PILOT_DAYS = ("20190517", "20261029")


def verify_files(folder: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        if file_sha(folder / name) != expected:
            raise ValueError(f"输入或已完成分片散列不符：{folder / name}")


def bind_model(parent: Path, name: str) -> tuple[dict[str, Any], Any]:
    folder = parent / "folds" / name
    r1 = read_json(folder / "scores.json")
    verify_files(folder, r1["files"])
    expected_days = score_days_for_fold(name)
    version = 14 if name == "seam" else 15 if name == "tail" else int(name[5:]) + 1
    recorded = r1["identity"]
    if (recorded["days"], recorded["model_version"]) != (expected_days, version):
        raise ValueError(f"{name} 父评分日历或模型版本错配")
    proofs = parent / "folds" / ("split13" if name == "seam" else name)
    fit = read_json(proofs / "fit_replay.json")
    actual = file_sha(parent / MODELS / f"v{version}_model.joblib")
    if recorded["model_sha256"] != actual or fit["model_sha256"] != actual:
        raise ValueError(f"{name} 模型权重散列错配")
    signal = model_signal(parent / MODELS, version)
    model_fields = read_json(parent / MODELS / f"v{version}_features.json")
    params = signal.metadata["train_params"]
    if (
        signal.feature_columns != model_fields
        or float(params["event_freshness_half_life_days"]) != 120.0
        or params["freshness_strategy"] != FRESHNESS_STRATEGY_STATE_KEEP_EVENT_DECAY
    ):
        raise ValueError(f"{name} 冻结模型列序或衰减参数不符")
    seeds = []
    for model in signal.model.models:
        seed = resolve_sub_model_seed(model)
        receipt = read_json(proofs / f"seed{seed}.json")
        weight = proofs / f"seed{seed}.joblib"
        trees = model.best_iteration + 1
        if file_sha(weight) != receipt["file_sha256"] or trees != receipt["best_iteration"] + 1:
            raise ValueError(f"{name} 种子 {seed} 的原件或早停树数不符")
        seeds.append(
            {
                "seed": seed,
                "effective_trees": trees,
                "seed_file_sha256": receipt["file_sha256"],
                "seed_receipt_sha256": file_sha(proofs / f"seed{seed}.json"),
            }
        )
    return {
        "days": expected_days,
        "model_version": version,
        "model_sha256": actual,
        "metadata_sha256": file_sha(parent / MODELS / f"v{version}_metadata.json"),
        "features_sha256": file_sha(parent / MODELS / f"v{version}_features.json"),
        "parent_scores_sha256": file_sha(folder / "scores.json"),
        "fit_receipt_sha256": file_sha(proofs / "fit_replay.json"),
        "seeds": seeds,
        "freshness": dependencies(model_fields),
        "half_life": 120.0,
    }, signal


def correct_qualification(
    day: str, frame: pd.DataFrame, industry: pd.DataFrame, proof: dict[str, Any]
) -> pd.DataFrame:
    code, state, version = historical_industry(day, industry)
    result = frame.assign(
        sw_l1_code=code.reindex(frame.index),
        finance_state=state.reindex(frame.index).fillna("unresolved"),
        industry_version=version.reindex(frame.index),
    )
    result = apply_selection(result, proof)
    if result.loc[result["eligible"], "finance_state"].ne("non_financial").any():
        raise ValueError(f"{day} 有金融股或未证行业流入合格截面")
    return result


def rank(day: str, signal: Any, frame: pd.DataFrame) -> pd.DataFrame:
    predictions = predict(day, signal, frame.reset_index()).sort_values("score", ascending=False)
    return predictions.assign(rank=np.arange(1, len(predictions) + 1), trade_date=day)


def crosscheck_transform(signal: Any, raw: pd.DataFrame, ages: dict[str, list[str]]) -> dict:
    """在输入副本比较训练、折外和账户入口的逐单元变换。"""
    if not ages:
        raise ValueError("模型不消费任何公告事件")
    fields = [column for age, values in ages.items() for column in (age, *values)]
    sample = raw[fields].copy()
    half_life = float(signal.metadata["train_params"]["event_freshness_half_life_days"])
    params = SimpleNamespace(
        freshness_strategy=FRESHNESS_STRATEGY_STATE_KEEP_EVENT_DECAY,
        event_freshness_half_life_days=half_life,
    )
    trained, _ = apply_event_freshness_decay(sample.copy(), list(ages), half_life)
    evaluated = _apply_eval_freshness(sample.copy(), params)
    served = signal._apply_serving_event_decay(sample.copy())
    pd.testing.assert_frame_equal(trained, evaluated, check_exact=True)
    pd.testing.assert_frame_equal(trained, served, check_exact=True)
    age = next(iter(ages))
    value = ages[age][0]
    probe = pd.DataFrame({age: [0.0, 120.0, 240.0, np.nan], value: [1.0] * 4})
    weights = signal._apply_serving_event_decay(probe.copy())[value].to_list()
    if weights != [1.0, 0.5, 0.25, 1.0]:
        raise ValueError(f"衰减半衰期核验失败：{weights}")
    return {"rows": len(sample), "columns": fields, "weights_0_120_240_missing": weights}


def qualification_sidecar(
    day: str, original: pd.DataFrame, revised: pd.DataFrame, rankings: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    fields = [
        "industry_version",
        "sw_l1_code",
        "finance_state",
        "basic_eligible",
        "pass_amount",
        "pass_value",
        "pass_industry",
        "eligible",
        "in_original",
    ]
    out = revised[fields].copy()
    out["r1_finance_state"] = original["finance_state"]
    out["r1_eligible"] = original["eligible"]
    for arm, scored in rankings.items():
        out[f"{arm}_rank"] = scored.set_index("ts_code")["rank"]
    if (
        out.loc[out["finance_state"].eq("financial"), ["finance_rank", "finance_age_rank"]]
        .notna()
        .any()
        .any()
    ):
        raise ValueError(f"{day} 已知金融股出现在修正后排名")
    return out.reset_index().assign(trade_date=day)


def read_mother(parent: Path, day: str) -> tuple[pd.DataFrame, dict]:
    path = parent / "inference" / f"{day}.parquet"
    proof = read_json(path.with_suffix(".json"))
    if file_sha(path) != proof["sha256"]:
        raise ValueError(f"{day} 父运行候选母表散列漂移")
    frame = pd.read_parquet(path).set_index("ts_code", verify_integrity=True)
    if not frame["trade_date"].eq(day).all():
        raise ValueError(f"{day} 母表日期错配")
    return frame, proof


def old_age_probe(
    day: str, original: pd.DataFrame, signal: Any, needed: dict, baseline: pd.DataFrame, proof: dict
) -> dict[str, Any]:
    """原资格下复核旧问题，只接回主同日源提供的年龄。"""
    probe = original.loc[original["eligible"]].copy()
    source = day_frame(DATA / proof["original_source"], day, list(needed))
    for age in needed:
        probe[age] = source[age] if age in source else np.nan
    scored = rank(day, signal, probe)
    before = baseline.head(20)["ts_code"].tolist()
    after = scored.head(20)["ts_code"].tolist()
    return {
        "before": before,
        "after": after,
        "replacements": len(set(after) - set(before)),
        "same_input_transform": crosscheck_transform(signal, probe, needed),
    }


def score_day(
    parent: Path, day: str, context: SimpleNamespace, baseline: pd.DataFrame
) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    original, proof = read_mother(parent, day)
    needed = context.binding["freshness"]
    if set(needed).intersection(original.columns):
        raise ValueError(f"{day} R1 评分输入已存在事件辅助列，原假设不成立")
    corrected = correct_qualification(day, original, context.industry, proof)
    eligible = corrected.loc[corrected["eligible"]].copy()
    financial = rank(day, context.signal, eligible)
    sources = daily_sources(day, proof, list(needed) + sum(list(needed.values()), []))
    ages = []
    for age, values in needed.items():
        matched = matched_ages(eligible, sources, age, values)
        ages.append(repair_family(day, eligible, age, values, matched, context.announcements))
    ranked = {
        "original": baseline,
        "finance": financial,
        "finance_age": rank(day, context.signal, eligible),
    }
    qualification = qualification_sidecar(day, original, corrected, ranked)
    notes = {
        "day": day,
        "r1_mother_sha256": proof["sha256"],
        "r1_receipt_sha256": file_sha(parent / "inference" / f"{day}.json"),
        "announcement_sources": {source: sha for source, _, sha in sources},
        "eligible": len(eligible),
        "r1_eligible": int(original["eligible"].sum()),
        "ranked": {arm: len(result) for arm, result in ranked.items()},
        "r1_known_finance_qualified": int(
            (qualification["finance_state"].eq("financial") & qualification["r1_eligible"]).sum()
        ),
        "unknown_passing_other_rules": int(
            (
                qualification["finance_state"].eq("unresolved")
                & qualification["basic_eligible"]
                & qualification["pass_amount"]
                & qualification["pass_value"]
            ).sum()
        ),
    }
    if day in PILOT_DAYS:
        notes["r1_age_only_probe"] = old_age_probe(
            day, original, context.signal, needed, baseline, proof
        )
        notes["repaired_transform"] = crosscheck_transform(context.signal, eligible, needed)
    return ranked, qualification, pd.concat(ages, ignore_index=True), notes


def score_segment(
    run: Path, parent: Path, name: str, *, selected_days: list[str] | None = None
) -> None:
    folder = run / "folds" / name if selected_days is None else run / "pilot_scores" / name
    folder.mkdir(parents=True, exist_ok=True)
    binding, signal = bind_model(parent, name)
    days = binding["days"] if selected_days is None else selected_days
    if not set(days).issubset(binding["days"]):
        raise ValueError(f"{name} 试跑日超出段边界")
    pin = folder / "scores.json"
    if pin.exists():
        old = read_json(pin)
        if old["model"] != binding or old["days"] != days:
            raise ValueError(f"{name} 已有评分分片身份冲突")
        verify_files(folder, old["files"])
        return
    mark = perf_counter()
    parent_input = read_json(parent / "inference/identity.json")
    if file_sha(INDUSTRY) != parent_input["industry_sha256"]:
        raise ValueError("历史行业原表与 R1 已验证版本不符")
    announcements = AnnouncementSources(binding["freshness"], min(days), max(days))
    announcements.index_release_days()
    context = SimpleNamespace(
        binding=binding,
        signal=signal,
        industry=pd.read_parquet(INDUSTRY),
        announcements=announcements,
    )
    r1 = pd.read_parquet(parent / "folds" / name / "ranked.parquet")
    baseline = dict(tuple(r1.groupby("trade_date", sort=False)))
    shards: dict[str, list[pd.DataFrame]] = {arm: [] for arm in ARMS[1:]}
    qualification, ages, notes = [], [], []
    for count, day in enumerate(days, start=1):
        ranked, facts, events, detail = score_day(
            parent, day, context, baseline.get(day, r1.iloc[:0])
        )
        for arm in shards:
            shards[arm].append(ranked[arm])
        qualification.append(facts)
        ages.append(events)
        notes.append(detail)
        if count % 25 == 0 or count == len(days):
            logger.info("{} 冻结权重评分 {}/{} 日", name, count, len(days))
    outputs = {f"{arm}_ranked.parquet": tables for arm, tables in shards.items()}
    outputs.update({"qualification.parquet": qualification, "event_age.parquet": ages})
    for filename, tables in outputs.items():
        joined = pd.concat(tables, ignore_index=True)
        if filename.endswith("_ranked.parquet"):
            joined["model_version"] = binding["model_version"]
        joined.to_parquet(folder / filename, index=False, compression="zstd")
    write_json(folder / "daily_sources.json", notes)
    write_json(
        pin,
        {
            "model": binding,
            "days": days,
            "industry_sha256": parent_input["industry_sha256"],
            "calendar_sha256": file_sha(ROOT / "data/clean/trade_cal.parquet"),
            "raw_announcements": announcements.hashes,
            "files": {name: file_sha(folder / name) for name in [*outputs, "daily_sources.json"]},
            "seconds": perf_counter() - mark,
            "new_fits": 0,
        },
    )
