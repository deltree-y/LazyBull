"""R2 候选域上用两套权重评分，完整修正两臂共用同一评分实物。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_repair_scores import bind_model, rank, read_mother, verify_files
from scripts.v2_p7.a_v2_baseline_scores import model_signal, score_days_for_fold
from scripts.v2_p7.a_v2_step0_r3_fit import MODEL_PATH
from scripts.v2_p7.a_v2_step0_r3_inputs import KEYS, R1, R2, frame_path, input_spec, parquet_atomic

ARMS = ("r2", "events", "input", "refit")
NEW_ARMS = ARMS[1:]


def evidence_rows(
    day: str,
    original: pd.DataFrame,
    rebuilt: pd.DataFrame,
    old_age: pd.DataFrame,
    families: dict[str, list[str]],
    report: list[str],
) -> tuple[pd.DataFrame, list[dict]]:
    states, counts = [], []
    for family, values in families.items():
        before = (
            old_age.loc[old_age["family"].eq(family)].set_index("ts_code").reindex(original.index)
        )
        result = rebuilt.reindex(original.index)
        legacy = ~before["in_original"] & before["age"].notna() & ~before["has_values"]
        supplemented = result[values].notna().any(axis=1)
        ambiguity = result.get(
            f'{family.removesuffix("_freshness_days")}_ambiguity',
            pd.Series(False, index=result.index),
        ).eq(True)
        subset = pd.DataFrame(
            {
                "trade_date": day,
                "family": family,
                "old_age": before["age"],
                "new_age": result[family],
                "legacy_missing": legacy,
                "repaired": supplemented,
                "conflict": ambiguity,
            },
            index=original.index,
        )
        subset["classification"] = np.select(
            [supplemented, result[family].notna() & ~ambiguity],
            ["recoverable", "source_missing"],
            default="unproven",
        )
        states.append(subset.loc[legacy].reset_index())
        historical = original[values]
        new = result[values]
        row = {
            "day": day,
            "family": family,
            "rows": len(result),
            "fields": len(values),
            "legacy_affected": int(legacy.sum()),
            "deferred_in_r2": int(before["deferred_date_only"].sum()),
            "available_without_age": int((supplemented & result[family].isna()).sum()),
            "missing_with_version_cells": int(
                new.loc[result[family].notna() & ~ambiguity].isna().sum().sum()
            ),
            "unproven_version_rows": int((result[family].isna() | ambiguity).sum()),
            "filled_cells_from_r1_mother": int((historical.isna() & new.notna()).sum().sum()),
            "omitted_recoverable_cells": 0,
            "premature_rows": int(result[family].lt(0).sum()),
        }
        counts.append(row)
    for family in ("fundamental", "cashflow"):
        age = f"{family}_freshness_days"
        fields = [
            c
            for c in report
            if c != age
            and (
                (c.startswith(("zscore_ocf", "zscore_fcf", "zscore_capex")))
                == (family == "cashflow")
            )
            and c.endswith("_days") is False
        ]
        new = rebuilt.reindex(original.index)
        counts.append(
            {
                "day": day,
                "family": family,
                "rows": len(new),
                "fields": len(fields),
                "old_age_zero": int(original[age].eq(0).sum()),
                "missing_with_version_cells": int(
                    new.loc[new[age].notna(), fields].isna().sum().sum()
                ),
                "unproven_version_rows": int(new[age].isna().sum()),
                "filled_cells_from_r1_mother": int(
                    (original[fields].isna() & new[fields].notna()).sum().sum()
                ),
                "omitted_recoverable_cells": 0,
                "premature_rows": int(new[age].lt(0).sum()),
            }
        )
    return pd.concat(states, ignore_index=True), counts


def load_source(run: Path, day: str) -> pd.DataFrame:
    path = frame_path(run, day)
    if file_sha(path) != read_json(path.with_suffix(".json"))["file_sha256"]:
        raise ValueError(f"{day} 评分输入公告源身份漂移")
    return pd.read_parquet(path).set_index("ts_code", verify_integrity=True)


def score_shared_input(path: Path, signal: object, version: int) -> pd.DataFrame:
    event_fields = list(input_spec()[0])
    source = pd.read_parquet(path, columns=[*KEYS, *signal.feature_columns, *event_fields])
    results = []
    for day, frame in source.groupby("trade_date", sort=False):
        ranked = rank(day, signal, frame.set_index("ts_code", verify_integrity=True))
        results.append(ranked.assign(model_version=version))
    return pd.concat(results, ignore_index=True)


def write_segment_frozen(run: Path, name: str) -> None:
    start = perf_counter()
    output = run / "folds" / name
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "frozen_scores.json"
    if receipt_path.is_file():
        verify_files(output, read_json(receipt_path)["files"])
        return
    binding, frozen = bind_model(R1, name)
    days = binding["days"]
    old = R2 / "folds" / name
    r2 = read_json(old / "scores.json")
    if r2["days"] != days:
        raise ValueError(f"{name} R2 评分日历漂移")
    verify_files(old, r2["files"])
    qualifications = pd.read_parquet(old / "qualification.parquet")
    if qualifications.loc[qualifications["eligible"], "finance_state"].ne("non_financial").any():
        raise ValueError(f"{name} 合格行含已知金融或行业无证据")
    age_table = pd.read_parquet(old / "event_age.parquet")
    age_days = dict(tuple(age_table.groupby("trade_date", sort=False)))
    qual_days = {
        day: rows.set_index("ts_code", verify_integrity=True)
        for day, rows in qualifications.groupby("trade_date", sort=False)
    }
    families, report = input_spec()
    announcements = [*families, *sum(families.values(), [])]
    matrices = []
    ranked = []
    exposure, coverage = [], []
    keys = []
    for day in days:
        mother, proof = read_mother(R1, day)
        qual = qual_days[day]
        if set(qual.index) != set(mother.index):
            raise ValueError(f"{day} R1 母表与 R2 资格键集不符")
        original = mother.loc[qual.index[qual["eligible"]]].copy()
        source = load_source(run, day)
        if not original.index.isin(source.index).all():
            raise ValueError(f"{day} R2 合格行不在资料源母截面")
        events = original.copy(deep=False)
        events[announcements] = source.reindex(events.index)[announcements]
        complete = events.copy(deep=False)
        complete[report] = source.reindex(complete.index)[report]
        scored = rank(day, frozen, events)
        scored["model_version"] = binding["model_version"]
        ranked.append(scored)
        fields = [*frozen.feature_columns, *families]
        # 留存首轮模型列并集，后续按重训模型登记列读取。
        fallback = [c for c in complete if c not in fields and c not in KEYS]
        matrices.append(complete[[*fields, *fallback]].reset_index().assign(trade_date=day))
        eligible_rebuilt = source.reindex(complete.index)
        required = announcements + report
        pd.testing.assert_frame_equal(
            complete[required], eligible_rebuilt[required], check_exact=True
        )
        day_ages = age_days.get(day, age_table.iloc[:0])
        evidence, totals = evidence_rows(day, original, source, day_ages, families, report)
        coverage.extend(totals)
        exposure.append(evidence)
        keys.append(
            {
                "day": day,
                "qualified": len(original),
                "mother_sha256": proof["sha256"],
                "announcement_sha256": read_json(frame_path(run, day).with_suffix(".json"))[
                    "file_sha256"
                ],
            }
        )
    parquet_atomic(pd.concat(ranked, ignore_index=True), output / "events_ranked.parquet")
    for filename, table in [
        ("corrected_scoring_input.parquet", pd.concat(matrices, ignore_index=True)),
        ("qualification.parquet", qualifications),
        ("event_recovery.parquet", pd.concat(exposure, ignore_index=True)),
        ("coverage.parquet", pd.DataFrame(coverage)),
    ]:
        parquet_atomic(table, output / filename)
    shared = output / "corrected_scoring_input.parquet"
    identity = file_sha(shared)
    parquet_atomic(
        score_shared_input(shared, frozen, binding["model_version"]),
        output / "input_ranked.parquet",
    )
    write_json(
        receipt_path,
        {
            "days": days,
            "model": binding,
            "scoring_input_sha256": identity,
            "daily_sources": keys,
            "r2_segment_sha256": file_sha(old / "scores.json"),
            "files": {
                p.name: file_sha(p)
                for p in output.glob("*.parquet")
                if p.name != "refit_ranked.parquet"
            },
            "seconds": perf_counter() - start,
        },
    )
    logger.info("{} 冻结权重两种修正评分完成", name)


def write_segment_refit(run: Path, name: str) -> None:
    started = perf_counter()
    output = run / "folds" / name
    pin = output / "refit_scores.json"
    frozen = read_json(output / "frozen_scores.json")
    group = "split13" if name == "seam" else name
    model = read_json(run / "groups" / group / "completed.json")
    path = output / "corrected_scoring_input.parquet"
    shared = file_sha(path)
    if shared != frozen["scoring_input_sha256"] or frozen["days"] != score_days_for_fold(name):
        raise ValueError(f"{name} 两套权重评分素材身份不一致")
    if min(frozen["days"]) < model["boundary"]["first_oos"]:
        raise ValueError(f"{name} 评分早于模型首可用日")
    digest = file_sha(run / model["model_file"])
    if digest != model["files"][model["model_file"]]:
        raise ValueError(f"{name} 重训模型摘要变化")
    identity = {
        "group": group,
        "model_sha256": digest,
        "version": model["model_version"],
        "scoring_input_sha256": shared,
        "days": frozen["days"],
    }
    if pin.is_file():
        saved = read_json(pin)
        if saved["binding"] != identity:
            raise ValueError(f"{name} 已评分绑定变化")
        verify_files(output, saved["files"])
        return
    signal = model_signal(run / MODEL_PATH, model["model_version"])
    scores = output / "refit_ranked.parquet"
    parquet_atomic(score_shared_input(path, signal, model["model_version"]), scores)
    write_json(
        pin,
        {
            "binding": identity,
            "files": {scores.name: file_sha(scores)},
            "seconds": perf_counter() - started,
        },
    )
    logger.info("{} 同一修正源重训模型评分完成", name)
