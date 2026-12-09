"""第 0 步逐种子重载预测、历史资格反事实和连续账户的全量排名。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p3.t05b_fingerprint import _load_panel_score_frames, resolve_sub_model_seed
from scripts.v2_p3.t5_arm_assembly import build_signal_factory
from scripts.v2_p7.a_v2_baseline_fit import (
    DATA,
    FINAL,
    N_FOLDS,
    REFERENCE,
    SEEDS,
    file_sha,
    read_json,
    write_json,
)
from scripts.v2_p7.a_v2_baseline_inputs import END, GAP, TAIL, open_days, trade_calendar
from src.lazybull.data import DataLoader, Storage
from src.lazybull.universe import BasicUniverse
from src.lazybull.v2.sleeves._registry import get_sleeve_spec
from src.lazybull.v2.store.data_store import PanelDataStore

SCORE_FIELDS = [f"seed_{seed}" for seed in SEEDS] + ["score"]


def model_signal(models: Path, version: int) -> Any:
    spec = get_sleeve_spec("value", version="1")
    signal = build_signal_factory(spec, models)(spec.top_n)
    signal.update_model_version(version)
    signal._load_model()
    actual = tuple(resolve_sub_model_seed(model) for model in signal.model.models)
    if len(actual) != len(SEEDS) or set(actual) != set(SEEDS):
        raise ValueError(f"注册模型 v{version} 实际种子不符：{actual}")
    return signal


def predict(day: str, signal: Any, source: pd.DataFrame) -> pd.DataFrame:
    """按原模型的列序、事件衰减和质量门，保存早停截断后的三种子分数。"""
    table = signal._build_model_input(pd.Timestamp(day), source.copy())
    if table is None:
        return pd.DataFrame(columns=["ts_code", *SCORE_FIELDS])
    features, matrix = table
    members = np.stack([model.predict(matrix) for model in signal.model.models])
    if not np.isfinite(members).all():
        raise ValueError(f"{day} 出现非有限分数")
    actual = [resolve_sub_model_seed(model) for model in signal.model.models]
    result = pd.DataFrame(members.T, columns=[f"seed_{seed}" for seed in actual])
    result["score"] = members.mean(axis=0)
    result["ts_code"] = features["ts_code"].to_numpy()
    return result[["ts_code", *SCORE_FIELDS]]


def ordered(scores: pd.DataFrame, codes: Sequence[str] | pd.Series) -> pd.DataFrame:
    return scores.loc[scores["ts_code"].isin(codes)].sort_values("score", ascending=False)


def replay_universe() -> BasicUniverse:
    data = DataLoader(Storage(root_path=str(DATA)))
    return BasicUniverse(
        stock_basic=data.load_clean_stock_basic(),
        markets=["主板"],
        verbose=False,
        exclude_st=True,
        min_list_days=365,
        filter_suspended=True,
    )


def score_days_for_fold(name: str) -> list[str]:
    all_days = open_days(trade_calendar())
    if name == "tail":
        start, stop = TAIL, END
    elif name == "seam":
        start, stop = GAP, all_days[all_days.index(TAIL) - 1]
    else:
        boundary = read_json(REFERENCE / "folds" / name / "boundary.json")
        start, stop = boundary["test_start"], boundary["test_end"]
    return [day for day in all_days if start <= day <= stop]


def scores_from_panel(
    day: str, native: pd.DataFrame, current: Any, frozen: Any, candidates: list[str]
) -> pd.DataFrame:
    historical = predict(day, frozen, native)
    rescore = predict(day, current, native)
    old = historical.rename(columns={c: f"frozen_{c}" for c in SCORE_FIELDS})
    new = rescore.rename(columns={c: f"retrained_{c}" for c in SCORE_FIELDS})
    matching = old.merge(new, on="ts_code", how="outer", validate="one_to_one")
    for key, frame in (("frozen", historical), ("retrained", rescore)):
        top = ordered(frame, candidates).head(20)
        places = pd.Series(np.arange(1, len(top) + 1), index=top["ts_code"])
        matching[f"{key}_rank"] = matching["ts_code"].map(places)
    return matching.assign(trade_date=day)


def full_mother_rank(
    day: str, signal: Any, frame: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    # 保留模型的原生行缺失语义，截面质量门以实际入池子集判断。
    eligible = frame.loc[frame["eligible"]]
    history = eligible.loc[eligible["in_original"]]
    predictions = predict(day, signal, eligible) if not eligible.empty else predict_empty()
    counter = predict(day, signal, history) if not history.empty else predict_empty()
    predictions = predictions.sort_values("score", ascending=False)
    counter = counter.sort_values("score", ascending=False)
    rank = pd.Series(np.arange(1, len(counter) + 1), index=counter["ts_code"])
    predictions["same_qualification_panel_rank"] = predictions["ts_code"].map(rank)
    predictions["rank"] = np.arange(1, len(predictions) + 1)
    top = predictions.head(20)
    added = set(top["ts_code"]) - set(counter.head(20)["ts_code"])
    removed = set(counter.head(20)["ts_code"]) - set(top["ts_code"])
    return predictions.assign(trade_date=day), {
        "day": day,
        "mother": len(frame),
        "eligible": len(eligible),
        "predicted": len(predictions),
        "quality_refused": bool(len(eligible) and predictions.empty),
        "unknown_industry_pass_other_rules": int(
            (
                frame["finance_state"].eq("unresolved")
                & frame["basic_eligible"]
                & frame["pass_amount"]
                & frame["pass_value"]
            ).sum()
        ),
        "excluded_by_amount": int((frame["basic_eligible"] & ~frame["pass_amount"]).sum()),
        "excluded_by_value": int((frame["basic_eligible"] & ~frame["pass_value"]).sum()),
        "excluded_by_industry": int((frame["basic_eligible"] & ~frame["pass_industry"]).sum()),
        "eligible_missing_panel": int((~eligible["in_original"]).sum()),
        "restored_fields_in_top20": top["ts_code"]
        .map(eligible.set_index("ts_code")["model_fields_nonnull"])
        .to_list(),
        "added_top20": sorted(added),
        "removed_top20": sorted(removed),
    }


def predict_empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["ts_code", *SCORE_FIELDS])


def score_binding(run: Path, name: str, dates: list[str]) -> dict[str, Any]:
    fit_name = f"split{N_FOLDS - 1:02d}" if name == "seam" else name
    legacy = name.startswith("split")
    fit = read_json(run / "folds" / fit_name / "fit_replay.json")
    version = fit["model_version"]
    models = run / "root/models/stock_selection"
    model_hash = file_sha(models / f"v{version}_model.joblib")
    if fit["model_sha256"] != model_hash:
        raise ValueError(f"{name} 模型指纹与训练回执不一致")
    return {
        "days": dates,
        "model_version": version,
        "model_sha256": model_hash,
        "frozen_version": int(name.removeprefix("split")) + 1 if legacy else None,
        "code_sha256": file_sha(Path(__file__)),
        "inference_identity": file_sha(run / "inference/identity.json"),
    }


def score_fold(run: Path, name: str, store: PanelDataStore | None) -> None:
    dates = score_days_for_fold(name)
    identity = score_binding(run, name, dates)
    folder = run / "folds" / name
    folder.mkdir(parents=True, exist_ok=True)
    pin = folder / "scores.json"
    if pin.exists():
        old = read_json(pin)
        if old["identity"] != identity:
            raise ValueError(f"{name} 已有排名的输入身份不符")
        for file, expected in old["files"].items():
            if file_sha(folder / file) != expected:
                raise ValueError(f"{name} 排名分片指纹变化：{file}")
        return
    signals = model_signal(run / "root/models/stock_selection", identity["model_version"])
    frozen_version = identity["frozen_version"]
    frozen, source = None, {}
    universe = replay_universe()
    if frozen_version is not None:
        frozen = model_signal(REFERENCE / "root/models/stock_selection", frozen_version)
        if signals.feature_columns != frozen.feature_columns:
            raise ValueError(f"{name} 封存和重训模型列序不一致")
        source = _load_panel_score_frames(store, signals.feature_columns, dates)
    current_predictions, panel_predictions, coverage = [], [], []
    for day in dates:
        input_path = run / "inference" / f"{day}.parquet"
        proof = read_json(input_path.with_suffix(".json"))
        if file_sha(input_path) != proof["sha256"]:
            raise ValueError(f"{name} 候选母表漂移：{day}")
        frame = pd.read_parquet(input_path)
        result, facts = full_mother_rank(day, signals, frame)
        current_predictions.append(result)
        coverage.append({**facts, "input_sha256": proof["sha256"]})
        if frozen is not None:
            candidates = universe.get_stocks(
                pd.Timestamp(day), quote_data=frame[["trade_date", "ts_code", "is_suspended"]]
            )
            panel_predictions.append(
                scores_from_panel(day, source[day], signals, frozen, candidates)
            )
    kept = [frame for frame in current_predictions if not frame.empty]
    ranks = pd.concat(kept, ignore_index=True) if kept else predict_empty()
    ranks.assign(model_version=identity["model_version"]).to_parquet(
        folder / "ranked.parquet", index=False
    )
    files = ["ranked.parquet", "coverage.json"]
    write_json(folder / "coverage.json", coverage)
    if panel_predictions:
        pd.concat(panel_predictions, ignore_index=True).to_parquet(
            folder / "panel_seed_comparison.parquet", index=False
        )
        files.append("panel_seed_comparison.parquet")
    write_json(
        pin,
        {
            "identity": identity,
            "seed_order_for_mean": [
                resolve_sub_model_seed(model) for model in signals.model.models
            ],
            "files": {f: file_sha(folder / f) for f in files},
        },
    )
    logger.info("{} 重载预测完成，{} 日，{} 个合格股日评分", name, len(dates), len(ranks))


def score_all(run: Path, names: Sequence[str]) -> None:
    store = PanelDataStore(DATA) if any(name.startswith("split") for name in names) else None
    for name in names:
        score_fold(run, name, store)


def load_rankings(run: Path, names: Sequence[str]) -> dict[str, list[tuple[str, float]]]:
    ranked: dict[str, list[tuple[str, float]]] = {}
    for name in names:
        folder = run / "folds" / name
        manifest = read_json(folder / "scores.json")
        path = folder / "ranked.parquet"
        if file_sha(path) != manifest["files"][path.name]:
            raise ValueError(f"账户排名读取遇到散列变化：{path}")
        frame = pd.read_parquet(path)
        for day in manifest["identity"]["days"]:
            if day in ranked:
                raise ValueError(f"样本外排名的折边界重叠：{day}")
            ranked[day] = []
        for day, group in frame.groupby("trade_date", sort=False):
            if day not in ranked:
                raise ValueError(f"样本外排名出现未登记日：{day}")
            ranked[day] = list(zip(group["ts_code"], group["score"].astype(float)))
    if min(ranked) >= FINAL or max(ranked) > END:
        raise ValueError("排名日历缺历史窗或越过终点")
    return ranked
