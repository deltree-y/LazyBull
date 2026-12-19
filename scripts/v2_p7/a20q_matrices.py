"""A2.0-Q（E2）16 组季度三段训练矩阵构建（含共享日等价核验）与后半季评分横截面复建。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from scripts.v2_p7.a20q_common import (
    BASE,
    OUT,
    ROOT,
    USES,
    WORK,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save_json,
    sha,
)
from scripts.v2_p7.a20q_days import build_base_days
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha
from scripts.v2_p7.a_v2_baseline_inputs import partition
from scripts.v2_p7.a_v2_step0_r3_fit import keys_sha
from scripts.v2_p7.a_v2_step0_r3_inputs import R1, RUN as R3, input_spec, parquet_atomic
from scripts.v2_p7.a_v2_step0_r3_score import load_source
from src.lazybull.universe.domains import domain_market_whitelist
from src.lazybull.v2.common.freshness import (
    FRESHNESS_STRATEGY_STATE_KEEP_EVENT_DECAY,
    apply_serving_event_decay,
)

enter_methods()
import score_models as native_score  # noqa: E402
from labels import KEYS, LabelSources, project_neutral  # noqa: E402

FLAGS = ["is_st", "is_suspended", "is_limit_up"]
DAY_LABELS = ["raw_return", "neutral_return", "maturity", "maturity_status", "tradable"]


def _load_daily_train_day(
    day: str,
    columns: list[str],
    announcements: list[str],
    event_freshness_cols: list[str],
    disclosure: tuple,
    board_codes: set[str],
    labels_src: LabelSources,
    asof: str,
    half_life_days: float = 120.0,
) -> tuple[pd.DataFrame, str]:
    """构建单日训练横截面（R1 + R3 公告 + 披露修正 + maintenance 日表 + 事件新鲜度衰减）。"""
    day_cache = WORK / "train_days" / f"{day}.parquet"
    if day_cache.is_file():
        cached = pd.read_parquet(day_cache, columns=[*KEYS, *columns, "neutral_return"])
        _, maturity = labels_src.endpoints(day)
        if maturity > asof:
            raise ValueError(f"{day} 成熟日 {maturity} 超出 asof={asof}")
        return cached, maturity

    tech_path = WORK / "daily/maintenance" / f"{day}.parquet"
    tech_pin = read_json(tech_path.with_suffix(".json"))
    check_pin(tech_path, tech_pin["sha256"])
    tech_fields = [c for c in tech_pin["fields"] if c in columns]
    tech = pd.read_parquet(
        tech_path, columns=["ts_code", *tech_fields, *DAY_LABELS]
    ).set_index("ts_code")
    assert tech.index.is_unique

    clean_path = partition("clean/daily", day)
    quote = pd.read_parquet(clean_path, columns=["ts_code", "tradable", *FLAGS]).set_index(
        "ts_code"
    )
    assert quote.index.is_unique
    _, maturity = labels_src.endpoints(day)
    if maturity > asof or not tech["maturity"].astype(str).eq(maturity).all():
        raise ValueError(f"{day} 成熟日 {maturity} 超出 asof={asof}")

    tradable = quote["tradable"].eq(1)
    mature = tech["maturity_status"].eq("mature") & np.isfinite(tech["raw_return"])
    board = quote.index.isin(board_codes)
    flags_clear = ~quote[FLAGS].astype(bool).any(axis=1)
    eligible = sorted(
        quote.index[
            board & flags_clear & tradable & mature.reindex(quote.index, fill_value=False)
        ].tolist()
    )

    r1_path = R1 / f"root/features/cs_train/{day}.parquet"
    r1_df = pd.read_parquet(r1_path).set_index("ts_code")
    assert r1_df.index.is_unique
    sub = r1_df.reindex(eligible).copy()
    sub["trade_date"] = day

    ann_needed = list(
        dict.fromkeys([c for c in announcements if c in columns or c in event_freshness_cols])
    )
    if ann_needed:
        approved = load_source(R3, day).reindex(eligible)
        for col in ann_needed:
            if col in approved.columns:
                sub[col] = approved[col]

    profit, disclosures = disclosure
    stock_day = sub.reset_index().copy()
    fixed = disclosures.overlay(stock_day.drop(columns=profit, errors="ignore"))
    pd.testing.assert_frame_equal(fixed[KEYS], stock_day[KEYS], check_exact=True)
    fix_updates = {col: fixed[col] for col in fixed if col not in KEYS}

    tech_aligned = tech.reindex(eligible).reset_index(drop=True)
    for col in tech_fields:
        vals = tech_aligned[col]
        fix_updates[col] = vals.astype(stock_day[col].dtype) if col in stock_day else vals
    fix_updates["neutral_return"] = tech_aligned["neutral_return"].to_numpy(dtype="float64")
    stock_day = stock_day.assign(**fix_updates)
    if not np.isfinite(stock_day["neutral_return"]).all():
        raise ValueError(f"{day} 存在非有限 neutral_return")

    # 复现训练侧 state_keep_event_decay（半衰期 120 日）
    stock_day = apply_serving_event_decay(
        stock_day, FRESHNESS_STRATEGY_STATE_KEEP_EVENT_DECAY, half_life_days
    )
    out_day = stock_day.reindex(columns=[*KEYS, *columns, "neutral_return"])
    return out_day, maturity


def _prebuild_train_days(
    all_days: list[str],
    all_cols: list[str],
    announcements: list[str],
    event_freshness_cols: list[str],
    disclosure: tuple,
    board_codes: set[str],
    labels_src: LabelSources,
) -> None:
    """将所有涉及的训练日一次性生成并缓存至 WORK/train_days/，避免 16 组重复计算。"""
    cache_dir = WORK / "train_days"
    cache_dir.mkdir(parents=True, exist_ok=True)
    max_asof = "20261029"
    for idx, day in enumerate(all_days):
        p = cache_dir / f"{day}.parquet"
        if p.is_file():
            continue
        day_df, _ = _load_daily_train_day(
            day,
            all_cols,
            announcements,
            event_freshness_cols,
            disclosure,
            board_codes,
            labels_src,
            max_asof,
        )
        parquet_atomic(day_df, p)
        if idx % 300 == 0:
            print(f"训练日缓存 {idx + 1}/{len(all_days)} {day}", flush=True)


def _verify_shared_day_equivalence(
    inv: dict,
    announcements: list[str],
    event_freshness_cols: list[str],
    disclosure: tuple,
    board_codes: set[str],
    labels_src: LabelSources,
) -> dict:
    """抽样核验单日重建与已封存 A2.0 矩阵在共享交易日逐列等价（容差 1e-9）。"""
    bindings = read_json(BASE / "matrix_source_check.json")["matrices"]
    checks = []
    samples = (("split00", "calibration", "20181024"), ("tail", "calibration", "20251201"))
    for group, use, sample_day in samples:
        spec = inv["groups"][group]
        cols = spec["full"]
        rebuilt, mat = _load_daily_train_day(
            sample_day,
            cols,
            announcements,
            event_freshness_cols,
            disclosure,
            board_codes,
            labels_src,
            spec["asof"],
        )
        orig_pq = ROOT / bindings[f"{group}/{use}"]["source"]["path"]
        orig_day = pd.read_parquet(
            orig_pq, columns=[*KEYS, *cols], filters=[("trade_date", "==", sample_day)]
        )
        assert set(rebuilt["ts_code"]) == set(orig_day["ts_code"])
        tech_pin = read_json(WORK / "daily/maintenance" / f"{sample_day}.json")
        non_tech = [
            c
            for c in cols
            if c not in tech_pin["fields"]
            and c not in bindings[f"{group}/{use}"]["overlay_fields"]
        ]
        a = rebuilt.set_index("ts_code")[non_tech].sort_index().to_numpy(dtype=float)
        b = orig_day.set_index("ts_code")[non_tech].sort_index().to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True):
            max_abs = float(np.nanmax(np.abs(a - b)))
            raise ValueError(f"共享日 {group}/{sample_day} 抽样不等价 max_abs={max_abs}")
        diff_arr = np.abs(a - b) / np.maximum(1.0, np.abs(b))
        max_rel = float(np.nanmax(diff_arr)) if np.isfinite(diff_arr).any() else 0.0
        checks.append(
            {
                "group": group,
                "use": use,
                "day": sample_day,
                "maturity": mat,
                "rows": len(rebuilt),
                "non_tech_cols_checked": len(non_tech),
                "max_rel_diff": max_rel,
            }
        )
    return {"passed": True, "tol": 1e-9, "checks": checks}


def _build_single_matrix(
    mid_name: str,
    use: str,
    mid_spec: dict,
    train_params: dict,
    days: list[str],
    announcements: list[str],
    event_freshness_cols: list[str],
    disclosure: tuple,
    board_codes: set[str],
    labels_src: LabelSources,
) -> dict:
    out_pq = WORK / "matrices" / mid_name / f"{use}.parquet"
    marker = OUT / "matrices" / mid_name / f"{use}.json"
    if marker.is_file() and out_pq.is_file():
        saved = read_json(marker)
        check_pin(out_pq, saved["matrix_file_sha256"])
        return saved

    cols = mid_spec["columns"]
    asof = mid_spec["asof"]
    half_life = float(train_params.get("event_freshness_half_life_days", 120.0))
    parts = []
    latest_mat = ""
    for day in days:
        day_df, mat = _load_daily_train_day(
            day,
            cols,
            announcements,
            event_freshness_cols,
            disclosure,
            board_codes,
            labels_src,
            asof,
            half_life_days=half_life,
        )
        if mat > latest_mat:
            latest_mat = mat
        parts.append(day_df)
    full_df = pd.concat(parts, ignore_index=True)
    proj = project_neutral(
        full_df[[*KEYS, "neutral_return"]], use, train_params, label_dtype="float32"
    )
    pd.testing.assert_frame_equal(proj[KEYS], full_df[KEYS], check_exact=True)
    extra = ["_label", "_weight"] if use == "fit" else ["_label"]
    for col in extra:
        full_df[col] = proj[col].to_numpy()
    if not np.isfinite(full_df["_label"]).all():
        raise ValueError(f"{mid_name}/{use} 存在非有限 _label")
    if use == "fit" and (
        not np.isfinite(full_df["_weight"]).all() or not full_df["_weight"].gt(0).all()
    ):
        raise ValueError(f"{mid_name}/{use} 存在非法 _weight")

    out_df = full_df[[*KEYS, *cols, *extra]]
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    parquet_atomic(out_df, out_pq)
    rec = {
        "group": mid_name,
        "parent_group": mid_spec["parent_group"],
        "purpose": use,
        "asof": asof,
        "maturity": latest_mat,
        "bounds": [days[0], days[-1]],
        "days": len(days),
        "rows": len(out_df),
        "keys_sha256": keys_sha(out_df),
        "label_sha256": matrix_sha(out_df["_label"]),
        "weight_sha256": matrix_sha(out_df["_weight"]) if use == "fit" else None,
        "matrix_file_sha256": sha(out_pq),
        "columns": cols,
    }
    save_json(marker, rec)
    print(f"季度矩阵完成 {mid_name}/{use} ({len(out_df)} 行, mat={latest_mat})", flush=True)
    return rec


def build_mid_matrices() -> None:
    """为 16 个新增季度组 mid00..mid15 构建 fit/early_stop/calibration 三段矩阵。"""
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    inv = read_json(BASE / "input_inventory.json")
    schedule = read_json(OUT / "quarterly_schedule.json")
    labels_src = LabelSources()
    stock_basic = pd.read_parquet(
        ROOT / "data/clean/stock_basic.parquet", columns=["ts_code", "market"]
    )
    board_codes = set(
        stock_basic.loc[stock_basic["market"].isin(domain_market_whitelist("main")), "ts_code"]
    )
    fam, report = input_spec()
    event_freshness_cols = list(fam)
    announcements = list(dict.fromkeys([*fam, *sum(fam.values(), []), *report]))
    disclosure = native_score.disclosure_source()

    equiv = _verify_shared_day_equivalence(
        inv, announcements, event_freshness_cols, disclosure, board_codes, labels_src
    )
    save_json(OUT / "matrix_equivalence_check.json", equiv)
    print("共享日逐列等价核验通过:", equiv["checks"], flush=True)

    opened = labels_src.days
    all_cols = list(
        dict.fromkeys(c for spec in schedule["mid_groups"].values() for c in spec["columns"])
    )
    needed_days: set[str] = set()
    for mid_spec in schedule["mid_groups"].values():
        for use in USES:
            b0, b1 = mid_spec["uses"][use]["signal_bounds"]
            needed_days.update(d for d in opened if b0 <= d <= b1)
    _prebuild_train_days(
        sorted(needed_days),
        all_cols,
        announcements,
        event_freshness_cols,
        disclosure,
        board_codes,
        labels_src,
    )

    checks = {}
    for mid_name, mid_spec in schedule["mid_groups"].items():
        parent_params = inv["groups"][mid_spec["parent_group"]]["train_params"]
        for use in USES:
            b0, b1 = mid_spec["uses"][use]["signal_bounds"]
            use_days = [d for d in opened if b0 <= d <= b1]
            assert len(use_days) == mid_spec["uses"][use]["signal_days"]
            checks[f"{mid_name}/{use}"] = _build_single_matrix(
                mid_name,
                use,
                mid_spec,
                parent_params,
                use_days,
                announcements,
                event_freshness_cols,
                disclosure,
                board_codes,
                labels_src,
            )
    save_json(OUT / "matrices.json", checks)
    print(f"全部 {len(checks)} 份季度训练矩阵构建完成", flush=True)


def score_frame_path(day: str) -> Path:
    return WORK / "score_inputs" / day[:6] / f"{day}.parquet"


def build_q2_score_inputs() -> None:
    """仅为 16 个后半季评分段涉及的交易日复建候选横截面并校验 A2.0 来源指纹。"""
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    schedule = read_json(OUT / "quarterly_schedule.json")
    fam, report = input_spec()
    announcements = list(dict.fromkeys([*fam, *sum(fam.values(), []), *report]))
    needed: dict[str, list[str]] = {}
    source: dict[str, dict] = {}
    for seg in schedule["segments"]:
        if seg["source"] != "new_quarterly":
            continue
        mid_spec = schedule["mid_groups"][seg["model_group"]]
        orig_pin = read_json(ROOT / seg["source_score_dir"] / "receipt.json")
        for day in seg["dates"]:
            needed.setdefault(day, []).extend(mid_spec["columns"])
            old = orig_pin["day_sources"][day]
            normal = {
                k: old[k] for k in ("mother", "announcements", "qualification", "eligible_rows")
            }
            normal["technology"] = old.get("archive_technology_with_labels", old["technology"])
            if day in source:
                assert source[day] == normal
            source[day] = normal

    disclosure = native_score.disclosure_source()
    native_score.work_file = lambda area, clock, day: WORK / area / clock / f"{day}.parquet"
    result = {}
    all_days = sorted(needed)
    for idx, day in enumerate(all_days):
        path = score_frame_path(day)
        fields = list(dict.fromkeys([*native_score.KEYS, *needed[day], *fam]))
        note = path.with_suffix(".json")
        if note.is_file() and path.is_file():
            pin = read_json(note)
            assert pin["fields"] == fields and pin["sources"] == source[day]
            check_pin(path, pin["sha256"])
        else:
            features = [n for n in fields if n not in native_score.KEYS]
            frame, derived = native_score.prep_source(
                day, "maintenance", features, announcements, disclosure
            )
            if derived != source[day]:
                raise ValueError(f"{day} 母表或股票池与 A2.0 不符")
            path.parent.mkdir(parents=True, exist_ok=True)
            parquet_atomic(frame[fields], path)
            pin = {"sources": derived, "fields": fields, "sha256": sha(path)}
            save_json(note, pin)
        result[day] = pin["sha256"]
        if idx % 200 == 0:
            print(f"后半季评分横截面 {idx + 1}/{len(all_days)} {day}", flush=True)
    save_json(OUT / "score_inputs.json", {"dates": result, "n_days": len(result)})
    print(f"后半季评分横截面复建完成，共 {len(result)} 日", flush=True)


def main() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=["days", "matrices", "score_inputs", "all"], default="all", nargs="?"
    )
    step = parser.parse_args().step
    if step in ("days", "all"):
        build_base_days()
    if step in ("matrices", "all"):
        build_mid_matrices()
    if step in ("score_inputs", "all"):
        build_q2_score_inputs()


if __name__ == "__main__":
    main()
