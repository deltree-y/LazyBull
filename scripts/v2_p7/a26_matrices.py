"""A2.6 基础母表、A2.0 实收矩阵、评分横截面复建及 6 列左连接校验。"""

from __future__ import annotations

import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from scripts.v2_p7 import a_v2_step0_r3_finance as r3_finance
from scripts.v2_p7.a26_common import (
    ADDED_COLUMNS,
    BASE,
    OUT,
    WORK,
    YEAR,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha
from scripts.v2_p7.a_v2_step0_r3_fit import keys_sha
from scripts.v2_p7.a_v2_step0_r3_inputs import input_spec, parquet_atomic

enter_methods()
import history_inputs as old_inputs  # noqa: E402
import history_matrices as orig_matrices  # noqa: E402
import score_models as native_score  # noqa: E402
from market_macd import CALENDAR, MacdState, MarketReplay, MarketSources  # noqa: E402

USES = ("fit", "early_stop", "calibration")
KEYS = ["trade_date", "ts_code"]


def _expected_market_pins() -> dict:
    return {
        **read_json(BASE / "sample_market_macd.json")["sources"],
        **read_json(BASE / "history_source_files.json")["market"],
    }


def _init_day_worker() -> None:
    global _PROVIDERS
    logger.remove()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    old_inputs.WORK = WORK
    old_inputs.CLOCKS = ("maintenance",)
    frozen_finance = read_json(BASE / "history_sources.json")["finance"]

    def _frozen_load_raw(family: str, fields: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
        prefix = f"raw/{family}/"
        rel_paths = sorted(k for k in frozen_finance if k.startswith(prefix))
        paths = [r3_finance.DATA / rel for rel in rel_paths]
        if not paths:
            raise FileNotFoundError(f"冻结清单缺财务原件 {family}")
        frame = pd.concat([pd.read_parquet(p, columns=fields) for p in paths], ignore_index=True)
        hashes = {}
        for rel, p in zip(rel_paths, paths, strict=True):
            actual = r3_finance.file_sha(p)
            expected = frozen_finance[rel]
            if actual != expected and rel != "raw/cashflow/2026-09-30.parquet":
                raise ValueError(f"冻结财务原件 SHA-256 漂移: {rel}")
            hashes[rel] = expected
        return frame, hashes

    r3_finance.load_raw = _frozen_load_raw
    _PROVIDERS = old_inputs.init_input_sources(publish=False)
    _PROVIDERS[0].expected.update(_expected_market_pins())


def _run_day_span(dates: list[str], ckpt: str, prefix: str) -> dict:
    market = _PROVIDERS[0]
    replay = MarketReplay(market, WORK / "checkpoints")
    replay.state = MacdState.load(Path(ckpt), market.days, market.pins[CALENDAR], prefix)
    assert replay.state.n_days == market.positions[dates[0]]
    local = {}
    for day in dates:
        macd = replay.advance(day)
        old_inputs.process_day(day, macd, replay.state.prefix, _PROVIDERS)
        local[day] = {
            area: read_json(old_inputs.work_file(area, "maintenance", day).with_suffix(".json"))[
                "sha256"
            ]
            for area in ("daily", "qualification")
        }
    baseline = read_json(BASE / "history_spans" / f"{dates[0]}_{dates[-1]}.json")
    assert baseline["market_prefix"] == replay.state.prefix
    assert baseline["identity"] == _PROVIDERS[-1]
    rec = {"first": dates[0], "last": dates[-1], "days": local, "prefix": replay.state.prefix}
    save(OUT / "days" / f"{dates[0]}.json", rec)
    print(f"母表完成 {dates[0]} 至 {dates[-1]}（{len(dates)} 日）", flush=True)
    return rec


def _span_complete(dates: list[str]) -> bool:
    note = OUT / "days" / f"{dates[0]}.json"
    if not note.is_file():
        return False
    rec = read_json(note)
    if sorted(rec["days"]) != dates:
        raise ValueError(f"母表分段日期不符 {dates[0]}")
    for day, areas in rec["days"].items():
        for area, digest in areas.items():
            path = WORK / area / "maintenance" / f"{day}.parquet"
            if not path.is_file() or not path.with_suffix(".json").is_file():
                return False
            check_pin(path, digest)
    return True


def build_base_days() -> None:
    """复建 A2.0 维护时钟基础母表与资格表，支持按 100 日分段断点续传。"""
    freeze()
    delivery = read_json(BASE / "delivery.json")
    for name, digest in delivery["methods"].items():
        check_pin(BASE / "methods" / name, digest)
    market = MarketSources(_expected_market_pins(), old_inputs.END)
    days = [d for d in market.days if d >= old_inputs.FIRST]
    chunks = [days[i:i + 100] for i in range(0, len(days), 100)]
    pending = [part for part in chunks if not _span_complete(part)]
    if pending:
        before = {market.days[market.positions[p[0]] - 1]: p for p in pending}
        replay = MarketReplay(market, WORK / "checkpoints", resume_before=pending[0][0])
        futures = []
        with ProcessPoolExecutor(max_workers=5, initializer=_init_day_worker) as pool:
            if replay.state.n_days:
                prev_day = market.days[replay.state.n_days - 1]
                if prev_day in before:
                    futures.append(
                        pool.submit(
                            _run_day_span,
                            before[prev_day],
                            str(replay.checkpoint()),
                            replay.state.prefix,
                        )
                    )
            for day, _, _ in replay.prices():
                if day in before:
                    futures.append(
                        pool.submit(
                            _run_day_span,
                            before[day],
                            str(replay.checkpoint()),
                            replay.state.prefix,
                        )
                    )
                for fut in futures:
                    if fut.done() and fut.exception() is not None:
                        fut.result()
                if day == max(before):
                    break
            assert len(futures) == len(pending)
            for fut in as_completed(futures):
                fut.result()
    save(
        OUT / "days.json",
        {
            "days": len(days),
            "history_sources": sha(BASE / "history_sources.json"),
            "spans": {p[0]: sha(OUT / "days" / f"{p[0]}.json") for p in chunks},
        },
    )
    print(f"基础母表复建完成，共 {len(days)} 日", flush=True)


def _check_matrix_fields(key: str, fresh: dict, base: dict) -> None:
    fields = (
        "input",
        "rows",
        "bounds",
        "keys_sha256",
        "label_sha256",
        "weight_sha256",
        "maturity",
        "cutoff",
        "full",
        "day_columns",
        "missing_by_column",
        "matrix_file_sha256",
    )
    for field in fields:
        if fresh[field] != base[field]:
            raise ValueError(f"{key} 重建对照矩阵不符 {field}")


def build_base_matrices() -> None:
    """复建并逐字节校验 15 组 A2.0 实收矩阵（fit/early_stop/calibration）。"""
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    published = OUT / "base_rebuild"
    orig_matrices.RUN = published
    orig_matrices.WORK = WORK
    sources = orig_matrices.MatrixSources()
    spec = read_json(BASE / "input_inventory.json")["groups"]
    bindings = read_json(BASE / "matrix_source_check.json")["matrices"]
    sample_sha = sha(BASE / "sample_check.json")
    checks = {}
    for group, config in spec.items():
        for use in USES:
            key = f"{group}/{use}"
            old = BASE / "matrix_receipts/maintenance" / group / f"{use}.json"
            base = read_json(old)
            model = read_json(BASE / "models/maintenance" / group / "receipt.json")
            check_pin(old, model["identity"]["inputs"][use]["receipt_sha256"])
            marker = OUT / "matrices" / group / f"{use}.json"
            preserved = published / "matrix_receipts/maintenance" / group / f"{use}.json"
            path = WORK / "matrices/maintenance" / group / f"{use}.parquet"
            if marker.is_file() and path.is_file():
                prior = read_json(marker)
                check_pin(preserved, prior["rebuilt_receipt"])
                check_pin(old, prior["parent_receipt"])
                check_pin(path, prior["sha256"])
                checks[key] = prior
                continue
            orig_matrices.RUN = (
                Path(tempfile.mkdtemp(dir=WORK, prefix=f"rebuild_{group}_{use}_"))
                if preserved.is_file() and not path.is_file()
                else published
            )
            fresh = orig_matrices.create_matrix(
                "maintenance", group, use, config, bindings[key], sources, sample_sha
            )
            _check_matrix_fields(key, fresh, base)
            checks[key] = {
                "parent_receipt": sha(old),
                "sha256": fresh["matrix_file_sha256"],
                "rows": fresh["rows"],
                "rebuilt_receipt": sha(preserved),
            }
            save(marker, checks[key])
            print(f"矩阵对齐完成 {key} ({fresh['rows']} 行)", flush=True)
    save(OUT / "matrices.json", checks)


def routes() -> list[tuple[str, str, Path]]:
    """返回全部 24 条评分路由（16 滚动段 + 8 固定年段）。"""
    inv = read_json(BASE / "input_inventory.json")
    rows = [
        ("rolling/" + s["segment"], s["group"], BASE / "scores/maintenance/rolling" / s["segment"])
        for s in inv["segments"]
    ]
    for s in inv["annual"]:
        year = s["year"]
        where = YEAR / "scores" if year == "2026" else BASE / "scores/maintenance/fixed" / year
        model = "yearend_2025" if year == "2026" else s["fixed_group"]
        rows.append(("fixed/" + year, model, where))
    return rows


def score_frame_path(day: str) -> Path:
    return WORK / "score_inputs" / day[:6] / f"{day}.parquet"


def source_model(group: str) -> Path:
    return YEAR / "fit" if group == "yearend_2025" else BASE / "models/maintenance" / group


def build_score_inputs() -> None:
    """复建每个评分日的原始候选横截面并校验 A2.0 四个来源指纹。"""
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    fam, report = input_spec()
    announcements = list(dict.fromkeys([*fam, *sum(fam.values(), []), *report]))
    needed, source = {}, {}
    for _, group, where in routes():
        pin = read_json(where / "receipt.json")
        assert pin["clock"] == "maintenance" and pin["group"] == group
        reg = source_model(group) / "receipt.json"
        check_pin(reg, pin["models_sha256"])
        cols = read_json(reg)["arms"]["full"]["columns"]
        for day in pin["dates"]:
            needed.setdefault(day, []).extend(cols)
            old = pin["day_sources"][day]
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
    for idx, day in enumerate(sorted(needed)):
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
            save(note, pin)
        result[day] = pin["sha256"]
        if idx % 200 == 0:
            print(f"评分横截面 {idx + 1}/{len(needed)} {day}", flush=True)
    save(
        OUT / "score_inputs.json",
        {"dates": result, "groups": {route: g for route, g, _ in routes()}},
    )
    print(f"评分横截面复建完成，共 {len(needed)} 日", flush=True)


def attach_added_columns(
    frame: pd.DataFrame,
    added_df: pd.DataFrame,
    columns_a20: list[str],
    *,
    has_label: bool = True,
    has_weight: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """按 (trade_date, ts_code) 左连接 6 列并逐列校验原矩阵字节零变化。"""
    n_rows = len(frame)
    orig_keys = keys_sha(frame)
    orig_label = matrix_sha(frame["_label"]) if has_label else None
    orig_weight = matrix_sha(frame["_weight"]) if has_weight else None
    orig_cols = {c: matrix_sha(frame[c]) for c in columns_a20}

    key_df = frame[KEYS].copy()
    key_df["trade_date"] = key_df["trade_date"].astype(str)
    key_df["ts_code"] = key_df["ts_code"].astype(str)
    right = added_df[[*KEYS, *ADDED_COLUMNS]].copy()
    right["trade_date"] = right["trade_date"].astype(str)
    right["ts_code"] = right["ts_code"].astype(str)
    merged = key_df.merge(right, on=KEYS, how="left", validate="many_to_one", sort=False)
    assert len(merged) == n_rows

    out = frame.copy()
    for col in ADDED_COLUMNS:
        vals = merged[col].to_numpy(dtype="float64")
        if np.isinf(vals).any():
            raise ValueError(f"拼接后 {col} 出现无穷值")
        out[col] = vals

    assert len(out) == n_rows
    assert keys_sha(out) == orig_keys
    if has_label:
        assert matrix_sha(out["_label"]) == orig_label
    if has_weight:
        assert matrix_sha(out["_weight"]) == orig_weight
    for col, digest in orig_cols.items():
        if matrix_sha(out[col]) != digest:
            raise ValueError(f"拼接后原列 {col} 字节摘要发生变化")

    stats = {
        "rows": n_rows,
        "added_non_null": {c: int(out[c].notna().sum()) for c in ADDED_COLUMNS},
        "added_missing_rate": {c: float(out[c].isna().mean()) for c in ADDED_COLUMNS},
        "unchanged_columns_count": len(orig_cols),
    }
    return out, stats


def main() -> None:
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_var] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=["days", "matrices", "score_inputs", "all"], default="all", nargs="?"
    )
    step = parser.parse_args().step
    if step in ("days", "all"):
        build_base_days()
    if step in ("matrices", "all"):
        build_base_matrices()
    if step in ("score_inputs", "all"):
        build_score_inputs()


if __name__ == "__main__":
    main()
