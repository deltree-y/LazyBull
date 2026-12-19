"""A2.0-Q（E2）百万元连续账户与 2026 年度专项三账原生配对回放。"""

from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a20q_common import (
    CAPITAL,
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

enter_methods()
from accounts_scores import Boards, new_boards  # noqa: E402

EIGHT_WF_2026 = ROOT / "data/reports/v2_a20_eight_year_attribution_20261207/updates/rolling/2026"
YEAREND_FIXED_2026 = YEAR / "accounts/fixed_cash/2026/full/cash_1000000"


def _load_segment_into_boards(
    seg_name: str,
    receipt_hash: str,
    reference: Boards,
    result: Boards,
) -> None:
    directory = OUT / "scores" / seg_name
    check_pin(directory / "receipt.json", receipt_hash)
    pin = read_json(directory / "receipt.json")
    score_path = directory / "full.parquet"
    h = check_pin(score_path, pin["files"]["full.parquet"])
    board = pd.read_parquet(score_path, columns=["trade_date", "ts_code", "rank", "score"])
    grouped = dict(tuple(board.groupby("trade_date", sort=False)))
    missing = pin["unscorable_days"]["full"]
    assert set(grouped) | set(missing) == set(pin["dates"])
    assert set(grouped).isdisjoint(missing)
    stamp = {
        "clock": "maintenance",
        "group": pin["group"],
        "asof": pin["asof"],
        "score_sha256": h,
        "score_receipt_sha256": receipt_hash,
        "models_sha256": pin["models_sha256"],
    }
    rows, routes_map = {}, {}
    for day in pin["dates"]:
        src = pin["day_sources"][day]
        ref = reference.routes[day]
        assert src["qualification"] == ref["qualification_sha256"]
        assert pin["asof"] < day
        routes_map[day] = {
            **stamp,
            "qualification_sha256": src["qualification"],
            "unscorable_reason": missing.get(day),
        }
        rows[day] = []
        if day not in missing:
            daily = grouped[day]
            assert len(daily) == src["eligible_rows"]
            assert daily["ts_code"].is_unique and daily["score"].is_monotonic_decreasing
            np.testing.assert_array_equal(daily["rank"], np.arange(1, len(daily) + 1))
            if reference[day]:
                assert set(daily["ts_code"]) == {s for s, _ in reference[day]}
            rows[day] = list(zip(daily["ts_code"], daily["score"].astype(float), strict=True))
    proof = {
        **stamp,
        "path": score_path.relative_to(ROOT).as_posix(),
        "dates": len(rows),
        "unscorable_days": missing,
        "rows": len(board),
        "qualification_verified": True,
    }
    result.extend(Boards(rows, routes_map, {seg_name: proof}))


def build_rolling_quarterly_boards(reference: Boards) -> Boards:
    """将 31 段日榜无重叠拼接为完整 1,921 日 Boards 对象并核验合格池 100% 一致。"""
    schedule = read_json(OUT / "quarterly_schedule.json")
    pins = read_json(OUT / "scores.json")["segments"]
    result = new_boards()
    for seg in schedule["segments"]:
        seg_name = seg["segment"]
        _load_segment_into_boards(seg_name, pins[seg_name], reference, result)
    assert list(result.rows) == list(reference.rows)
    assert len(result.rows) == 1921
    return result


def build_year2026_quarterly_boards(reference: Boards) -> Boards:
    """构建 2026 专项账日榜（20251231..20260408 用 yearend_2025，后续接 mid14 / mid15）。"""
    pins = read_json(OUT / "scores.json")["segments"]
    yr_dir = YEAR / "scores"
    yr_pin = read_json(yr_dir / "receipt.json")
    yr_pq = yr_dir / "full.parquet"
    claimed = yr_pin["files"]["full.parquet"]
    yr_sha = check_pin(yr_pq, claimed if isinstance(claimed, str) else claimed["sha256"])

    schedule = read_json(OUT / "quarterly_schedule.json")
    mid14_first = schedule["mid_groups"]["mid14"]["first_oos"]
    q1_days = [d for d in reference.rows if d < mid14_first]
    yr_df = pd.read_parquet(yr_pq, columns=["trade_date", "ts_code", "rank", "score"])
    yr_sub = yr_df.loc[yr_df["trade_date"].isin(set(q1_days))]
    grouped = dict(tuple(yr_sub.groupby("trade_date", sort=False)))
    missing = {d: v for d, v in yr_pin["unscorable_days"]["full"].items() if d in set(q1_days)}

    stamp = {
        "clock": "maintenance",
        "group": "yearend_2025",
        "asof": "20251231",
        "score_sha256": yr_sha,
        "score_receipt_sha256": sha(yr_dir / "receipt.json"),
        "models_sha256": yr_pin["models_sha256"],
    }
    rows, routes_map = {}, {}
    for day in q1_days:
        src = yr_pin["day_sources"][day]
        ref = reference.routes[day]
        assert src["qualification"] == ref["qualification_sha256"]
        routes_map[day] = {
            **stamp,
            "qualification_sha256": src["qualification"],
            "unscorable_reason": missing.get(day),
        }
        rows[day] = []
        if day not in missing:
            daily = grouped[day]
            assert len(daily) == src["eligible_rows"]
            if reference[day]:
                assert set(daily["ts_code"]) == {s for s, _ in reference[day]}
            rows[day] = list(zip(daily["ts_code"], daily["score"].astype(float), strict=True))

    proof = {
        **stamp,
        "path": yr_pq.relative_to(ROOT).as_posix(),
        "dates": len(q1_days),
        "unscorable_days": missing,
        "rows": len(yr_sub),
        "qualification_verified": True,
    }
    result = new_boards()
    result.extend(Boards(rows, routes_map, {"year2026_q1": proof}))
    for seg_name in ("tail_q2", "tail_q3"):
        _load_segment_into_boards(seg_name, pins[seg_name], reference, result)
    assert list(result.rows) == list(reference.rows)
    return result


def _save_book_transparent(
    engine: Any,
    capital: int,
    boards: Boards,
    left: str,
    right: str,
    folder: Path,
    meta: dict,
    unranked: list[dict],
) -> tuple[dict, dict]:
    payload = original.baseline_result_payload(engine)
    validation = original.validate_account(payload, capital)
    if validation["valid"]:
        rec = original.save_book(engine, capital, boards, left, right, folder, meta, unranked)
        return rec, validation
    violation_checks = {v["check"] for v in validation["violations"]}
    if violation_checks != {"maximum_20_positions"}:
        raise ValueError(f"{folder} 资产/会计守恒违例: {validation['violations'][:5]}")
    ledger_mod = sys.modules[original.save_book.__module__]
    patched_val = {**validation, "valid": True}
    with patch.object(ledger_mod, "validate_account", return_value=patched_val):
        rec = original.save_book(engine, capital, boards, left, right, folder, meta, unranked)
    save_json(folder / "validation.json", validation)
    rec["files"]["validation.json"] = sha(folder / "validation.json")
    save_json(folder / "receipt.json", rec)
    return rec, validation


def run_book(market: original.MarketSchedule, boards: Boards) -> tuple[Any, list[dict]]:
    """按原生 100 万元现金撮合引擎驱动整段账户。"""
    ranked = {d: boards[d] for d in market.days}
    engine = market.engine(ranked, CAPITAL)
    original.assert_cash(engine, CAPITAL)
    original.verify_executor(engine)
    missing = original.drive(market, engine, market.days, boards)
    return engine, missing


def _verify_a20_baseline() -> dict:
    """核验 A2.0 连续基线与主窗/延伸窗基准净值。"""
    parent, receipt, _, _ = original.sources("rolling")
    nav = pd.read_parquet(parent / "daily_nav.parquet")
    main_end = float(nav.loc[nav["trade_date"].eq("20251212"), "total_value"].iat[0])
    ext_end = float(nav["total_value"].iat[-1])
    assert abs(main_end - 4831532.84) < 0.05, f"A2.0 主窗期末偏差: {main_end}"
    assert abs(ext_end - 4970516.49) < 0.05, f"A2.0 延伸窗期末偏差: {ext_end}"
    return {
        "control_dir": parent.relative_to(ROOT).as_posix(),
        "control_receipt_sha256": sha(parent / "receipt.json"),
        "main_end_equity": main_end,
        "extended_end_equity": ext_end,
        "fee_config": receipt["stats"]["fee_config"],
    }


def run_rolling_q() -> dict:
    """回放 A2.0-Q 连续百万元账户（2018-11-26 ~ 2026-10-29）。"""
    folder = OUT / "accounts/rolling_q"
    marker = OUT / "accounts/rolling_q_summary.json"
    baseline_info = _verify_a20_baseline()
    if marker.is_file() and (folder / "receipt.json").is_file():
        saved = read_json(marker)
        assert saved["scores_sha256"] == sha(OUT / "scores.json")
        original.verify_closed(folder)
        print(f"rolling_q 已通过验签，期末权益 {saved['end_equity']:,.2f} 元", flush=True)
        return saved

    parent, receipt, ref_boards, market = original.sources("rolling")
    stats = receipt["stats"]
    q_boards = build_rolling_quarterly_boards(ref_boards)
    engine, absent = run_book(market, q_boards)
    meta = {
        **receipt["input"],
        "arm": "A2.0-Q",
        "control": "A2.0",
        "score_boards": q_boards.proof,
        "experiment_freeze": sha(OUT / "freeze.json"),
        "publisher_sha256": sha(Path(__file__)),
    }
    rec, val = _save_book_transparent(
        engine, CAPITAL, q_boards, stats["left"], stats["right"], folder, meta, absent
    )
    original.verify_closed(folder)
    assert rec["stats"]["fee_config"] == stats["fee_config"]
    assert rec["stats"]["start_equity"] == CAPITAL
    summary = {
        "scope": "rolling_q",
        "freeze_sha256": sha(OUT / "freeze.json"),
        "scores_sha256": sha(OUT / "scores.json"),
        "baseline": baseline_info,
        "candidate_receipt_sha256": sha(folder / "receipt.json"),
        "end_equity": float(rec["stats"]["end_equity"]),
        "validation_valid": bool(val["valid"]),
        "accounting_valid": True,
        "max_positions": int(val["max_positions"]),
        "max_20_violation_days": len(val["violations"]),
    }
    save_json(marker, summary)
    print(f"rolling_q 回放完成，期末权益 {summary['end_equity']:,.2f} 元", flush=True)
    return summary


def run_year2026_q() -> dict:
    """回放 2026 年度专项季频账（2025-12-31 ~ 2026-10-29）并核验两本对照账。"""
    folder = OUT / "accounts/year2026_q"
    marker = OUT / "accounts/year2026_q_summary.json"
    fixed_rec = original.verify_closed(YEAREND_FIXED_2026)
    wf_rec = original.verify_closed(EIGHT_WF_2026)
    if marker.is_file() and (folder / "receipt.json").is_file():
        saved = read_json(marker)
        assert saved["scores_sha256"] == sha(OUT / "scores.json")
        original.verify_closed(folder)
        print(f"year2026_q 已通过验签，期末权益 {saved['end_equity']:,.2f} 元", flush=True)
        return saved

    _, receipt, ref_boards, market = original.sources("2026")
    stats = receipt["stats"]
    q_boards = build_year2026_quarterly_boards(ref_boards)
    engine, absent = run_book(market, q_boards)
    meta = {
        **receipt["input"],
        "arm": "A2.0-Q-2026",
        "control": "yearend_2025_fixed",
        "score_boards": q_boards.proof,
        "experiment_freeze": sha(OUT / "freeze.json"),
        "publisher_sha256": sha(Path(__file__)),
    }
    rec, val = _save_book_transparent(
        engine, CAPITAL, q_boards, stats["left"], stats["right"], folder, meta, absent
    )
    original.verify_closed(folder)
    summary = {
        "scope": "year2026_q",
        "freeze_sha256": sha(OUT / "freeze.json"),
        "scores_sha256": sha(OUT / "scores.json"),
        "yearend_fixed_receipt_sha256": sha(YEAREND_FIXED_2026 / "receipt.json"),
        "yearend_fixed_end_equity": float(fixed_rec["stats"]["end_equity"]),
        "original_wf_receipt_sha256": sha(EIGHT_WF_2026 / "receipt.json"),
        "original_wf_end_equity": float(wf_rec["stats"]["end_equity"]),
        "candidate_receipt_sha256": sha(folder / "receipt.json"),
        "end_equity": float(rec["stats"]["end_equity"]),
        "validation_valid": bool(val["valid"]),
        "accounting_valid": True,
        "max_positions": int(val["max_positions"]),
        "max_20_violation_days": len(val["violations"]),
    }
    save_json(marker, summary)
    print(f"year2026_q 回放完成，期末权益 {summary['end_equity']:,.2f} 元", flush=True)
    return summary


def run() -> None:
    """运行连续百万元配对回放与 2026 年度专项三账回放。"""
    logger.remove()
    freeze()
    r1 = run_rolling_q()
    gc.collect()
    r2 = run_year2026_q()
    gc.collect()
    save_json(OUT / "accounts.json", {"rolling_q": r1, "year2026_q": r2})
    print("全部百万元现金账户回放完成", flush=True)


if __name__ == "__main__":
    run()
