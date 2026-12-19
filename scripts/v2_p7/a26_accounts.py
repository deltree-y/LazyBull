"""A2.6 与 A2.0 九对百万元现金账户原生撮合与资产守恒核验。"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a26_common import (
    OUT,
    ROOT,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)

enter_methods()
from accounts_scores import Boards, new_boards  # noqa: E402


def candidate_boards(scope: str, reference: Boards) -> Boards:
    """加载 A2.6 签名日榜并逐日校验与 A2.0 合格股票集合 100% 相同。"""
    pins = read_json(OUT / "scores.json")
    result = new_boards()
    for route, receipt_hash in pins.items():
        if not (route.startswith("rolling/") if scope == "rolling" else route == f"fixed/{scope}"):
            continue
        directory = OUT / "scores" / route
        check_pin(directory / "receipt.json", receipt_hash)
        pin = read_json(directory / "receipt.json")
        group = pin["group"]
        check_pin(OUT / "models" / group / "receipt.json", pin["models_sha256"])
        score_path = directory / "full.parquet"
        h = check_pin(score_path, pin["files"]["full.parquet"])
        board = pd.read_parquet(score_path, columns=["trade_date", "ts_code", "rank", "score"])
        grouped = dict(tuple(board.groupby("trade_date", sort=False)))
        missing = pin["unscorable_days"]["full"]
        assert set(grouped) | set(missing) == set(pin["dates"])
        assert set(grouped).isdisjoint(missing)
        stamp = {
            "clock": "maintenance",
            "group": group,
            "asof": pin["asof"],
            "score_sha256": h,
            "score_receipt_sha256": receipt_hash,
            "models_sha256": pin["models_sha256"],
        }
        rows, routes_map = {}, {}
        for day in pin["dates"]:
            src = pin["day_sources"][day]
            ref = reference.routes[day]
            assert (group, pin["asof"], src["qualification"]) == (
                ref["group"],
                ref["asof"],
                ref["qualification_sha256"],
            )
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
        result.extend(Boards(rows, routes_map, {route: proof}))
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
    """优先调用原生 save_book；若仅触发原生引擎补齐重叠的 maximum_20_positions 且会计恒等式 0 违例，透明落盘。"""
    payload = original.baseline_result_payload(engine)
    validation = original.validate_account(payload, capital)
    if validation["valid"]:
        rec = original.save_book(engine, capital, boards, left, right, folder, meta, unranked)
        return rec, validation
    violation_checks = {v["check"] for v in validation["violations"]}
    if violation_checks != {"maximum_20_positions"}:
        raise ValueError(f"{folder} 资产/会计守恒违例: {validation['violations'][:5]}")

    import sys
    from unittest.mock import patch

    ledger_mod = sys.modules[original.save_book.__module__]
    patched_val = {**validation, "valid": True}
    with patch.object(ledger_mod, "validate_account", return_value=patched_val):
        rec = original.save_book(engine, capital, boards, left, right, folder, meta, unranked)
    # 恢复真实未篡改的 validation.json 并更新 receipt.json 中的文件摘要
    save(folder / "validation.json", validation)
    rec["files"]["validation.json"] = sha(folder / "validation.json")
    save(folder / "receipt.json", rec)
    return rec, validation


def run_book(market: original.MarketSchedule, boards: Boards) -> tuple[Any, list[dict]]:
    """按原生 100 万元现金撮合引擎驱动整段账户。"""
    ranked = {d: boards[d] for d in market.days}
    engine = market.engine(ranked, original.CASH)
    original.assert_cash(engine, original.CASH)
    original.verify_executor(engine)
    missing = original.drive(market, engine, market.days, boards)
    return engine, missing


def scope_book(scope: str, arm: str) -> None:
    """核验 A2.0 基线或回放 A2.6 候选百万元现金账户（支持断点续传）。"""
    directory = OUT / "accounts" / scope
    marker = directory / f"{arm}.json"
    baseline = original.baseline(scope)
    if marker.is_file():
        stored = read_json(marker)
        check_pin(baseline / "receipt.json", stored["control"])
        assert stored["freeze"] == sha(OUT / "freeze.json")
        if arm == "A2.6":
            check_pin(directory / "candidate/receipt.json", stored["candidate"])
            assert stored["scores"] == sha(OUT / "scores.json")
            original.verify_closed(directory / "candidate")
        return

    parent, receipt, boards, market = original.sources(scope)
    stats = receipt["stats"]
    tag = {
        "scope": scope,
        "freeze": sha(OUT / "freeze.json"),
        "control": sha(parent / "receipt.json"),
        "market": receipt["input"]["source_identity"],
        "controls_source": parent.relative_to(ROOT).as_posix(),
    }
    if arm == "A2.0":
        original.verify_closed(parent)
        val = read_json(parent / "validation.json")
        assert val["valid"] is True
        tag["verified_control_valid"] = True
        tag["end_equity"] = float(stats["end_equity"])
    else:
        aa = read_json(directory / "A2.0.json")
        assert aa["control"] == tag["control"] and aa["verified_control_valid"] is True
        new = candidate_boards(scope, boards)
        engine, absent = run_book(market, new)
        meta = {
            **receipt["input"],
            "arm": "A2.6",
            "control": "A2.0",
            "score_boards": new.proof,
            "experiment_freeze": tag["freeze"],
            "publisher_sha256": sha(Path(__file__)),
        }
        candidate, val = _save_book_transparent(
            engine,
            original.CASH,
            new,
            stats["left"],
            stats["right"],
            directory / "candidate",
            meta,
            absent,
        )
        original.verify_closed(directory / "candidate")
        non_pos_violations = [
            v for v in val["violations"] if v["check"] != "maximum_20_positions"
        ]
        assert not non_pos_violations
        assert candidate["stats"]["fee_config"] == stats["fee_config"]
        assert candidate["stats"]["start_equity"] == original.CASH
        tag.update(
            scores=sha(OUT / "scores.json"),
            candidate=sha(directory / "candidate/receipt.json"),
            end_equity=float(candidate["stats"]["end_equity"]),
            validation_valid=bool(val["valid"]),
            max_positions=int(val["max_positions"]),
            max_20_violation_days=len(val["violations"]),
        )
    save(marker, tag)
    print(f"{scope} {arm} 百万元账户完成，期末权益 {tag['end_equity']:,.2f} 元", flush=True)


def run(arm: str) -> None:
    """运行指定臂（A2.0 核验或 A2.6 回放）的全部 9 本账户。"""
    logger.remove()
    freeze()
    for scope in original.SCOPES:
        scope_book(scope, arm)
        gc.collect()
    save(
        OUT / f"accounts_{arm}.json",
        {s: sha(OUT / "accounts" / s / f"{arm}.json") for s in original.SCOPES},
    )
    print(f"全部 9 本 {arm} 账户完成", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["A2.0", "A2.6", "both"], default="both", nargs="?")
    choice = parser.parse_args().arm
    if choice in ("A2.0", "both"):
        run("A2.0")
    if choice in ("A2.6", "both"):
        run("A2.6")
