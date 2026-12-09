"""以同一原生撮合重放 A2.0 和 A2.4 的九对百万元账户。"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a24_inputs import (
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
from accounts_scores import Boards, new_boards


def candidate_boards(scope: str, reference: Boards) -> Boards:
    pins = read_json(OUT / "scores.json")
    result = new_boards()
    for route, receipt_hash in pins.items():
        if not (route.startswith("rolling/") if scope == "rolling" else route == f"fixed/{scope}"):
            continue
        directory = OUT / "scores" / route
        check_pin(directory / "receipt.json", receipt_hash)
        pin = read_json(directory / "receipt.json")
        g = pin["group"]
        check_pin(OUT / "models" / g / "receipt.json", pin["models_sha256"])
        score_path = directory / "full.parquet"
        h = check_pin(score_path, pin["files"]["full.parquet"])
        board = pd.read_parquet(score_path, columns=["trade_date", "ts_code", "rank", "score"])
        groups = dict(tuple(board.groupby("trade_date", sort=False)))
        missing = pin["unscorable_days"]["full"]
        assert set(groups) | set(missing) == set(pin["dates"]) and set(groups).isdisjoint(missing)
        stamp = {
            "clock": "maintenance",
            "group": g,
            "asof": pin["asof"],
            "score_sha256": h,
            "score_receipt_sha256": receipt_hash,
            "models_sha256": pin["models_sha256"],
        }
        rows, routes = {}, {}
        for day in pin["dates"]:
            source = pin["day_sources"][day]
            ref = reference.routes[day]
            assert (g, pin["asof"], source["qualification"]) == (
                ref["group"],
                ref["asof"],
                ref["qualification_sha256"],
            )
            routes[day] = {
                **stamp,
                "qualification_sha256": source["qualification"],
                "unscorable_reason": missing.get(day),
            }
            rows[day] = []
            if day not in missing:
                daily = groups[day]
                assert (
                    len(daily) == source["eligible_rows"]
                    and daily.ts_code.is_unique
                    and daily.score.is_monotonic_decreasing
                )
                np.testing.assert_array_equal(daily["rank"], np.arange(1, len(daily) + 1))
                if reference[day]:
                    assert set(daily.ts_code) == {s for s, _ in reference[day]}
                rows[day] = list(zip(daily.ts_code, daily.score.astype(float), strict=True))
        proof = {
            **stamp,
            "path": score_path.relative_to(ROOT).as_posix(),
            "dates": len(rows),
            "unscorable_days": missing,
            "rows": len(board),
            "qualification_verified": True,
        }
        result.extend(Boards(rows, routes, {route: proof}))
    assert list(result.rows) == list(reference.rows)
    return result


def run_book(market: original.MarketSchedule, boards: Boards) -> tuple[Any, list[dict]]:
    ranked = {d: boards[d] for d in market.days}
    engine = market.engine(ranked, original.CASH)
    original.assert_cash(engine, original.CASH)
    original.verify_executor(engine)
    missing = original.drive(market, engine, market.days, boards)
    return engine, missing


def scope_book(scope: str, arm: str) -> None:
    directory = OUT / "accounts" / scope
    marker = directory / (arm + ".json")
    baseline = original.baseline(scope)
    if marker.is_file():
        stored = read_json(marker)
        check_pin(baseline / "receipt.json", stored["control"])
        assert stored["freeze"] == sha(OUT / "freeze.json")
        if arm == "A2.4":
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
        engine, absent = run_book(market, boards)
        tag["identical_tables"] = original.compare_original(engine, absent, parent, stats)
    else:
        aa = read_json(directory / "A2.0.json")
        assert aa["control"] == tag["control"] and aa["identical_tables"]
        new = candidate_boards(scope, boards)
        engine, absent = run_book(market, new)
        meta = {
            **receipt["input"],
            "arm": "A2.4",
            "control": "A2.0",
            "score_boards": new.proof,
            "experiment_freeze": tag["freeze"],
            "publisher_sha256": sha(Path(__file__)),
        }
        original.save_book(
            engine,
            original.CASH,
            new,
            stats["left"],
            stats["right"],
            directory / "candidate",
            meta,
            absent,
        )
        candidate = original.verify_closed(directory / "candidate")
        assert (
            candidate["stats"]["fee_config"] == stats["fee_config"]
            and candidate["stats"]["start_equity"] == original.CASH
        )
        tag.update(
            scores=sha(OUT / "scores.json"), candidate=sha(directory / "candidate/receipt.json")
        )
    save(marker, tag)
    print(f"{scope} {arm} 原生账户已对账", flush=True)


def run(arm: str) -> None:
    logger.remove()
    freeze()
    for scope in original.SCOPES:
        scope_book(scope, arm)
        gc.collect()
    save(
        OUT / ("accounts_" + arm + ".json"),
        {s: sha(OUT / "accounts" / s / (arm + ".json")) for s in original.SCOPES},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["A2.0", "A2.4"])
    run(parser.parse_args().arm)
