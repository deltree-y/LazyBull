"""将 A2.0 和开放金融参选的 A2.5 日榜送入同一原生撮合。"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a24_accounts import Boards, new_boards, original, run_book
from scripts.v2_p7.a24_score_inputs import source_model
from scripts.v2_p7.a25_financial_universe import (
    OUT,
    ROOT,
    check_pin,
    freeze,
    qualified_path,
    read_json,
    save,
    sha,
)


def candidate_boards(scope: str, reference: Boards) -> Boards:
    result = new_boards()
    for route, digest in read_json(OUT / "scores.json").items():
        if not (route.startswith("rolling/") if scope == "rolling" else route == f"fixed/{scope}"):
            continue
        directory = OUT / "scores" / route
        check_pin(directory / "receipt.json", digest)
        rec = read_json(directory / "receipt.json")
        model = rec["models_sha256"]
        check_pin(source_model(rec["group"]) / "receipt.json", model)
        path = directory / "full.parquet"
        h = check_pin(path, rec["files"][path.name])
        ranked = pd.read_parquet(path, columns=["trade_date", "ts_code", "rank", "score"])
        grouped = dict(tuple(ranked.groupby("trade_date", sort=False)))
        missing = rec["unscorable_days"]["full"]
        assert set(grouped).isdisjoint(missing) and set(grouped) | set(missing) == set(rec["dates"])
        stamp = {
            "clock": "maintenance",
            "group": rec["group"],
            "asof": rec["asof"],
            "score_sha256": h,
            "score_receipt_sha256": digest,
            "models_sha256": model,
        }
        rows, routes = {}, {}
        for day in rec["dates"]:
            ref, src = reference.routes[day], rec["day_sources"][day]
            assert all(stamp[k] == ref[k] for k in ("clock", "group", "asof", "models_sha256"))
            assert ref["qualification_sha256"] == src["original_qualification"]
            qual = qualified_path(day)
            check_pin(qual, src["qualification"])
            table = pd.read_parquet(qual, columns=["ts_code", "eligible", "finance_state"])
            allowed = table.loc[table.eligible]
            assert len(allowed) == src["eligible_rows"] and allowed.ts_code.is_unique
            assert allowed.finance_state.isin(["non_financial", "financial"]).all()
            if reference[day]:
                assert {s for s, _ in reference[day]} == set(
                    allowed.loc[allowed.finance_state.eq("non_financial"), "ts_code"]
                )
            routes[day] = {
                **stamp,
                "qualification_sha256": src["qualification"],
                "unscorable_reason": missing.get(day),
            }
            rows[day] = []
            if day in grouped:
                daily = grouped[day]
                assert daily.ts_code.is_unique and daily.score.is_monotonic_decreasing
                assert set(daily.ts_code) == set(allowed.ts_code)
                np.testing.assert_array_equal(daily["rank"], np.arange(1, len(daily) + 1))
                rows[day] = list(zip(daily.ts_code, daily.score.astype(float), strict=True))
        proof = {
            **stamp,
            "path": path.relative_to(ROOT).as_posix(),
            "dates": len(rows),
            "unscorable_days": missing,
            "rows": len(ranked),
            "qualification_verified": True,
        }
        result.extend(Boards(rows, routes, {route: proof}))
    assert list(result.rows) == list(reference.rows)
    return result


def scope_book(scope: str, arm: str) -> None:
    directory = OUT / "accounts" / scope
    marker = directory / (arm + ".json")
    parent = original.baseline(scope)
    identity = sha(OUT / "freeze.json")
    if marker.exists():
        rec = read_json(marker)
        check_pin(parent / "receipt.json", rec["control"])
        assert rec["freeze"] == identity
        if arm == "A2.5":
            check_pin(directory / "candidate/receipt.json", rec["candidate"])
            check_pin(OUT / "scores.json", rec["scores"])
            original.verify_closed(directory / "candidate")
        return
    parent, receipt, boards, market = original.sources(scope)
    stats = receipt["stats"]
    stamp = {
        "scope": scope,
        "freeze": identity,
        "control": sha(parent / "receipt.json"),
        "market": receipt["input"]["source_identity"],
        "controls_source": parent.relative_to(ROOT).as_posix(),
    }
    if arm == "A2.0":
        engine, absent = run_book(market, boards)
        stamp["identical_tables"] = original.compare_original(engine, absent, parent, stats)
    else:
        assert read_json(directory / "A2.0.json")["control"] == stamp["control"]
        expanded = candidate_boards(scope, boards)
        engine, absent = run_book(market, expanded)
        meta = {
            **receipt["input"],
            "arm": arm,
            "control": "A2.0",
            "score_boards": expanded.proof,
            "experiment_freeze": identity,
            "publisher_sha256": sha(Path(__file__)),
        }
        original.save_book(
            engine,
            original.CASH,
            expanded,
            stats["left"],
            stats["right"],
            directory / "candidate",
            meta,
            absent,
        )
        check = original.verify_closed(directory / "candidate")
        assert check["stats"]["fee_config"] == stats["fee_config"]
        assert check["stats"]["start_equity"] == original.CASH
        stamp.update(
            scores=sha(OUT / "scores.json"), candidate=sha(directory / "candidate/receipt.json")
        )
    save(marker, stamp)
    print(f"{scope} {arm} 原生现金账验证完毕", flush=True)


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
    parser.add_argument("arm", choices=["A2.0", "A2.5"])
    run(parser.parse_args().arm)
