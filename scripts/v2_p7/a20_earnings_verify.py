"""离线核对结构化来源、六列数值、去重报告与原榜，形成复核收据。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from scripts.v2_p7.a20_earnings_offline import PRODUCTS
from scripts.v2_p7.a20_earnings_source import (
    BASE,
    EX,
    FC,
    OUT,
    ROOT,
    SAMPLES,
    YEAR,
    check_pin,
    frozen,
    read_json,
    sha,
    source_jobs,
    write_json,
)


def check_api() -> None:
    rec = read_json(OUT / "api_receipt.json")
    parts = rec["parts"]
    assert [(i["api"], i["period"]) for i in parts] == source_jobs()
    for item in parts:
        where = OUT / "api" / item["api"] / item["period"]
        assert item == read_json(where.with_suffix(".json"))
        check_pin(where.with_suffix(".parquet"), item["sha256"])
        assert item["pages"][-1] == 0 and sum(item["pages"]) >= item["distinct"]


def check_numeric(parts: Iterable[dict], prefix: str = "") -> dict:
    total, rounding = Counter(), Counter()
    for part in parts:
        for n in FC + EX:
            if prefix + n in part["comparisons"]:
                total.update(part["comparisons"][prefix + n])
                rounding.update(part["precision"].get(n, {}))
    assert total["cells"] == total["both_finite"] + total["both_missing"]
    assert total["outside_tolerance"] == total["missing_diff"] == 0
    assert (
        total["float32_diff"]
        == rounding["one_float32_step"]
        == rounding["exact_with_native_exponential"]
    )
    return {**total, **rounding}


def check_episodes() -> None:
    data = read_json(OUT / "exposure.json")
    p = OUT / "carry_by_report.parquet"
    check_pin(p, data["reports_sha256"])
    check_pin(OUT / "field_coverage.csv", data["fields_sha256"])
    episodes = pd.read_parquet(p)
    assert not episodes.duplicated(["scope", "family", "ts_code", "period"]).any()
    for item in data["totals"]:
        scope, family = item["scope"], item["family"]
        assert sum(item["statuses"].values()) == item["finite"] <= item["population"]
        assert sum(item["all_states"].values()) == item["population"]
        assert item["population"] == data["bounds"][scope][item["tier"]]
        if item["tier"] == "ranked":
            rows = episodes.loc[episodes.scope.eq(scope) & episodes.family.eq(family)]
            assert rows.ranked_days.sum() == item["superseded"]
            assert (
                len(rows) == item["episodes"]["reports"]
                and rows.ts_code.nunique() == item["episodes"]["companies"]
            )


def check_ranks() -> dict:
    results = read_json(OUT / "sample_ranks.json")
    p = OUT / "sample_rank_pairs.parquet"
    check_pin(p, results["paired_sha256"])
    data = pd.read_parquet(p)
    expected = [*SAMPLES, SAMPLES[-1]]
    assert [s["date"] for s in results["samples"]] == expected
    for s in results["samples"]:
        day, group = s["date"], s["group"]
        base = (
            YEAR / "scores"
            if group == "yearend_2025"
            else BASE / "scores/maintenance/rolling" / group
        )
        check_pin(base / "full.parquet", s["score_file_sha256"])
        assert (
            s["reconstruction"]["rebuilt_qualification_sha256"]
            == s["reconstruction"]["signed_qualification_sha256"]
        )
        ranked = pd.read_parquet(base / "full.parquet", filters=[("trade_date", "=", day)])
        actual = data.loc[data.trade_date.eq(day) & data.model_group.eq(group)]
        assert len(actual) == len(ranked) == s["rows"]
        if ranked.empty:
            gate = read_json(base / "receipt.json")["unscorable_days"]["full"]
            assert s["quality_gate"] == gate[day]
            continue
        metrics = ["seed_42", "seed_61", "seed_82", "score", "rank"]
        original = actual[["trade_date", "ts_code", *[n + "_original" for n in metrics]]].rename(
            columns={n + "_original": n for n in metrics}
        )
        pd.testing.assert_frame_equal(
            original.reset_index(drop=True), ranked.reset_index(drop=True), check_exact=True
        )
        first, second = actual.rank_original.le(20), actual.rank_masked.le(20)
        assert set(actual.loc[first & ~second, "ts_code"]) == set(s["top20_out"])
        assert set(actual.loc[~first & second, "ts_code"]) == set(s["top20_in"])
    return {
        "scheduled": len(expected),
        "scored": sum(s["rows"] > 0 for s in results["samples"]),
        "reproduced_seed_scores": 3 * len(data),
        "quality_gate_verified": sum(s["rows"] == 0 for s in results["samples"]),
    }


def verify() -> None:
    frozen()
    check_api()
    audited = read_json(OUT / "matrix_audit.json")
    panel = read_json(OUT / "panel_receipt.json")
    assert audited["models"] == panel["models"]
    assert len(audited["matrices"]) == 59
    for n, rec in panel["years"].items():
        check_pin(OUT / "panel" / n, rec["sha256"])
        for col, item in rec["comparisons"].items():
            if not col.startswith("model_"):
                assert (
                    item["float32_diff"] == item["outside_tolerance"] == item["missing_diff"] == 0
                )
    fixed = panel["fixed_snapshots"]
    check_pin(OUT / "panel/yearend_2025.parquet", fixed["sha256"])
    assert fixed["comparisons"].keys() == set(audited["models"]["yearend_2025"]["fields"])
    assert all(
        v["cells"] == fixed["ranked"] and v["missing_diff"] == v["outside_tolerance"] == 0
        for v in fixed["comparisons"].values()
    )
    for n, h in read_json(OUT / "events_receipt.json")["files"].items():
        check_pin(OUT / n, h)
    units = read_json(OUT / "units.json")
    check_pin(OUT / "express_unit_comparison.parquet", units["comparison_sha256"])
    for n, h in units["income_sha256"].items():
        check_pin(ROOT / "data/raw/income" / n, h)
    assert units["raw_vs_api"]["left_only"] == sum(units["exact_raw_diff"].values()) == 0
    isolated = read_json(OUT / "structured_replay.json")
    assert isolated["network_during_computation"] == "blocked"
    assert set(isolated["exact_outputs"]) == set(PRODUCTS)
    for name, digest in isolated["exact_outputs"].items():
        check_pin(OUT / name, digest)
    check_pin(Path(__file__).with_name("a20_earnings_offline.py"), isolated["method_sha256"])
    check_episodes()
    receipts = (
        "freeze",
        "api_receipt",
        "events_receipt",
        "units",
        "matrix_audit",
        "panel_receipt",
        "exposure",
        "sample_ranks",
        "structured_replay",
    )
    code = [
        *sorted(Path(__file__).parent.glob("a20_earnings_*.py")),
        ROOT / "tests/test_v2_a20_earnings_audit.py",
    ]
    write_json(
        OUT / "verification.json",
        {
            "research_version": "A2.0",
            "date": "20261208",
            "api_quarters": len(source_jobs()),
            "training_matrix_cells": check_numeric(audited["matrices"]),
            "rolling_model_cells": check_numeric(panel["years"].values(), "model_"),
            "samples": check_ranks(),
            "source_receipts": {n: sha(OUT / (n + ".json")) for n in receipts},
            "code": {p.relative_to(ROOT).as_posix(): sha(p) for p in code},
            "report_sha256": sha(ROOT / "docs/reports/v2_a20_earnings_input_audit_20261208.md"),
        },
    )


if __name__ == "__main__":
    verify()
