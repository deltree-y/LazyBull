"""按冻结模型列序核对训练、早停、校准及带标签折外矩阵中的公告值。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import ArrayLike

from scripts.v2_p7.a20_earnings_lookup import EarningsSources
from scripts.v2_p7.a20_earnings_source import (
    BASE,
    EX,
    FC,
    OUT,
    ROOT,
    YEAR,
    check_pin,
    read_json,
    sha,
    write_json,
)


def models() -> dict:
    groups = list(read_json(BASE / "input_inventory.json")["groups"])
    result = {}
    for g in [*groups, "yearend_2025"]:
        directory = YEAR / "fit" if g == "yearend_2025" else BASE / "models/maintenance" / g
        pin = read_json(directory / "receipt.json")
        for name in ("full/registry/v1_features.json", "full/registry/v1_metadata.json"):
            check_pin(directory / name, pin["files"][name])
        arm = pin["arms"]["full"]
        model_hash = check_pin(directory / "full" / arm["file"], arm["sha256"])
        columns = read_json(directory / "full/registry/v1_features.json")
        assert columns == arm["columns"]
        params = read_json(directory / "full/registry/v1_metadata.json")["train_params"]
        assert params["freshness_strategy"] == "state_keep_event_decay"
        result[g] = {
            "fields": [n for n in FC + EX if n in columns],
            "half_life": params["event_freshness_half_life_days"],
            "model_sha256": model_hash,
            "receipt_sha256": sha(directory / "receipt.json"),
        }
    return result


def compare(actual: ArrayLike, expected: ArrayLike) -> dict:
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    missing = np.isnan(a) & np.isnan(b)
    eq32 = a.astype("float32") == b.astype("float32")
    close = np.isclose(a, b, rtol=3e-6, atol=1e-7)
    return {
        "cells": len(a),
        "both_finite": int(both.sum()),
        "both_missing": int(missing.sum()),
        "missing_diff": int((np.isnan(a) != np.isnan(b)).sum()),
        "float32_diff": int((~eq32 & ~missing).sum()),
        "outside_tolerance": int((~close & ~missing).sum()),
    }


def add(counts: dict, field: str, new: dict) -> None:
    dest = counts.setdefault(field, {})
    for k, v in new.items():
        dest[k] = dest.get(k, 0) + v


def precision(
    actual: ArrayLike, reference: ArrayLike, original: ArrayLike, age: ArrayLike, half_life: float
) -> dict:
    a = np.asarray(actual, dtype="float32")
    b = np.asarray(reference, dtype="float32")
    different = np.isfinite(a) & np.isfinite(b) & (a != b)
    x, y = a[different], b[different]
    weight = np.exp(-np.log(2.0) * np.asarray(age)[different] / half_life)
    native = (np.asarray(original)[different] * weight).astype("float32")
    return {
        "rounding_cases": len(x),
        "one_float32_step": int((np.nextafter(y, x) == x).sum()),
        "exact_with_native_exponential": int((native == x).sum()),
    }


def audit() -> None:
    info, source = models(), EarningsSources()
    fixed = read_json(YEAR / "fit/receipt.json")
    records = []
    for item in read_json(BASE / "input_inventory.json")["matrices"]:
        group, purpose = item["group"], item["purpose"]
        m = info[group]
        receipt = BASE / "matrix_receipts/maintenance" / group / (purpose + ".json")
        binding, path = read_json(receipt), ROOT / item["path"]
        assert binding["input"]["source_sha256"] == item["sha256"]
        assert set(m["fields"]).isdisjoint(
            binding["day_columns"] + binding["previous_overlay_columns"]
        )
        assert [n for n in FC + EX if n in binding["full"]] == m["fields"]
        rec = {
            "group": group,
            "purpose": purpose,
            "matrix": check_pin(path, item["sha256"]),
            "a20_receipt": sha(receipt),
            "rows": binding["rows"],
            "comparisons": {},
            "precision": {},
        }
        if group == "tail":
            name = "audit/matrix_receipts/maintenance/tail/" + purpose + ".json"
            rec["yearend_receipt"] = check_pin(YEAR / "fit" / name, fixed["files"][name])
            new = read_json(YEAR / "fit" / name)
            assert all(
                new[k] == binding[k] for k in ("matrix_file_sha256", "keys_sha256", "full", "rows")
            )
            assert new["input"]["source_sha256"] == binding["input"]["source_sha256"]
            assert (
                m["fields"] == info["yearend_2025"]["fields"]
                and m["half_life"] == info["yearend_2025"]["half_life"]
            )
        seen = 0
        file = pq.ParquetFile(path)
        for batch in file.iter_batches(
            batch_size=180000, columns=["trade_date", "ts_code", *m["fields"]]
        ):
            actual = batch.to_pandas().rename(columns={"trade_date": "date"})
            ref = source.query(actual, m["half_life"])
            for n in m["fields"]:
                stats = compare(actual[n], ref[n])
                add(rec["comparisons"], n, stats)
                if stats["float32_diff"]:
                    diff = (
                        (actual[n].astype("float32") != ref[n].astype("float32"))
                        & actual[n].notna()
                        & ref[n].notna()
                    )
                    precise = source.query(actual.loc[diff], m["half_life"], details=True)
                    add(
                        rec["precision"],
                        n,
                        precision(
                            actual.loc[diff, n],
                            ref.loc[diff, n],
                            precise["raw_" + n],
                            precise[n.split("_")[0] + "_age"],
                            m["half_life"],
                        ),
                    )
            seen += len(actual)
        assert seen == binding["rows"] == int(item["matrix_rows"])
        records.append(rec)
    write_json(OUT / "matrix_audit.json", {"models": info, "matrices": records})


if __name__ == "__main__":
    audit()
