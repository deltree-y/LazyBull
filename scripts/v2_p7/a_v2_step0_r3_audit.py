"""逐用途按实际模型行验证可用时间、缺失和衰减。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.v2_p7.a_v2_step0_r3_inputs import KEYS, frame_path, input_spec, parquet_atomic
from src.lazybull.v2.common.freshness import apply_event_freshness_decay


def field_families(columns: set[str]) -> dict[str, list[str]]:
    events, report = input_spec()
    finance = [field for field in report if field.startswith("zscore_")]
    cashflow = [
        field for field in finance if field.startswith(("zscore_ocf", "zscore_fcf", "zscore_capex"))
    ]
    families = {
        **events,
        "fundamental_freshness_days": sorted(set(finance) - set(cashflow)),
        "cashflow_freshness_days": cashflow,
    }
    return {
        age: [field for field in fields if field in columns] for age, fields in families.items()
    }


def audit_matrix(run: Path, path: Path, purpose: str) -> list[dict]:
    store = pq.ParquetFile(path)
    families = field_families(set(store.schema_arrow.names))
    value_columns = [field for fields in families.values() for field in fields]
    event_ages = list(input_spec()[0])
    counters = {
        age: dict(
            rows=0,
            consumed_cells=0,
            premature=0,
            valued_missing_age=0,
            omitted_known_cells=0,
            source_missing_cells=0,
            version_unproven_rows=0,
            value_differences=0,
        )
        for age in families
    }

    @lru_cache(maxsize=24)
    def read_day(day: str) -> pd.DataFrame:
        return pd.read_parquet(
            frame_path(run, day), columns=["ts_code", *families, *value_columns]
        ).set_index("ts_code")

    for batch in store.iter_batches(batch_size=65536, columns=KEYS + value_columns):
        matrix = batch.to_pandas()
        for day, rows in matrix.groupby("trade_date", sort=False):
            actual = rows.set_index("ts_code")
            day_source = read_day(day)
            visible = day_source.reindex(actual.index)
            expected, _ = apply_event_freshness_decay(visible.copy(), event_ages, 120.0)
            accumulate_audit(actual, visible, expected, families, counters)
    output = [{"purpose": purpose, "family": age, **row} for age, row in counters.items()]
    for row in output:
        if any(
            row[key]
            for key in (
                "premature",
                "valued_missing_age",
                "omitted_known_cells",
                "value_differences",
            )
        ):
            raise ValueError(f"{path} 实际矩阵可用时间、缺失或衰减与源不一致 {row}")
    return output


def accumulate_audit(
    actual: pd.DataFrame,
    visible: pd.DataFrame,
    expected: pd.DataFrame,
    families: dict[str, list[str]],
    counters: dict[str, dict[str, int]],
) -> None:
    for age, fields in families.items():
        raw, used = visible[fields], actual[fields]
        versions = visible[age]
        same = np.isclose(
            used.to_numpy(dtype=float),
            expected[fields].to_numpy(dtype=float),
            rtol=2e-7,
            atol=1e-12,
            equal_nan=True,
        )
        audit = counters[age]
        audit["rows"] += len(actual)
        audit["consumed_cells"] += len(actual) * len(fields)
        audit["premature"] += int(versions.le(0).sum())
        audit["valued_missing_age"] += int((used.notna().any(axis=1) & versions.isna()).sum())
        audit["omitted_known_cells"] += int((raw.notna() & used.isna()).sum().sum())
        audit["source_missing_cells"] += int(raw.loc[versions.notna()].isna().sum().sum())
        audit["version_unproven_rows"] += int(versions.isna().sum())
        audit["value_differences"] += int((~same).sum())


def audit_group(run: Path, group: str, oos: Path | None = None, target: Path | None = None) -> None:
    out = run / "groups" / group
    paths = {
        purpose: out / f"corrected_{purpose}.parquet"
        for purpose in ("fit", "early_stop", "calibration", "oos")
    }
    if oos is not None:
        paths["oos"] = oos
    rows = [
        row
        for purpose, path in paths.items()
        if path.is_file()
        for row in audit_matrix(run, path, purpose)
    ]
    destination = target if target is not None else out / "purpose_audit.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet_atomic(pd.DataFrame(rows).assign(group=group), destination)
