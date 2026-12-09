"""冻结 A2.4 研究身份，并从原公告版本生成两列同量纲输入。"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.v2_p7.a20_earnings_events import VERSION, raw, versions
from scripts.v2_p7.a20_earnings_lookup import EventLookup, serial
from scripts.v2_p7.a20_earnings_source import BASE
from scripts.v2_p7.a20_earnings_source import OUT as AUDIT
from scripts.v2_p7.a20_earnings_source import R3, ROOT, YEAR, check_pin, read_json, sha

OUT = ROOT / "data/reports/v2_a24_express_units_20261208"
WORK = ROOT / "temp/a24_express_units_work_20261208"
PROTO = ROOT / "docs/experiments/v2_a24_express_units_20261208.md"
METHODS = BASE / "methods"
CHANGED = ("express_profit_yoy", "express_surprise")
LIMIT = 1e-6


def save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def pin_metrics_note() -> None:
    path = OUT / "metrics_note.json"
    document = ROOT / "docs/experiments/v2_a24_express_units_metrics_20261208.md"
    identity = sha(OUT / "freeze.json")
    if path.exists():
        note = read_json(path)
        assert note["freeze"] == identity and ROOT / note["path"] == document
        check_pin(document, note["sha256"])
        return
    if (OUT / "scores").exists() or (OUT / "accounts").exists():
        raise ValueError("已有日榜或账户，缺失的事前年化说明须从签名存档恢复")
    save(
        path,
        {
            "at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "freeze": identity,
            "path": document.relative_to(ROOT).as_posix(),
            "sha256": sha(document),
        },
    )


def freeze() -> dict:
    file = OUT / "freeze.json"
    if file.is_file():
        proof = read_json(file)
        for name, h in proof["sha256"].items():
            check_pin(ROOT / name, h)
        pin_metrics_note()
        return proof
    paths = (
        PROTO,
        ROOT / "docs/experiments/a_full_source_rebuild_structured_continuation_20261124.md",
        BASE / "delivery.json",
        BASE / "input_inventory.json",
        BASE / "matrix_source_check.json",
        BASE / "history_sources.json",
        BASE / "history_source_files.json",
        YEAR / "fit/plan.json",
        YEAR / "fit/receipt.json",
        YEAR / "scores/receipt.json",
        YEAR / "accounts/receipt.json",
        R3 / "inputs/identity.json",
        AUDIT / "verification.json",
        AUDIT / "events_receipt.json",
        AUDIT / "units.json",
        AUDIT / "structured_replay.json",
    )
    proof = {
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "candidate": "A2.4",
        "control": "A2.0",
        "capital": 1000000,
        "seeds": [42, 61, 82],
        "columns": list(CHANGED),
        "half_life": 120,
        "prior_abs_gt": LIMIT,
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    }
    save(file, proof)
    pin_metrics_note()
    return proof


def enter_methods() -> None:
    sys.dont_write_bytecode = True
    if str(METHODS) not in sys.path:
        sys.path.insert(0, str(METHODS))


def growth(current: pd.Series, prior: pd.Series) -> pd.Series:
    base = prior.where(np.isfinite(prior) & prior.abs().gt(LIMIT))
    change = (current.where(np.isfinite(current)) - base) / base.abs() * 100
    return change.where(np.isfinite(change))


def build_events() -> None:
    freeze()
    legacy_file = AUDIT / "express_versions.parquet"
    check_pin(legacy_file, read_json(AUDIT / "events_receipt.json")["files"][legacy_file.name])
    old = pd.read_parquet(legacy_file)
    amounts = ["n_income", "yoy_net_profit"]
    source = raw("express", amounts)
    source[amounts] = source[amounts].apply(pd.to_numeric, errors="raise").astype("float64")
    records, _ = versions(source, amounts)
    out = old.merge(
        records[VERSION + ["n_income", "yoy_net_profit"]],
        on=VERSION,
        how="outer",
        suffixes=("_original", ""),
        validate="one_to_one",
        indicator=True,
    )
    assert out._merge.eq("both").all()
    pd.testing.assert_series_equal(
        out.yoy_net_profit_original, out.yoy_net_profit, check_names=False, check_exact=True
    )
    checked = AUDIT / "express_unit_comparison.parquet"
    check_pin(checked, read_json(AUDIT / "units.json")["comparison_sha256"])
    evidence = pd.read_parquet(checked, columns=[*VERSION, "implied_growth_pct"]).set_index(VERSION)
    out["unit_growth"] = growth(out.n_income, out.yoy_net_profit)
    out["unit_surprise"] = out.unit_growth - out.forecast_mid
    np.testing.assert_allclose(
        out.set_index(VERSION).unit_growth,
        evidence.implied_growth_pct.reindex(out.set_index(VERSION).index),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    p = OUT / "events.parquet"
    out[
        [
            *VERSION,
            "n_income",
            "yoy_net_profit",
            "forecast_mid",
            "forecast_mid_pub",
            *CHANGED,
            "unit_growth",
            "unit_surprise",
        ]
    ].sort_values(VERSION).to_parquet(p, index=False, compression="zstd")
    save(
        OUT / "events.json",
        {
            "freeze": sha(OUT / "freeze.json"),
            "sha256": sha(p),
            "raw": sha(R3 / "inputs/identity.json"),
            "versions": len(out),
            "old_valid": {c: int(out[c].count()) for c in CHANGED},
            "new_valid": {c: int(out[c].count()) for c in ("unit_growth", "unit_surprise")},
            "negative_base": int(out.yoy_net_profit.lt(-LIMIT).sum()),
            "near_zero": int(out.yoy_net_profit.abs().le(LIMIT).sum()),
            "source_missing": int((out.n_income.isna() | out.yoy_net_profit.isna()).sum()),
        },
    )


class Values:
    def __init__(self) -> None:
        path = OUT / "events.parquet"
        check_pin(path, read_json(OUT / "events.json")["sha256"])
        cal = ROOT / "data/clean/trade_cal.parquet"
        check_pin(cal, read_json(R3 / "inputs/identity.json")["calendar_sha256"])
        dates = pd.read_parquet(cal)
        calendar = np.sort(dates.loc[dates.is_open.astype(int).eq(1)].cal_date.astype(int).unique())
        self.events = EventLookup(
            pd.read_parquet(path), calendar, [*CHANGED, "unit_growth", "unit_surprise"]
        )

    def at(self, keys: pd.DataFrame, *, decayed: bool) -> pd.DataFrame:
        days = keys.trade_date.to_numpy(dtype="int32")
        pos = self.events.positions(keys.ts_code, days)
        pub = self.events.take(pos, "pub")
        age = serial(days) - serial(pub)
        weight = np.exp(-np.log(2.0) * age / 120.0) if decayed else 1.0
        values = {
            n: self.events.take(pos, n) * weight for n in (*CHANGED, "unit_growth", "unit_surprise")
        }
        return pd.DataFrame(values, index=keys.index)


def replace_inputs(
    frame: pd.DataFrame, columns: list[str], source: Values, *, decayed: bool
) -> dict:
    """原地仅赋值原模型所用的两列，先逐元素对齐旧值，保留原浮点精度。"""
    values = source.at(frame, decayed=decayed)
    changed = {}
    for col, new in zip(CHANGED, ("unit_growth", "unit_surprise"), strict=True):
        if col not in columns:
            continue
        dtype = frame[col].dtype
        precision = dtype if isinstance(dtype, np.dtype) and dtype.kind == "f" else np.float64
        before = pd.to_numeric(frame[col], errors="raise").to_numpy(
            dtype=precision, na_value=np.nan
        )
        old = values[col].to_numpy(dtype=before.dtype)
        np.testing.assert_array_equal(before, old, err_msg=col)
        after = values[new].to_numpy(dtype=before.dtype)
        finite_old, finite_new = np.isfinite(before), np.isfinite(after)
        changed[col] = {
            "old_finite": int(finite_old.sum()),
            "new_finite": int(finite_new.sum()),
            "new_missing": int((finite_old & ~finite_new).sum()),
            "new_observed": int((~finite_old & finite_new).sum()),
            "changed": int((~((before == after) | (~finite_old & ~finite_new))).sum()),
        }
        frame[col] = after
    return changed


if __name__ == "__main__":
    build_events()
