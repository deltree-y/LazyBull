"""A2.5 的资格、同分规则与事前研究身份。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a24_inputs import BASE, OUT as A24, ROOT, YEAR, check_pin, read_json, save, sha

OUT = ROOT / "data/reports/v2_a25_confirmed_finance_20261208"
WORK = ROOT / "temp/a25_confirmed_finance_work_20261208"
PROTOCOL = ROOT / "docs/experiments/v2_a25_confirmed_finance_20261208.md"
SCORES = ["seed_42", "seed_61", "seed_82", "score"]


def freeze() -> dict:
    receipt = OUT / "freeze.json"
    if receipt.is_file():
        prior = read_json(receipt)
        for name, digest in prior["sha256"].items():
            check_pin(ROOT / name, digest)
        return prior
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("A2.5 输出目录已有产物，须恢复原冻结回执")
    paths = [
        PROTOCOL,
        BASE / "delivery.json",
        BASE / "input_inventory.json",
        BASE / "history_sources.json",
        BASE / "history_source_files.json",
        YEAR / "fit/receipt.json",
        YEAR / "scores/receipt.json",
        YEAR / "accounts/receipt.json",
        A24 / "score_inputs.json",
        A24 / "days.json",
        ROOT / "data/reports/v2_a20_pool_layers_20261208/verification.json",
        ROOT / "scripts/v2_p7/a24_metrics.py",
        ROOT / "scripts/v2_p7/a20_size_concentration_run.py",
    ]
    result = {
        "at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "control": "A2.0",
        "candidate": "A2.5",
        "capital": 1000000,
        "sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
    }
    save(receipt, result)
    return result


def qualify(frame: pd.DataFrame) -> pd.Series:
    state = frame.finance_state
    if state.isna().any() or not state.isin(["financial", "non_financial", "unresolved"]).all():
        raise ValueError("金融资格出现未知状态")
    if frame.other_eligible.isna().any() or frame.eligible.isna().any():
        raise ValueError("资格布尔值缺失")
    original = frame.other_eligible & state.eq("non_financial")
    if not original.eq(frame.eligible).all():
        raise ValueError("原始金融门与 A2.0 资格不符")
    return original | (frame.other_eligible & state.eq("financial"))


def preserve_ties(expanded: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    if expanded.ts_code.duplicated().any() or original.ts_code.duplicated().any():
        raise ValueError("日榜证券重复")
    previous = original.set_index("ts_code")
    common = expanded.set_index("ts_code").reindex(previous.index)
    pd.testing.assert_frame_equal(common[SCORES], previous[SCORES], check_exact=True)
    ordered = expanded.assign(previous=expanded.ts_code.map(previous["rank"])).sort_values(
        ["score", "previous", "ts_code"], ascending=[False, True, True], kind="stable"
    )
    return (
        ordered.drop(columns="previous")
        .reset_index(drop=True)
        .assign(rank=np.arange(1, len(ordered) + 1))
    )


def qualified_path(day: str) -> Path:
    return OUT / "qualification" / day[:4] / (day + ".parquet")


def frame_path(day: str) -> Path:
    return WORK / "frames" / day[:6] / (day + ".parquet")


if __name__ == "__main__":
    print(freeze()["at"])
