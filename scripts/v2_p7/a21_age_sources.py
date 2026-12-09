"""A2.1 的已登记输入、财报版本与冻结 A2.0 资格。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_step0_r3_events import choose_revisions, load_raw, with_availability
from scripts.v2_p7.a_v2_step0_r3_finance import FUNDAMENTAL, sparse_fields

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/reports/v2_a_industry_macd_clock_20261207"
YEAR = ROOT / "data/reports/v2_a20_yearend_refit_20261208"
OUT = ROOT / "data/reports/v2_a21_inv_turn_age_20261208"
METHODS = BASE / "methods"
if str(METHODS) not in sys.path:
    sys.path.insert(0, str(METHODS))

from industry import IndustrySources, partition
from labels import LabelSources, economic_labels
from src.lazybull.factors.hierarchical_industry_neutralization import hierarchical_zscore
from src.lazybull.features.neutralization import apply_size_neutralization

FIRST, MAIN_END, END = "20181126", "20251212", "20261029"
KEYS = ["trade_date", "ts_code"]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_pin(path: Path, expected: str) -> str:
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"已登记文件字节不符 {path}: {actual} != {expected}")
    return actual


def frozen() -> dict:
    receipt = read_json(OUT / "freeze.json")
    for key, value in receipt["sha256"].items():
        # 袖版本索引会继续登记研究。用冻结时同字节的快照核验当时的版本定义。
        path = OUT / "versions_at_freeze.md" if key == "docs/guide/research_sleeve_versions.md" else ROOT / key
        check_pin(path, value)
    return receipt


def qualification() -> tuple[dict[str, pd.Series], dict]:
    coverage = BASE / "coverage"
    counts = pd.read_csv(coverage / "rank_and_no_rank_daily.csv", dtype={"trade_date": str})
    counts = counts.query("clock == 'maintenance' and purpose == 'rolling' and arm == 'full'")
    unseen = pd.read_parquet(coverage / "qualified_unranked_stock_days.parquet")
    unseen = unseen.loc[unseen.clock.eq("maintenance") & unseen.purpose.str.endswith("/full")]
    data, pins = {}, {}
    for segment, group in counts.groupby("segment"):
        folder = BASE / "scores/maintenance/rolling" / segment
        pin = read_json(folder / "receipt.json")
        path = folder / "full.parquet"
        pins[str(path.relative_to(ROOT))] = check_pin(path, pin["files"][path.name])
        check_pin(BASE / "models/maintenance" / pin["group"] / "receipt.json", pin["models_sha256"])
        ranks = pd.read_parquet(path, columns=[*KEYS, "rank"])
        omitted = unseen.loc[unseen.purpose.eq(f"rolling/{segment}/full"), KEYS].assign(rank=np.nan)
        all_rows = pd.concat([ranks, omitted], ignore_index=True)
        if all_rows.duplicated(KEYS).any() or set(pin["dates"]) != set(group.trade_date):
            raise ValueError(f"{segment} 排名有重复键或日期与资格母表不符")
        for day, part in all_rows.groupby("trade_date"):
            if day in data:
                raise ValueError(f"评分段重叠 {day}")
            data[day] = part.set_index("ts_code")["rank"].sort_index().astype("Int32")
        for row in group.itertuples():
            rank = data[row.trade_date]
            if len(rank) != row.eligible_rows or rank.count() != row.scored_rows:
                raise ValueError(f"逐日资格分母不符 {row.trade_date}")
            if sorted(rank.dropna()) != list(range(1, row.scored_rows + 1)):
                raise ValueError(f"排序名次不连续 {row.trade_date}")
    folder = YEAR / "scores"
    pin = read_json(folder / "receipt.json")
    check_pin(YEAR / "fit/receipt.json", pin["models_sha256"])
    path = folder / "full.parquet"
    pins[str(path.relative_to(ROOT))] = check_pin(path, pin["files"][path.name])
    fixed = pd.read_parquet(path, columns=KEYS)
    omitted = unseen.loc[unseen.purpose.eq("fixed/2026/full"), KEYS]
    fixed = pd.concat([fixed, omitted], ignore_index=True)
    if fixed.duplicated(KEYS).any() or set(fixed.trade_date) != set(pin["dates"]):
        raise ValueError("A2.0 年底重训固定评分分母日期或证券键异常")
    for day, part in fixed.groupby("trade_date"):
        if set(part.ts_code) != set(data[day].index):
            raise ValueError(f"年底重训 A2.0 资格证券不同 {day}")
    return data, {"scores": pins, "fixed_2026_verified_days": len(pin["dates"])}


def finance_states(calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    source = [c for c in FUNDAMENTAL if c != "cf_sales"] + ["q_ocf_to_sales"]
    raw, pins = load_raw("fina_indicator", ["ts_code", "ann_date", "end_date", "update_flag", *source])
    expected = read_json(BASE / "history_sources.json")["finance"]
    if pins != {k: v for k, v in expected.items() if k.startswith("raw/fina_indicator/")}:
        raise ValueError("本地财务指标分区与 A2.0 封存版本不符")
    revised = choose_revisions(raw, source, "ann_date")
    visible = with_availability(revised, "ann_date", calendar)
    state = sparse_fields(visible, ["inv_turn"]).by_day
    return state, {"files": pins, "raw_rows": len(raw), "revision_keys": len(revised),
                   "effective_rows": len(visible), "ambiguous_rows": int(revised._ambiguity.sum())}


def check_sample(day: str, frame: pd.DataFrame, industry: pd.DataFrame, size: pd.Series,
                 tradable: pd.Series) -> dict:
    sample = BASE / f"sample_finance_{day}.parquet"
    stored = pd.read_parquet(sample).query("clock == 'maintenance'").set_index("ts_code")
    mother = pd.DataFrame({"inv_turn": frame.inv_turn, "tradable": tradable,
                           "log_total_mv": np.log1p(size.where(size.ge(0)))}, index=tradable.index)
    mother = mother.join(industry[["sw_industry_code", "sw_l1_code"]])
    score = hierarchical_zscore(mother, ["inv_turn"], "sw_industry_code", "sw_l1_code", "__missing_l1__")
    rebuilt = apply_size_neutralization(score).reindex(stored.index)
    if set(stored.index) != set(mother.index):
        raise ValueError(f"A2.0 财务核验母体不一致 {day}")
    rebuilt["inv_turn"] = frame.inv_turn.reindex(stored.index)
    result = {}
    for name in ("inv_turn", "zscore_inv_turn", "zscore_inv_turn_sz"):
        np.testing.assert_allclose(rebuilt[name], stored[name], atol=1e-9, rtol=1e-10, equal_nan=True)
        result[name] = int(stored[name].notna().sum())
    return {"day": day, "rows": len(stored), "valid": result, "sha256": sha(sample)}
