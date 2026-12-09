"""复用 A2.0 已验签的历史无标签母表与挂牌原始分页。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

_SOURCE = Path("reports/p7_a_full_source_rebuild_20261124/a_rebuild_v1")
_MOTHER = _SOURCE / "baseline_recovery/v2_panel/p7_a_step0_20261206_r1/inference"
_LISTING = _SOURCE / "runs/fold0_execution_002_checkpoint_32befc69f8e1/listing_source_evidence"


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"A2.0 历史原件摘要变化 {path}")


def historical_rows(
    root: Path, day: str, train: Path, missing: pd.Index, columns: list[str]
) -> pd.DataFrame | None:
    """只补入原档已独立核对的列，原样保留证券键与模型原值的存储精度。"""
    folder = root / _MOTHER
    note = folder / f"{day}.json"
    if not note.is_file():
        return None
    pin = json.loads(note.read_bytes())
    if pin["original_source"] != train.relative_to(root).as_posix():
        raise ValueError(f"A2.0 {day} 历史无标签母表绑定了其他基础分区")
    _verify(train, pin["original_source_sha256"])
    archive = note.with_suffix(".parquet")
    _verify(archive, pin["sha256"])
    verified = [c for c in columns if c in pin["verified_columns"]]
    rows = pd.read_parquet(archive, columns=["trade_date", "ts_code", *verified])
    if len(rows) != pin["mother"] or not rows.trade_date.eq(day).all() or not rows.ts_code.is_unique:
        raise ValueError(f"A2.0 {day} 历史无标签母表的日期、行数或证券键有误")
    return rows.set_index("ts_code").reindex(missing)[verified]


def historic_names(root: Path, day: str, warnings: pd.Series) -> pd.Series:
    """历史有正式挂牌分页时校验所有原页；新日按当日风险警示名单。"""
    note = root / _LISTING / day / "receipt.json"
    if not note.is_file():
        return warnings
    pin = json.loads(note.read_bytes())
    if pin["date"] != day or not pin["pages"] or pin["pages"][-1]["rows"] != 0:
        raise ValueError(f"A2.0 {day} 挂牌名单未读到分页尾部")
    names = {}
    for page in pin["pages"]:
        path = note.with_name(page["file"])
        _verify(path, page["sha256"])
        rows = json.loads(path.read_bytes())["items"]
        if len(rows) != page["rows"]:
            raise ValueError(f"A2.0 {day} 挂牌原页行数有误 {path}")
        names.update({f"{code[3:]}.{code[:2].upper()}": name for code, _, name in rows})
    if len(names) != pin["unique_rows"]:
        raise ValueError(f"A2.0 {day} 挂牌名单证券数有误")
    return warnings.combine_first(pd.Series(names, dtype="str"))
