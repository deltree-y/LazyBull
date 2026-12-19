"""LCD 按已发布账户日读取申万投影。"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.lazybull.data.sw_store import STORE
from src.lazybull.data.sw_views import (
    day_path_for_receipt,
    industry_receipt,
    pinned_display,
    verify_projection,
)


def read_projection(root: Path, reader: Any, day: str) -> pd.DataFrame | None:
    if reader is None:
        return pinned_display(root, day)
    day = day.replace("-", "")
    try:
        data = reader.read_json(day_path_for_receipt(day))
    except FileNotFoundError:
        try:
            reader.read_json(f"{STORE}/base.json")
        except FileNotFoundError:
            return None
        raise FileNotFoundError(f"远端已接管申万，缺 {day} 的展示回执") from None
    receipt = industry_receipt(data, day)
    if receipt is None:
        return None
    display = receipt["display_ref"]["path"]
    expected = f"features/value_daily_ready/sw/{day}/{receipt['visible_digest']}.parquet"
    if (
        display != expected
        or len(receipt["visible_digest"]) != 64
        or any(ch not in "0123456789abcdef" for ch in receipt["visible_digest"])
    ):
        raise ValueError(f"远端申万展示路径无效 {day}")
    return verify_projection(reader._read_file(display), receipt, day)


def names_by_level(frame: pd.DataFrame) -> dict[str, tuple[str, str, str]]:
    names = frame[["ts_code", "l1_name", "l2_name", "l3_name"]].fillna("")
    return {code: (l1, l2, l3) for code, l1, l2, l3 in names.itertuples(index=False, name=None)}
