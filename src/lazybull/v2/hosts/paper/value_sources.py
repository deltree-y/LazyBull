"""A2.0 纸面模型输入的依赖摘要。公告只比较信号日可见记录。"""

from collections.abc import Iterator
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.lazybull.data.market_history import day_path, market_calendar
from src.lazybull.data.prelabel_history import _LISTING, _MOTHER
from src.lazybull.data.structured_sync import daily_identities
from src.lazybull.data.sw_store import digest, json_bytes
from src.lazybull.data.sw_views import resolve_view

_FAMILIES = ("income", "cashflow", "fina_indicator", "forecast", "express", "fund_portfolio")
_PACKAGE = Path(__file__).resolve().parents[3]


def recipe() -> str:
    """配方、依赖库版本改变时重新计算，不在同一进程内缓存代码身份。"""
    files = [
        p
        for area in ("features", "factors", "universe", "v2/sleeves")
        for p in (_PACKAGE / area).rglob("*.py")
    ]
    files.extend(
        _PACKAGE / name
        for name in (
            "data/market_history.py",
            "data/loader_announcement.py",
            "data/prelabel_history.py",
            "data/report_rc.py",
            "data/sw_views.py",
            "data/sw_transition.py",
            "v2/common/freshness.py",
            "v2/store/data_store.py",
            "v2/hosts/paper/value_sources.py",
            "v2/hosts/paper/value_cache.py",
        )
    )
    return digest(
        json_bytes(
            {
                "versions": [pd.__version__, pa.__version__, np.__version__],
                "files": {
                    p.relative_to(_PACKAGE).as_posix(): digest(p.read_bytes()) for p in files
                },
            }
        )
    )


def _optional(path: Path) -> str | None:
    try:
        return digest(path.read_bytes())
    except FileNotFoundError:
        return None


def market_pin(root: Path, day: str) -> str:
    """MACD 从首日开始；资金流和北向沿用各自的回看窗口。"""
    sessions = market_calendar(root)
    days = sessions[: sessions.index(day) + 1]
    # 资格只消费当日报价域的板块。后续新股加入股票表不能使已发布日期集体失效。
    codes = pd.read_parquet(day_path(root, "clean/daily", day), columns=["ts_code"]).ts_code
    stocks = pd.read_parquet(root / "clean/stock_basic.parquet", columns=["ts_code", "market"])
    market = stocks.set_index("ts_code").market.reindex(codes)
    pins = {"sessions": days, "stock": market.to_json(orient="split", force_ascii=False)}
    for name, window in (
        ("daily", days),
        ("adj_factor", days),
        ("moneyflow", days[-21:]),
        ("moneyflow_hsgt", days[-86:]),
    ):
        pins[name] = [_optional(day_path(root, f"raw/{name}", stamp)) for stamp in window]
    if pins["moneyflow_hsgt"][-1] is None:
        last = day_path(root, "raw/moneyflow_hsgt", day)
        after = min((p for p in last.parent.glob("????-??-??.parquet") if p > last), default=None)
        if after:
            pins["successor"] = [after.name, digest(after.read_bytes())]
    return digest(json_bytes(pins))


def _visible_rows(payload: bytes, family: str, day: str) -> str | None:
    """过滤后重编码，避免原文件分页、统计信息或后续追加改变历史摘要。"""
    table = pq.read_table(BytesIO(payload))
    date = "report_date" if family == "report_rc" else "ann_date"
    release = table[date]
    if family in ("income", "cashflow"):
        release = pa.compute.coalesce(table["f_ann_date"], release)
    mask = pa.compute.less(release, day)
    if family == "report_rc":
        start = (pd.Timestamp(day) - pd.Timedelta(days=365)).strftime("%Y%m%d")
        mask = pa.compute.and_(mask, pa.compute.greater_equal(release, start))
    visible = table.filter(mask).combine_chunks().replace_schema_metadata(None)
    if not len(visible):
        return None
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, visible.schema) as writer:
        writer.write_table(visible)
    return sha256(sink.getvalue()).hexdigest()


def _announcements(root: Path, day: str) -> Iterator[tuple[str, Path]]:
    raw = root / "raw"
    yield "stk_holdernumber", raw / "stk_holdernumber.parquet"
    for name in _FAMILIES:
        for path in sorted((raw / name).glob("*.parquet")):
            yield name, path
    for name in ("cashflow", "income"):
        for path in sorted((raw / name / "observed_revisions").glob("????????/*.parquet")):
            if path.parent.name.isdigit() and path.parent.name < day:
                yield name, path
    first = (pd.Timestamp(day) - pd.Timedelta(days=365)).strftime("%Y")
    for path in sorted((raw / "report_rc").glob("*.parquet")):
        if first <= path.stem[:4] <= day[:4]:
            yield "report_rc", path


def event_pin(root: Path, day: str, known: dict, records: dict) -> str:
    """完整文件摘要命中时复用该日已算的可见摘要；同大小修订也能识别。"""
    visible = {}
    for family, path in _announcements(root, day):
        key = path.relative_to(root).as_posix()
        payload = path.read_bytes()
        identity = digest(payload)
        prior = known.get(key)
        if prior and prior[0] == identity:
            value = prior[1]
        else:
            value = _visible_rows(payload, family, day)
        records[key] = [identity, value]
        if value:
            visible[key] = value
    return digest(json_bytes(visible))


def source_pin(root: Path, day: str, receipt: dict[str, Any], known: dict, records: dict) -> str:
    pins = daily_identities(root, day)
    if receipt["day"] != day or pins != receipt["daily_identities"]:
        raise ValueError(f"A2.0 {day} 当日资料回执损坏，拒绝复用模型输入")
    view = resolve_view(root, day)
    return digest(
        json_bytes(
            {
                "daily": pins,
                "industry": [view.visible_digest, view.ref],
                "market": market_pin(root, day),
                "events": event_pin(root, day, known, records),
            }
        )
    )


def has_historical_archive(root: Path, day: str) -> bool:
    """旧研究母表和挂牌原件继续逐次走原始验签路径。"""
    return (root / _MOTHER / f"{day}.json").exists() or (root / _LISTING / day).exists()
