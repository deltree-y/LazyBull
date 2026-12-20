"""持久化纸面 A2.0 合格截面。每日评分、质量门和交易状态不进入缓存。"""

import json
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from loguru import logger

from src.lazybull.data.sw_store import atomic_write, digest, json_bytes
from src.lazybull.v2.store.data_store import PanelDataStore
from src.lazybull.v2.store.write_lock import _WriteLock

from .value_sources import has_historical_archive, recipe, source_pin

logger = logger.bind(module="paper_value_cache")


def _read_note(path: Path, key: str) -> dict:
    try:
        note = json.loads(path.read_bytes())
        data = note["data"]
        if digest(json_bytes(data)) != note["sha256"]:
            raise ValueError("索引校验失败")
        if data["key"] == key:
            return data
    except FileNotFoundError:
        return {}
    except (ValueError, OSError, KeyError, TypeError) as exc:
        logger.warning("忽略不可用的 A2.0 输入缓存索引 {} {}", path, type(exc).__name__)
    return {}


def _read_frame(path: Path, note: dict, day: str, columns: list[str]) -> pd.DataFrame | None:
    try:
        payload = path.read_bytes()
        if digest(payload) != note["sha256"]:
            raise ValueError("输入文件摘要不符")
        frame = pd.read_parquet(BytesIO(payload))
        if (
            len(frame) != note["rows"]
            or not {"ts_code", "trade_date", *columns}.issubset(frame)
            or not frame.trade_date.eq(day).all()
            or frame.ts_code.isna().any()
            or not frame.ts_code.is_unique
        ):
            raise ValueError("行域或列集不符")
        return frame
    except (ValueError, OSError, KeyError, TypeError) as exc:
        logger.warning("A2.0 {} 输入缓存不可用，重新装配 {}", day, type(exc).__name__)
        return None


def _publish(path: Path, frame: pd.DataFrame, note: dict) -> None:
    try:
        payload = frame.to_parquet(index=False)
        note.update(sha256=digest(payload), rows=len(frame))
        atomic_write(path, payload)
        atomic_write(
            path.with_suffix(".json"),
            json_bytes(
                {
                    "data": note,
                    "sha256": digest(json_bytes(note)),
                }
            ),
        )
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("A2.0 输入缓存发布失败 {} {}", path, type(exc).__name__)


def paper_inputs(store: PanelDataStore, day: str, model: Any) -> pd.DataFrame:
    """在日更写锁内核验依赖；冷启动继续走与训练共用的完整装配。"""
    root = store.root
    ready = root / "features/value_daily_ready" / f"{day}.json"
    if not ready.is_file() or has_historical_archive(root, day):
        return store.load_value_inputs(day, model.input_columns)
    start = perf_counter()
    columns = list(model.input_columns)
    key = digest(
        json_bytes(
            {
                "day": day,
                "columns": columns,
                "model": model.model_sha256,
                "recipe": recipe(),
            }
        )
    )
    path = root / "features/a20_inputs" / f"{day}.parquet"
    with _WriteLock(ready.parent / ".write.lock"):
        receipt = json.loads(ready.read_bytes())
        prior = _read_note(path.with_suffix(".json"), key)
        events: dict = {}
        source = source_pin(root, day, receipt, prior.get("events", {}), events)
        if prior.get("source") == source:
            cached = _read_frame(path, prior, day, columns)
            if cached is not None:
                logger.info(
                    "A2.0 {} 命中模型输入缓存，核验耗时 {:.2f} 秒", day, perf_counter() - start
                )
                return cached
        # 日更可能改变财报观察代，不能沿用前一批次构建器的内存快照。
        frame = PanelDataStore(root).load_value_inputs(day, columns)
        if source != source_pin(root, day, receipt, events, {}):
            raise ValueError(f"A2.0 {day} 装配期间输入发生变化，拒绝发布")
        _publish(path, frame, {"key": key, "source": source, "events": events})
        logger.info("A2.0 {} 重新装配模型输入，耗时 {:.2f} 秒", day, perf_counter() - start)
        return frame
