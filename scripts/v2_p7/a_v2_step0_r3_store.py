"""研究折内缓存冷区的重复校验读取，保持原校验器与输入字节。"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from os import getpid
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import file_sha, read_json, write_json
from src.lazybull.v2.store import label_refresh
from src.lazybull.v2.train import data_adapter


def physical_token(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ino


def cached_label_consumer(store: Any, cache: Path, panel_digest: Any) -> Any:
    """跨滚动窗复用原就绪核查，重新读入原三标签文件并核对散列。"""
    original = data_adapter.validate_label_day_readiness_and_collect
    label_names = label_refresh._LABEL_NAMES
    cache.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=4)
    def panel_files(period: str) -> dict[str, str]:
        files = {}
        for group in label_refresh.PANEL_GROUPS:
            rel, path = label_refresh._panel_partition_path(store, period, group)
            files[rel] = panel_digest(path)
        return files

    def consume(source: Any, day: str, **kwargs: Any) -> tuple[dict, dict]:
        if source is not store or not kwargs.get("consumer"):
            return original(source, day, **kwargs)
        receipt = cache / f"{day}.json"
        paths = {name: label_refresh._label_path(store, name, day) for name in label_names}
        panel = panel_files(day)
        if not receipt.is_file():
            ready, frames = original(source, day, **kwargs)
            temporary = receipt.with_name(f"{day}_{getpid()}.building")
            write_json(
                temporary,
                {"ready": ready, "panel": panel, "input_watermark": kwargs.get("input_watermark")},
            )
            temporary.replace(receipt)
            return ready, frames
        saved = read_json(receipt)
        if saved["panel"] != panel or saved["input_watermark"] != kwargs.get("input_watermark"):
            raise ValueError(f"{day} 滚动窗就绪证据的 panel 或标签水位变化")
        ready = saved["ready"]
        frames = {}
        for name, path in paths.items():
            token = label_refresh._begin_store_read(store, path)
            if panel_digest(path) != ready["output_fingerprints"][name]:
                raise ValueError(f"{day} {name} 封存标签散列变化")
            table = pd.read_parquet(path)
            table["trade_date"] = table["trade_date"].astype(str)
            label_refresh._finish_store_read(store, token)
            frames[name] = table
        return ready, frames

    return consume


@contextmanager
def stable_panel_reads(store: Any, ready_store: Path | None = None) -> Iterator[None]:
    """同一归档月的原始键与散列只读取一次，每次使用确认物理身份。"""
    manifest = store.root / "features/manifest.json"
    frozen = file_sha(manifest)
    snapshot = store.manifest.snapshot()
    validator = label_refresh._validate_panel_groups
    load = pd.read_parquet
    digest = label_refresh.sha256_16_of_file

    @lru_cache(maxsize=24)
    def cold_keys(path: Path, _token: tuple[int, int, int]) -> pd.DataFrame:
        return load(path, columns=["trade_date", "ts_code"])

    @lru_cache(maxsize=None)
    def cold_digest(path: Path, _token: tuple[int, int, int]) -> str:
        return digest(path)

    def keys(path: Path, *args: Any, **kwargs: Any) -> pd.DataFrame:
        physical = Path(path)
        if (
            physical.parent.parent == store.archive_dir
            and not args
            and kwargs == {"columns": ["trade_date", "ts_code"]}
        ):
            return cold_keys(physical, physical_token(physical))
        return load(path, *args, **kwargs)

    def hash_partition(path: Path) -> str:
        physical = Path(path)
        if physical.parent.parent == store.archive_dir:
            return cold_digest(physical, physical_token(physical))
        return digest(physical)

    def validate(*args: Any, **kwargs: Any) -> Any:
        with (
            patch.object(pd, "read_parquet", keys),
            patch.object(label_refresh, "sha256_16_of_file", hash_partition),
        ):
            return validator(*args, **kwargs)

    ready = data_adapter.validate_label_day_readiness_and_collect
    if ready_store is not None:
        calendar = data_adapter.resolve_trading_dates(store.root)
        signature = file_sha(Path(label_refresh.__file__))
        calendar_sha = sha256("\n".join(calendar).encode()).hexdigest()
        ready = cached_label_consumer(
            store,
            ready_store / f"{frozen[:16]}_{signature[:8]}_{calendar_sha[:12]}",
            hash_partition,
        )
    with (
        patch.object(store.manifest, "snapshot", return_value=snapshot),
        patch.object(label_refresh, "_validate_panel_groups", validate),
        patch.object(data_adapter, "validate_label_day_readiness_and_collect", ready),
    ):
        yield
    if file_sha(manifest) != frozen:
        raise ValueError("训练读取期间登记清单漂移")
