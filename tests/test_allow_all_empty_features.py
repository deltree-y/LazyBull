# -*- coding: utf-8 -*-
"""A2.0 全空列放行与基础截面缓存失效专项测试。

覆盖：
- 信号层全空列默认硬拒 / 显式开启后按缺失值放行
- 配置 → 信号工厂透传
- 基础截面缓存"全空列 + 上游 raw 已更新"才重建（数据未补录时不反复重建）
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.lazybull.v2.common.trading_config import TradingConfig
from src.lazybull.v2.core.signal.factory import create_signal
from src.lazybull.v2.core.signal.ml_signal import MLSignal
from src.lazybull.v2.store.panel_builder import (
    _all_empty_value_columns,
    _cached_value_base_needs_refresh,
    _sensitive_raw_fingerprint,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "good": [1.0, 2.0, 3.0],
            "all_nan": [np.nan, np.nan, np.nan],
        }
    )


def test_all_empty_rejected_by_default():
    """默认关闭：整列全空仍拒绝预测（保持既有硬拒语义）。"""
    signal = MLSignal()
    assert signal.allow_all_empty_features is False
    assert signal._check_feature_quality(_frame()) is False


def test_all_empty_allowed_when_enabled():
    """显式开启：全空列按缺失值参与预测，不再中断整日信号。"""
    signal = MLSignal(allow_all_empty_features=True)
    assert signal._check_feature_quality(_frame()) is True


def test_factory_propagates_flag():
    """TradingConfig → create_signal → MLSignal 全链路透传。"""
    enabled = create_signal(TradingConfig(allow_all_empty_features=True), models_dir="unused")
    assert enabled.allow_all_empty_features is True

    default = create_signal(TradingConfig(), models_dir="unused")
    assert default.allow_all_empty_features is False


def test_a20_config_flat_keeps_flag_through_prepare():
    """A2.0 配置经 prepare_a20_config 合并后仍保留该键，并可映射进 TradingConfig。"""
    from src.lazybull.v2.hosts.paper.config_adapter import prepare_a20_config

    flat = {
        "value_sleeve_version": "A2.0",
        "a20_model_asof": "20261031",
        "engine": "v2",
        "allow_all_empty_features": True,
    }
    prepared = prepare_a20_config(flat)

    assert prepared["allow_all_empty_features"] is True
    assert TradingConfig.from_dict(prepared).allow_all_empty_features is True


def test_from_published_propagates_flag(monkeypatch, tmp_path: Path):
    """A2.0 发布式信号：from_published 必须接收并透传全空列放行开关。

    回归背景：A2.0 不走 create_signal，若 from_published 不收该参数，
    配置项 signal_penalty.allow_all_empty_features 永远停在默认 False。
    """
    from src.lazybull.v2.core.signal import ml_signal as module

    monkeypatch.setattr(
        module,
        "verify_model_manifest",
        lambda registry: {
            "version": 4,
            "asof": "20261030",
            "files": {"v4_model.joblib": "sha"},
        },
    )
    monkeypatch.setattr(MLSignal, "_load_model", lambda self: None)
    monkeypatch.setattr(MLSignal, "_seed_members", lambda self: {})

    enabled = MLSignal.from_published(tmp_path, allow_all_empty_features=True)
    assert enabled.allow_all_empty_features is True

    default = MLSignal.from_published(tmp_path)
    assert default.allow_all_empty_features is False


def test_all_empty_value_columns_skips_structural_prefix():
    """结构性天然全空的 north_* 列不参与触发判断。"""
    frame = pd.DataFrame(
        {
            "trade_date": ["20260101"] * 3,
            "ts_code": ["a", "b", "c"],
            "north_net_buy": [np.nan] * 3,
            "fcf_yield": [np.nan] * 3,
            "ocf": [1.0, 2.0, 3.0],
        }
    )
    assert _all_empty_value_columns(frame) == ["fcf_yield"]


def _write_base(root: Path, day: str, *, with_empty: bool, fingerprint: str | None) -> Path:
    """写一个带 PANDAS_ATTRS 的 A2.0 基础截面缓存。"""
    destination = root / "features/a20_base" / f"{day}.parquet"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "ts_code": ["a", "b"],
            "rzye_chg_20": [0.1, 0.2],
            "fcf_yield": [np.nan, np.nan] if with_empty else [0.1, 0.2],
        }
    )
    table = pa.Table.from_pandas(frame)
    attrs = {"margin_observations": "21_from_clean_market"}
    if fingerprint is not None:
        attrs["refresh_fingerprint"] = fingerprint
    metadata = dict(table.schema.metadata or {})
    metadata[b"PANDAS_ATTRS"] = json.dumps(attrs).encode()
    pq.write_table(table.replace_schema_metadata(metadata), destination)
    return destination


def _write_raw(root: Path, area: str, name: str, size_bytes: int) -> Path:
    path = root / area / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size_bytes)
    return path


def test_cache_reuse_when_no_empty_column(tmp_path: Path):
    """无全空列：直接复用缓存，不做 raw 指纹比对。"""
    destination = _write_base(tmp_path, "20260105", with_empty=False, fingerprint=None)
    needs_refresh, empty_columns = _cached_value_base_needs_refresh(tmp_path, destination)
    assert needs_refresh is False
    assert empty_columns == []


def test_cache_reuse_when_fingerprint_matches(tmp_path: Path):
    """有全空列但上游 raw 内容未变：数据尚未补录，沿用缓存（不反复重建）。"""
    _write_raw(tmp_path, "raw/cashflow", "2025-12-31.parquet", 4)
    fingerprint = _sensitive_raw_fingerprint(tmp_path)
    destination = _write_base(tmp_path, "20260105", with_empty=True, fingerprint=fingerprint)

    needs_refresh, empty_columns = _cached_value_base_needs_refresh(tmp_path, destination)
    assert needs_refresh is False
    assert empty_columns == ["fcf_yield"]


def test_cache_refresh_when_fingerprint_differs(tmp_path: Path):
    """有全空列且上游 raw 内容已变化：重建取最新值（数据补录后第一时间恢复）。"""
    _write_raw(tmp_path, "raw/cashflow", "2025-12-31.parquet", 4)
    fingerprint = _sensitive_raw_fingerprint(tmp_path)
    destination = _write_base(tmp_path, "20260105", with_empty=True, fingerprint=fingerprint)

    _write_raw(tmp_path, "raw/cashflow", "2026-09-30.parquet", 999)

    needs_refresh, empty_columns = _cached_value_base_needs_refresh(tmp_path, destination)
    assert needs_refresh is True
    assert empty_columns == ["fcf_yield"]


def test_cache_refresh_when_fingerprint_missing(tmp_path: Path):
    """旧缓存没有指纹（升级前生成）：重建一次以取最新数据。"""
    _write_raw(tmp_path, "raw/cashflow", "2025-12-31.parquet", 4)
    destination = _write_base(tmp_path, "20260105", with_empty=True, fingerprint=None)

    needs_refresh, _ = _cached_value_base_needs_refresh(tmp_path, destination)
    assert needs_refresh is True


def test_cache_check_tolerates_unreadable_file(tmp_path: Path):
    """缓存不可读时沿用缓存并告警，不因检查失败阻断纸面链路。"""
    destination = tmp_path / "features/a20_base/20260105.parquet"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"not-a-parquet")

    needs_refresh, empty_columns = _cached_value_base_needs_refresh(tmp_path, destination)
    assert needs_refresh is False
    assert empty_columns == []
