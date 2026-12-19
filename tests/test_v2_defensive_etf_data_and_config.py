# -*- coding: utf-8 -*-
"""阶段一·协议 1A 定向测试：场内 ETF 数据同步、就绪门与防御 ETF 配置契约。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import yaml
from loguru import logger

from src.lazybull.data.ensure import ensure_value_day
from src.lazybull.data.fund_market_sync import (
    DEFAULT_ETF_NAMES,
    FUND_ADJ_FIELDS,
    FUND_ADJ_SCHEMA,
    FUND_BASIC_FIELDS,
    FUND_BASIC_SCHEMA,
    FUND_DAILY_FIELDS,
    FUND_DAILY_SCHEMA,
    FUND_PAGE_LIMIT,
    check_etf_readiness,
    etf_partition_identities,
    load_etf_names,
    load_etf_quotes,
    sync_etf_market,
)
from src.lazybull.data.structured_sync import (
    EVENT_APIS,
    etf_partition_identities as exported_etf_partition_identities,
    save_table,
    sync_etf_market as exported_sync_etf_market,
)
from src.lazybull.v2.hosts.paper.config_adapter import (
    DEFENSIVE_ETF_SECTION_KEY,
    DefensiveEtfConfig,
    PaperHostError,
    load_paper_config,
    parse_defensive_etf_config,
    prepare_a20_config,
    to_engine_kwargs,
    to_trading_config,
)


def _daily_row(code: str, day: str, close: float = 100.0, open_px: float = 99.5) -> Dict[str, Any]:
    return {
        "ts_code": code,
        "trade_date": day,
        "pre_close": close - 0.2,
        "open": open_px,
        "high": close + 0.5,
        "low": open_px - 0.5,
        "close": close,
        "change": 0.2,
        "pct_chg": 0.2,
        "vol": 10000.0,
        "amount": 1000000.0,
    }


def _adj_row(code: str, day: str, factor: float = 1.25) -> Dict[str, Any]:
    return {"ts_code": code, "trade_date": day, "adj_factor": factor}


def _basic_row(code: str, name: str) -> Dict[str, Any]:
    return {
        "ts_code": code,
        "name": name,
        "management": "测试基金",
        "fund_type": "股票型",
        "found_date": "20150101",
        "list_date": "20150201",
        "status": "L",
        "market": "E",
    }


class FakeTushareClient:
    """隔离网络的最小 TuShare 桩，记录所有分页调用参数。"""

    def __init__(
        self,
        daily_rows: List[Dict[str, Any]] | None = None,
        adj_rows: List[Dict[str, Any]] | None = None,
        basic_rows: List[Dict[str, Any]] | None = None,
    ) -> None:
        self.daily_rows = list(daily_rows or [])
        self.adj_rows = list(adj_rows or [])
        self.basic_rows = list(basic_rows or [])
        self.calls: List[Dict[str, Any]] = []

    def _query_with_pagination(
        self, api_name: str, fields: List[str], page_limit: int = 3000, **kwargs: Any
    ) -> pd.DataFrame:
        self.calls.append(
            {"api_name": api_name, "fields": list(fields), "page_limit": page_limit, **kwargs}
        )
        if api_name == "fund_daily":
            df = pd.DataFrame(self.daily_rows, columns=list(FUND_DAILY_FIELDS))
        elif api_name == "fund_adj":
            df = pd.DataFrame(self.adj_rows, columns=list(FUND_ADJ_FIELDS))
        elif api_name == "fund_basic":
            df = pd.DataFrame(self.basic_rows, columns=list(FUND_BASIC_FIELDS))
        else:
            return pd.DataFrame(columns=list(fields))
        if df.empty:
            return df
        ts_code = kwargs.get("ts_code")
        if ts_code is not None and "ts_code" in df.columns:
            df = df.loc[df["ts_code"] == ts_code]
        start_date = kwargs.get("start_date")
        end_date = kwargs.get("end_date")
        if "trade_date" in df.columns:
            if start_date is not None:
                df = df.loc[df["trade_date"] >= start_date]
            if end_date is not None:
                df = df.loc[df["trade_date"] <= end_date]
        return df.loc[:, list(fields)].reset_index(drop=True)


def test_structured_sync_reexports_etf_helpers() -> None:
    """structured_sync 须导出 sync_etf_market 与 etf_partition_identities。"""
    assert exported_sync_etf_market is sync_etf_market
    assert exported_etf_partition_identities is etf_partition_identities


def test_sync_etf_market_pagination_cross_year_and_idempotent(tmp_path: Path) -> None:
    """用例 1：分页合并（含跨页重复行）、跨年分区原子落盘与二次调用幂等。"""
    daily_rows = [
        _daily_row("511260.SH", "20251231", close=130.0, open_px=129.8),
        _daily_row("511260.SH", "20251231", close=130.0, open_px=129.8),  # 模拟跨页重复行
        _daily_row("511260.SH", "20260105", close=130.4, open_px=130.1),
        _daily_row("518880.SH", "20251231", close=6.20, open_px=6.18),
        _daily_row("518880.SH", "20260105", close=6.25, open_px=6.21),
    ]
    adj_rows = [
        _adj_row("511260.SH", "20251231", factor=1.10),
        _adj_row("511260.SH", "20251231", factor=1.10),  # 模拟跨页重复行
        _adj_row("511260.SH", "20260105", factor=1.10),
        _adj_row("518880.SH", "20251231", factor=1.00),
        _adj_row("518880.SH", "20260105", factor=1.00),
    ]
    basic_rows = [
        _basic_row("511260.SH", "十年国债ETF"),
        _basic_row("518880.SH", "黄金ETF"),
    ]
    client = FakeTushareClient(daily_rows=daily_rows, adj_rows=adj_rows, basic_rows=basic_rows)

    summary_1 = sync_etf_market(tmp_path, client, "20260105", ["518880.SH", "511260.sh"])
    assert summary_1 == {
        "codes": ["511260.SH", "518880.SH"],
        "fund_daily_added": 4,
        "fund_adj_added": 4,
        "fund_basic_rows": 2,
    }
    assert all(call["page_limit"] == FUND_PAGE_LIMIT for call in client.calls)
    for family in ("fund_daily", "fund_adj"):
        assert (tmp_path / f"raw/{family}/2025-12-31.parquet").is_file()
        assert (tmp_path / f"raw/{family}/2026-12-31.parquet").is_file()

    ids = etf_partition_identities(tmp_path, "20260105", ["511260.SH", "518880.SH"])
    assert list(ids.keys()) == [
        "raw/fund_adj/2025-12-31.parquet",
        "raw/fund_adj/2026-12-31.parquet",
        "raw/fund_daily/2025-12-31.parquet",
        "raw/fund_daily/2026-12-31.parquet",
    ]

    summary_2 = sync_etf_market(tmp_path, client, "20260105", ["511260.SH", "518880.SH"])
    assert summary_2["fund_daily_added"] == 0
    assert summary_2["fund_adj_added"] == 0
    assert summary_2["fund_basic_rows"] == 2
    assert etf_partition_identities(tmp_path, "20260105", ["511260.SH", "518880.SH"]) == ids

    # 空代码列表零网络调用
    empty_client = FakeTushareClient()
    assert sync_etf_market(tmp_path, empty_client, "20260105", []) == {}
    assert empty_client.calls == []
    assert etf_partition_identities(tmp_path, "20260105", []) == {}


def test_sync_etf_market_rejects_pk_conflict_and_future_date(tmp_path: Path) -> None:
    """用例 2：主键冲突（同日不同值）与未来日期行须抛 ValueError 且不破坏既有分区。"""
    base_daily = [_daily_row("511260.SH", "20260105", close=130.0)]
    base_adj = [_adj_row("511260.SH", "20260105", factor=1.10)]
    base_basic = [_basic_row("511260.SH", "十年国债ETF")]
    client_ok = FakeTushareClient(daily_rows=base_daily, adj_rows=base_adj, basic_rows=base_basic)
    sync_etf_market(tmp_path, client_ok, "20260105", ["511260.SH"])
    path = tmp_path / "raw/fund_daily/2026-12-31.parquet"
    original_bytes = path.read_bytes()

    # 主键冲突：同日 close 不同
    conflict_client = FakeTushareClient(
        daily_rows=[_daily_row("511260.SH", "20260105", close=131.5)],
        adj_rows=base_adj,
        basic_rows=base_basic,
    )
    with pytest.raises(ValueError, match="主键冲突"):
        sync_etf_market(tmp_path, conflict_client, "20260105", ["511260.SH"])
    assert path.read_bytes() == original_bytes

    # 零未来守卫：故意绕过 end_date 过滤返回未来日期
    class FutureDateClient(FakeTushareClient):
        def _query_with_pagination(
            self, api_name: str, fields: List[str], page_limit: int = 3000, **kwargs: Any
        ) -> pd.DataFrame:
            if api_name == "fund_daily":
                return pd.DataFrame([_daily_row("511260.SH", "20260106", close=132.0)])
            return super()._query_with_pagination(api_name, fields, page_limit, **kwargs)

    with pytest.raises(ValueError, match="未来日期"):
        sync_etf_market(tmp_path, FutureDateClient(adj_rows=base_adj), "20260105", ["511260.SH"])
    assert path.read_bytes() == original_bytes


def test_load_etf_quotes_alignment_and_adjusted_columns(tmp_path: Path) -> None:
    """用例 3：load_etf_quotes 对齐、升序索引、保留 trade_date 列及派生复权价精确性。"""
    daily_df = pd.DataFrame(
        [
            _daily_row("511260.SH", "20260106", close=131.0, open_px=130.5),
            _daily_row("511260.SH", "20260105", close=130.0, open_px=129.5),
            _daily_row("518880.SH", "20260105", close=6.20, open_px=6.15),
        ]
    )
    adj_df = pd.DataFrame(
        [
            _adj_row("511260.SH", "20260105", factor=1.20),
            _adj_row("511260.SH", "20260106", factor=1.25),
            _adj_row("518880.SH", "20260105", factor=1.05),
        ]
    )
    save_table(tmp_path / "raw/fund_daily/2026-12-31.parquet", daily_df, FUND_DAILY_SCHEMA)
    save_table(tmp_path / "raw/fund_adj/2026-12-31.parquet", adj_df, FUND_ADJ_SCHEMA)

    quotes = load_etf_quotes(tmp_path, ["518880.SH", "511260.SH", "511010.SH"])
    df_bond = quotes["511260.SH"]
    assert list(df_bond.index) == ["20260105", "20260106"]
    assert df_bond.index.name == "trade_date"
    assert "trade_date" in df_bond.columns
    assert df_bond.loc["20260105", "open_adj"] == pytest.approx(129.5 * 1.20)
    assert df_bond.loc["20260105", "close_adj"] == pytest.approx(130.0 * 1.20)
    assert df_bond.loc["20260106", "open_adj"] == pytest.approx(130.5 * 1.25)
    assert df_bond.loc["20260106", "close_adj"] == pytest.approx(131.0 * 1.25)

    df_gold = quotes["518880.SH"]
    assert list(df_gold.index) == ["20260105"]
    assert df_gold.loc["20260105", "close_adj"] == pytest.approx(6.20 * 1.05)

    # 缺失标的返回带标准列的空 DataFrame
    df_missing = quotes["511010.SH"]
    assert df_missing.empty
    assert df_missing.index.name == "trade_date"
    assert {"open_adj", "close_adj", "adj_factor", "trade_date"} <= set(df_missing.columns)


def test_check_etf_readiness_complete_and_gap_detection(tmp_path: Path) -> None:
    """用例 4：check_etf_readiness 完备通过及三类缺口精确检出。"""
    daily_ok = pd.DataFrame(
        [
            _daily_row("511260.SH", "20260105", close=130.0, open_px=129.5),
            _daily_row("511260.SH", "20260106", close=130.4, open_px=130.1),
        ]
    )
    adj_ok = pd.DataFrame(
        [
            _adj_row("511260.SH", "20260105", factor=1.10),
            _adj_row("511260.SH", "20260106", factor=1.10),
        ]
    )
    save_table(tmp_path / "raw/fund_daily/2026-12-31.parquet", daily_ok, FUND_DAILY_SCHEMA)
    save_table(tmp_path / "raw/fund_adj/2026-12-31.parquet", adj_ok, FUND_ADJ_SCHEMA)

    assert check_etf_readiness(tmp_path, ["511260.SH"], "20260106", prev_day="20260105") == []
    assert check_etf_readiness(tmp_path, [], "20260106", prev_day="20260105") == []

    # 场景 A：缺少 fund_adj 当日行
    save_table(
        tmp_path / "raw/fund_adj/2026-12-31.parquet",
        pd.DataFrame([_adj_row("511260.SH", "20260105", factor=1.10)]),
        FUND_ADJ_SCHEMA,
    )
    gaps_no_adj = check_etf_readiness(tmp_path, ["511260.SH"], "20260106", prev_day="20260105")
    assert len(gaps_no_adj) == 1
    assert "511260.SH" in gaps_no_adj[0] and "20260106" in gaps_no_adj[0]

    # 场景 B：open <= 0 / NaN
    bad_daily = pd.DataFrame(
        [
            _daily_row("511260.SH", "20260105", close=130.0, open_px=129.5),
            _daily_row("511260.SH", "20260106", close=np.nan, open_px=0.0),
        ]
    )
    save_table(tmp_path / "raw/fund_daily/2026-12-31.parquet", bad_daily, FUND_DAILY_SCHEMA)
    save_table(tmp_path / "raw/fund_adj/2026-12-31.parquet", adj_ok, FUND_ADJ_SCHEMA)
    gaps_bad_val = check_etf_readiness(tmp_path, ["511260.SH"], "20260106", prev_day="20260105")
    assert len(gaps_bad_val) == 1
    assert "open" in gaps_bad_val[0] and "close" in gaps_bad_val[0]

    # 场景 C：缺少 prev_day 行
    save_table(tmp_path / "raw/fund_daily/2026-12-31.parquet", daily_ok, FUND_DAILY_SCHEMA)
    gaps_no_prev = check_etf_readiness(tmp_path, ["511260.SH"], "20260106", prev_day="20260104")
    assert len(gaps_no_prev) == 1
    assert "上一交易日(20260104)" in gaps_no_prev[0]


def test_load_etf_names_fallback_and_override(tmp_path: Path) -> None:
    """用例 5：无 fund_basic 回退 DEFAULT_ETF_NAMES；存在时合并新代码与覆盖简称。"""
    names_default = load_etf_names(tmp_path)
    assert names_default["511260.SH"] == "十年国债ETF"
    assert names_default["518880.SH"] == "黄金ETF"
    assert names_default == DEFAULT_ETF_NAMES

    basic_df = pd.DataFrame(
        [
            _basic_row("518880.SH", "华安黄金ETF"),
            _basic_row("511090.SH", "30年国债ETF"),
        ]
    )
    save_table(tmp_path / "raw/fund_basic.parquet", basic_df, FUND_BASIC_SCHEMA)
    names_merged = load_etf_names(tmp_path)
    assert names_merged["511260.SH"] == "十年国债ETF"
    assert names_merged["518880.SH"] == "华安黄金ETF"
    assert names_merged["511090.SH"] == "30年国债ETF"


def _patch_stock_value_day_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    day: str,
    prev_day: str,
) -> Dict[str, int]:
    """为 ensure_value_day 构造最小纯股日更桩，记录股票/公告链路调用次数。"""
    import src.lazybull.data.ensure as ensure_mod
    import src.lazybull.data.market_history as mh_mod
    import src.lazybull.data.structured_sync as ss_mod
    import src.lazybull.v2.store.panel_builder as pb_mod

    call_counter = {"stock_history": 0, "event": 0, "industry": 0}
    calendar = ["20050104", prev_day, day]

    monkeypatch.setattr(ss_mod, "extend_calendar", lambda storage, client, d: None)
    monkeypatch.setattr(mh_mod, "market_calendar", lambda r: list(calendar))

    def fake_history(storage: Any, client: Any, cal: list[str], d: str) -> Any:
        call_counter["stock_history"] += 1
        return {"daily": 10}, {"macd_repaired_days": 0, "window_repaired_days": 0}

    def fake_event_start(storage: Any, family: str, d: str) -> str:
        return "29991231"

    def fake_sync_event(r: Path, client: Any, family: str, first: str, d: str) -> int:
        call_counter["event"] += 1
        return 0

    def fake_sync_industry(
        r: Path, client: Any, *, day: str, sessions: list[str]
    ) -> Dict[str, Any]:
        call_counter["industry"] += 1
        return {"industry_events": 0, "tls_verified": True, "industry_codes": 0}

    monkeypatch.setattr(ensure_mod, "_ensure_value_history", fake_history)
    monkeypatch.setattr(ss_mod, "event_start", fake_event_start)
    monkeypatch.setattr(ss_mod, "sync_event", fake_sync_event)
    monkeypatch.setattr(ss_mod, "sync_industry", fake_sync_industry)
    monkeypatch.setattr(ss_mod, "daily_identities", lambda r, d: {"raw/daily": "sha256-stub"})
    monkeypatch.setattr(pb_mod, "build_value_base", lambda r, d: None)
    return call_counter


def test_ensure_value_day_default_closed_byte_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """用例 6：etf_codes=() 时回执仅含原有 8 键，不含 etf_daily / etf_identities，且幂等。"""
    day, prev_day = "20260106", "20260105"
    calls = _patch_stock_value_day_pipeline(monkeypatch, tmp_path, day, prev_day)
    client = FakeTushareClient()

    receipt = ensure_value_day(tmp_path, day, client=client)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert set(payload.keys()) == {
        "day",
        "daily",
        "history",
        "announcements",
        "industry",
        "checked_at",
        "observed_revisions",
        "daily_identities",
    }
    assert "etf_daily" not in payload
    assert "etf_identities" not in payload
    assert set(payload["announcements"].keys()) == set(EVENT_APIS.keys())
    assert client.calls == []
    assert calls["stock_history"] == 1

    # 二次调用幂等，不触发任何股票或 ETF 同步
    receipt_2 = ensure_value_day(tmp_path, day, client=client)
    assert receipt_2 == receipt
    assert calls["stock_history"] == 1
    assert client.calls == []


def test_ensure_value_day_etf_incremental_patch_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """用例 7：存量纯股回执增量补同步 ETF；ETF 当日缺行情时抛 ValueError 且不写脏回执。"""
    day, prev_day = "20260106", "20260105"
    calls = _patch_stock_value_day_pipeline(monkeypatch, tmp_path, day, prev_day)

    # 先以纯股模式生成当日回执
    receipt = ensure_value_day(tmp_path, day, client=FakeTushareClient())
    stock_only_bytes = receipt.read_bytes()
    assert calls["stock_history"] == 1
    assert calls["industry"] == 1

    # 场景 A：ETF 当日无行情，须抛 ValueError 且保留原纯股回执不写脏数据
    empty_etf_client = FakeTushareClient()
    with pytest.raises(ValueError, match="场内 ETF 20260106 未就绪"):
        ensure_value_day(
            tmp_path,
            day,
            client=empty_etf_client,
            etf_codes=("511260.SH", "518880.SH"),
        )
    assert receipt.read_bytes() == stock_only_bytes
    assert calls["stock_history"] == 1  # 股票未重拉

    # 场景 B：ETF 行情与复权因子齐全，仅补同步 ETF 并升级回执
    ready_client = FakeTushareClient(
        daily_rows=[
            _daily_row("511260.SH", prev_day, close=130.0),
            _daily_row("511260.SH", day, close=130.5),
            _daily_row("518880.SH", prev_day, close=6.20),
            _daily_row("518880.SH", day, close=6.25),
        ],
        adj_rows=[
            _adj_row("511260.SH", prev_day, factor=1.10),
            _adj_row("511260.SH", day, factor=1.10),
            _adj_row("518880.SH", prev_day, factor=1.00),
            _adj_row("518880.SH", day, factor=1.00),
        ],
        basic_rows=[
            _basic_row("511260.SH", "十年国债ETF"),
            _basic_row("518880.SH", "黄金ETF"),
        ],
    )
    patched = ensure_value_day(
        tmp_path,
        day,
        client=ready_client,
        etf_codes=("511260.SH", "518880.SH"),
    )
    assert patched == receipt
    assert calls["stock_history"] == 1  # 股票/财报不重拉
    assert calls["industry"] == 1
    data = json.loads(receipt.read_text(encoding="utf-8"))
    assert data["etf_daily"]["codes"] == ["511260.SH", "518880.SH"]
    assert data["etf_identities"] == etf_partition_identities(
        tmp_path, day, ("511260.SH", "518880.SH")
    )

    # 场景 C：再次以相同 ETF 代码或 etf_codes=() 调用，均零网络幂等返回
    zero_client = FakeTushareClient()
    ensure_value_day(tmp_path, day, client=zero_client, etf_codes=("511260.SH", "518880.SH"))
    ensure_value_day(tmp_path, day, client=zero_client, etf_codes=())
    assert zero_client.calls == []


def test_parse_defensive_etf_config_closed_and_standard_presets() -> None:
    """用例 8：默认关闭三种形态与 80/10/10、85/7.5/7.5 标准解析。"""
    expected_closed = DefensiveEtfConfig(enabled=False, stock_weight=1.0, targets=())
    assert parse_defensive_etf_config({}) == expected_closed
    assert (
        parse_defensive_etf_config(
            {
                DEFENSIVE_ETF_SECTION_KEY: {
                    "enabled": False,
                    "stock_weight": 0.80,
                    "targets": {"511260.SH": 0.10, "518880.SH": 0.10},
                }
            }
        )
        == expected_closed
    )
    assert (
        parse_defensive_etf_config(
            {
                DEFENSIVE_ETF_SECTION_KEY: {
                    "enabled": True,
                    "stock_weight": 1.0,
                    "targets": {},
                }
            }
        )
        == expected_closed
    )

    cfg_80 = parse_defensive_etf_config(
        {
            DEFENSIVE_ETF_SECTION_KEY: {
                "enabled": True,
                "stock_weight": 0.80,
                "targets": {"518880.SH": 0.10, "511260.SH": 0.10},
                "rebalance_months": [7, 1, 7],
            }
        }
    )
    assert cfg_80.enabled is True
    assert cfg_80.stock_weight == pytest.approx(0.80)
    assert cfg_80.etf_codes() == ("511260.SH", "518880.SH")
    assert cfg_80.target_weights_dict() == {"511260.SH": 0.10, "518880.SH": 0.10}
    assert cfg_80.rebalance_months == (1, 7)

    cfg_85 = parse_defensive_etf_config(
        {
            DEFENSIVE_ETF_SECTION_KEY: {
                "enabled": True,
                "stock_weight": 0.85,
                "targets": {"511260.SH": 0.075, "518880.SH": 0.075},
                "rebalance_months": [],
            }
        }
    )
    assert cfg_85.enabled is True
    assert cfg_85.stock_weight == pytest.approx(0.85)
    assert cfg_85.rebalance_months == ()


@pytest.mark.parametrize(
    "section",
    [
        {"enabled": False, "unknown_key": 1},
        {"enabled": "true", "stock_weight": 0.80, "targets": {"511260.SH": 0.20}},
        {"enabled": True, "stock_weight": 0.80, "targets": {"511260.SH": 0.15}},
        {"enabled": True, "stock_weight": 0.80, "targets": {"511260.SH": 0.25}},
        {"enabled": True, "stock_weight": 0.90, "targets": {}},
        {"enabled": True, "stock_weight": 1.10, "targets": {"511260.SH": -0.10}},
        {"enabled": True, "stock_weight": 0.80, "targets": {"511260": 0.20}},
        {
            "enabled": True,
            "stock_weight": 0.80,
            "targets": {"511260.sh": 0.10, "511260.SH": 0.10},
        },
        {"enabled": True, "stock_weight": 0.80, "targets": {"511260.SH": 0.20}, "lot_size": 10},
        {
            "enabled": True,
            "stock_weight": 0.80,
            "targets": {"511260.SH": 0.20},
            "stamp_tax": 0.0005,
        },
        {
            "enabled": True,
            "stock_weight": 0.80,
            "targets": {"511260.SH": 0.20},
            "rebalance_months": [0, 13],
        },
        {
            "enabled": True,
            "stock_weight": 0.80,
            "targets": {"511260.SH": 0.20},
            "rebalance_months": "1,7",
        },
    ],
)
def test_parse_defensive_etf_config_invalid_fail_fast(section: Dict[str, Any]) -> None:
    """用例 9：异常输入全部立即抛 PaperHostError。"""
    with pytest.raises(PaperHostError):
        parse_defensive_etf_config({DEFENSIVE_ETF_SECTION_KEY: section})


def test_defensive_etf_config_cooperates_with_a20_pipeline(tmp_path: Path) -> None:
    """用例 10：分组 YAML 经 load_paper_config 展平后与 A2.0 全链协同且无未消费键告警。"""
    config_payload = {
        "engine": "v2",
        "paper_trade": {
            "buy_price": "close",
            "sell_price": "open",
            "initial_capital": 500000.0,
            "horizon": 20,
            "universe": "mainboard",
        },
        "portfolio": {
            "top_n": 20,
            "rebalance_freq": 20,
            "stagger_tranches": 2,
        },
        "extra": {
            "value_sleeve_version": "A2.0",
            "a20_model_asof": "20260930",
        },
        "defensive_etf": {
            "enabled": True,
            "stock_weight": 0.80,
            "targets": {"518880.SH": 0.10, "511260.SH": 0.10},
            "rebalance_months": [1, 7],
            "deadband_ratio": 0.01,
            "lot_size": 100,
            "stock_cash_buffer": 100.0,
            "commission_rate": 0.0001954,
            "min_commission": 5.0,
            "slippage": 0.0005,
            "stamp_tax": 0.0,
        },
    }
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(config_payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    messages: List[str] = []
    sink_id = logger.add(lambda msg: messages.append(str(msg)), level="DEBUG")
    try:
        flat = load_paper_config(tmp_path)
        prepared = prepare_a20_config(flat)
        tc = to_trading_config(prepared)
        engine_kwargs = to_engine_kwargs(prepared, tc)
        etf_cfg = parse_defensive_etf_config(prepared)
    finally:
        logger.remove(sink_id)

    assert etf_cfg.enabled is True
    assert etf_cfg.stock_weight == pytest.approx(0.80)
    assert etf_cfg.etf_codes() == ("511260.SH", "518880.SH")
    assert engine_kwargs["initial_capital"] == pytest.approx(500000.0)
    assert not any("未消费键" in msg for msg in messages)
