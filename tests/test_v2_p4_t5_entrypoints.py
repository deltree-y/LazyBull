# -*- coding: utf-8 -*-
"""CLI/Bot 共用路由、v2 展示与回退防呆的合成测试。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lazybull.common.print_table import display_width  # noqa: E402
from src.lazybull.paper import PaperStorage  # noqa: E402
from src.lazybull.v2.core.accounting.engine_state import dumps_blob  # noqa: E402
from src.lazybull.v2.hosts.paper import entrypoints  # noqa: E402
from src.lazybull.v2.hosts.paper.state_store import PaperStateStore  # noqa: E402


def test_bot_startup_shows_selected_paper_account(tmp_path, monkeypatch, capsys):
    from scripts import bot_service

    root = tmp_path / "paper_custom"
    started = []
    client = SimpleNamespace(
        register_callback_handler=lambda *_: None, start_forever=lambda: started.append(True)
    )
    monkeypatch.setenv("LAZYBULL_PAPER_ROOT", str(root))
    monkeypatch.setattr(bot_service, "APP_KEY", "fixture")
    monkeypatch.setattr(bot_service, "APP_SECRET", "fixture")
    monkeypatch.setattr(bot_service, "DingTalkStreamClient", lambda _: client)
    monkeypatch.setattr(bot_service, "_notify_startup", lambda: None)
    bot_service.main()
    assert started and str(root) in capsys.readouterr().out


def _config(root: Path) -> None:
    storage = PaperStorage(root_path=str(root))
    storage.save_config(
        {
            "model_version": 24022,
            "initial_capital": 1000.0,
            "buy_price": "close",
            "sell_price": "open",
            "top_n": 20,
            "rebalance_freq": 20,
            "horizon": 20,
        }
    )


def test_resolve_entry_engine_defaults_legacy_and_accepts_override(tmp_path: Path) -> None:
    _config(tmp_path / "paper")
    assert entrypoints.resolve_entry_engine(tmp_path / "paper") == "legacy"
    assert entrypoints.resolve_entry_engine(tmp_path / "paper", cli_override="v2") == "v2"


def test_resolve_entry_engine_rejects_invalid_override(tmp_path: Path) -> None:
    _config(tmp_path / "paper")
    with pytest.raises(RuntimeError, match="engine 切换键非法"):
        entrypoints.resolve_entry_engine(tmp_path / "paper", cli_override="other")


def test_load_v2_account_state_avoids_legacy_runner(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    store._atomic_write_json(
        store.state_path / "account.json",
        {
            "cash": 100.0,
            "last_update": "20261030",
            "positions": {
                "A": {
                    "shares": 100, "buy_price": 10.0, "buy_cost": 5.0,
                    "buy_date": "20261001", "buy_pnl_price": 12.0,
                }
            },
        },
    )
    account = entrypoints.load_v2_account_state(store)
    assert account.cash == 100.0
    assert account.positions["A"].buy_cost == 5.0
    assert account.positions["A"].buy_pnl_price == 12.0


def test_format_v2_positions_uses_clean_close(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(entrypoints, "get_shenwan_level", lambda: "l2")
    data_root = tmp_path / "data"
    store = PaperStateStore(root_path=str(data_root / "paper"))
    store._atomic_write_json(
        store.state_path / "account.json",
        {
            "cash": 100.0,
            "last_update": "20261030",
            "positions": {
                "A": {"shares": 100, "buy_price": 10.0, "buy_cost": 5.0, "buy_date": "20261001"}
            },
        },
    )
    day_dir = data_root / "clean" / "daily"
    day_dir.mkdir(parents=True)
    pd.DataFrame({"ts_code": ["A"], "close": [11.0], "pre_close": [10.0]}).to_parquet(
        day_dir / "2026-10-30.parquet"
    )
    text = entrypoints.format_v2_positions("20261030", store=store)
    assert "总资产: 1,200.00" in text
    for column in ("代码", "名称", "行业", "股数", "现价", "涨跌幅", "涨跌额", "市值", "权重"):
        assert column in text
    # 买入价 10.00、现价 11.00、100 股 ⇒ 持仓涨跌幅 +10.00%、持仓涨跌额 +100.00 元
    assert "11.00" in text and "+10.00%" in text and "+100.00" in text


def test_format_v2_positions_table_is_aligned(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(entrypoints, "get_shenwan_level", lambda: "l2")
    data_root = tmp_path / "data"
    store = PaperStateStore(root_path=str(data_root / "paper"))
    store._atomic_write_json(
        store.state_path / "account.json",
        {
            "cash": 100.0,
            "last_update": "20261030",
            "positions": {
                "000597.SZ": {
                    "shares": 10200, "buy_price": 4.4, "buy_cost": 5.0, "buy_date": "20261001"
                },
                "601005.SH": {
                    "shares": 86900, "buy_price": 1.2, "buy_cost": 5.0, "buy_date": "20261001"
                },
                "000001.SZ": {
                    "shares": 100, "buy_price": 10.0, "buy_cost": 5.0, "buy_date": "20261001"
                },
            },
        },
    )
    day_dir = data_root / "clean" / "daily"
    day_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts_code": ["000597.SZ", "601005.SH"],
            "close": [4.48, 1.17],
            "pre_close": [4.49, 1.16],
        }
    ).to_parquet(day_dir / "2026-10-30.parquet")
    pd.DataFrame(
        {"ts_code": ["000597.SZ", "601005.SH"], "name": ["铜陵有色", "八一钢铁"]}
    ).to_parquet(data_root / "clean" / "stock_basic.parquet")
    (data_root / "raw").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ts_code": ["000597.SZ", "601005.SH"],
            "sw_l2": ["工业金属", "普钢"],
        }
    ).to_parquet(data_root / "raw" / "shenwan_industry.parquet")
    lines = entrypoints.format_v2_positions("20261030", store=store).splitlines()
    header_index = next(index for index, line in enumerate(lines) if line.startswith("代码"))
    assert lines[header_index + 1] == "-" * display_width(lines[header_index])
    assert "行业(申万二级)" in lines[header_index]
    assert "铜陵有色" in lines[header_index + 2] and "工业金属" in lines[header_index + 2]
    assert "八一钢铁" in lines[header_index + 3] and "普钢" in lines[header_index + 3]
    data_lines = [line for line in lines if line[:6].isdigit()]
    assert len(data_lines) == 3
    assert len({display_width(line) for line in data_lines}) == 1
    # 持仓涨跌幅降序（买入价→统计日）：+1.82% > -2.50% > 无现价（排最后）
    # 涨跌额为持仓浮动盈亏：10200×0.08=816.00；86900×(−0.03)=−2,607.00
    assert data_lines[0].startswith("000597.SZ") and "+1.82%" in data_lines[0]
    assert data_lines[0].split()[6] == "+816.00"
    assert data_lines[1].startswith("601005.SH") and "-2.50%" in data_lines[1]
    assert data_lines[1].split()[6] == "-2,607.00"
    assert data_lines[2].startswith("000001.SZ")
    # 名称/行业缺失（无 clean/stock_basic 行）与无现价（无持仓收益）降级为 -
    assert "-" in data_lines[2].split()


def test_positions_industry_prefers_pit_range(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(entrypoints, "get_shenwan_level", lambda: "l2")
    data_root = tmp_path / "data"
    store = PaperStateStore(root_path=str(data_root / "paper"))
    store._atomic_write_json(
        store.state_path / "account.json",
        {
            "cash": 100.0,
            "last_update": "20261030",
            "positions": {
                "002075.SZ": {
                    "shares": 100, "buy_price": 3.0, "buy_cost": 5.0, "buy_date": "20261001"
                }
            },
        },
    )
    day_dir = data_root / "clean" / "daily"
    day_dir.mkdir(parents=True)
    pd.DataFrame(
        {"ts_code": ["002075.SZ"], "close": [3.4], "pre_close": [3.35]}
    ).to_parquet(day_dir / "2026-10-30.parquet")
    pd.DataFrame({"ts_code": ["002075.SZ"], "name": ["沙钢股份"]}).to_parquet(
        data_root / "clean" / "stock_basic.parquet"
    )
    (data_root / "raw").mkdir(parents=True, exist_ok=True)
    # 快照表不含该股，PIT 区间覆盖 ⇒ 行业应取 PIT 中文名
    pd.DataFrame({"ts_code": ["000001.SZ"], "sw_l2": ["银行"]}).to_parquet(
        data_root / "raw" / "shenwan_industry.parquet"
    )
    pd.DataFrame(
        {
            "ts_code": ["002075.SZ", "002075.SZ"],
            "in_date": ["20200101", "20260101"],
            "out_date": [None, None],
            "l2_name": ["普钢", "特钢Ⅱ"],
        }
    ).to_parquet(data_root / "clean" / "sw_industry_pit.parquet")
    text = entrypoints.format_v2_positions("20261030", store=store)
    assert "沙钢股份" in text and "特钢Ⅱ" in text


def test_a20_positions_uses_published_marks_even_when_suspended(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(entrypoints, "get_shenwan_level", lambda: "l2")
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    day = "20261029"
    (store.root_path / "config.yaml").write_text("extra:\n  value_sleeve_version: A2.0\n")
    store._atomic_write_json(store.state_path / "account.json", {
        "cash": 500.0, "last_update": day,
        "positions": {"000001.SZ": {"shares": 100, "buy_price": 10.0, "buy_cost": 5.0,
                                    "buy_date": "20261001"}}})
    store._atomic_write_json(store.runs_path / f"t1_{day}.json", {
        "engine": "v2", "run_kind": "t1", "value_sleeve_version": "A2.0", "trade_date": day,
        "a20_model_asof": "20251231", "nav": 1800.0, "mark_prices": {"000001.SZ": 13.0}})
    text = entrypoints.format_v2_positions(day, store=store)
    assert "总资产: 1,800.00" in text
    row = next(line for line in text.splitlines() if line.startswith("000001.SZ"))
    cells = row.split()
    assert cells[4] == "13.00"
    # 涨跌幅/涨跌额按买入价至打价计算（不依赖当日 clean/daily）：10.00→13.00、100 股
    assert cells[5] == "+30.00%" and cells[6] == "+300.00"


def test_legacy_guard_allows_pre_v2_state(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    entrypoints.assert_legacy_rollback_allowed(store)


def test_legacy_guard_rejects_v2_blob_without_manifest(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    store._atomic_write_bytes(store.state_path / "engine_state.bin", b"v2")
    with pytest.raises(RuntimeError, match="拒绝 legacy 直接接回"):
        entrypoints.assert_legacy_rollback_allowed(store)


def test_legacy_guard_validates_both_identities(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    store._atomic_write_bytes(store.state_path / "engine_state.bin", b"v2")
    store._atomic_write_json(
        store.state_path / "account.json", {"cash": 1.0, "last_update": "20261030"}
    )
    manifest = {
        "validated": True,
        "rollback_date": "20261030",
        "engine_state_sha256": hashlib.sha256(b"v2").hexdigest(),
        "account_sha256": hashlib.sha256((store.state_path / "account.json").read_bytes()).hexdigest(),
    }
    store._atomic_write_json(store.state_path / "rollback_manifest.json", manifest)
    entrypoints.assert_legacy_rollback_allowed(store)
    store._atomic_write_json(
        store.state_path / "account.json", {"cash": 2.0, "last_update": "20261030"}
    )
    with pytest.raises(RuntimeError, match="哈希不符"):
        entrypoints.assert_legacy_rollback_allowed(store)


def test_legacy_guard_allows_post_rollback_run_marker(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    store._atomic_write_bytes(store.state_path / "engine_state.bin", b"v2")
    store._atomic_write_json(
        store.state_path / "account.json", {"cash": 3.0, "last_update": "20261102"}
    )
    manifest = {
        "validated": True,
        "rollback_date": "20261030",
        "engine_state_sha256": hashlib.sha256(b"v2").hexdigest(),
        "account_sha256": "rollback-day-hash",
    }
    store._atomic_write_json(store.state_path / "rollback_manifest.json", manifest)
    with pytest.raises(RuntimeError, match="后续日期缺 legacy 运行标记"):
        entrypoints.assert_legacy_rollback_allowed(store)
    store._atomic_write_json(store.runs_path / "t1_20261102.json", {"status": "ok"})
    entrypoints.assert_legacy_rollback_allowed(store)


def test_complete_generation_rejects_half_commit(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    raw = dumps_blob({"fields": {}, "paper_generation": {"trade_date": "20261030", "run_kind": "t1"}})
    store._atomic_write_bytes(store.state_path / "engine_state.bin", raw)
    with pytest.raises(RuntimeError, match="半提交代"):
        entrypoints.assert_complete_generation(store)


def test_complete_generation_accepts_published_run_marker(tmp_path: Path) -> None:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    raw = dumps_blob({"fields": {}, "paper_generation": {"trade_date": "20261030", "run_kind": "t1"}})
    store._atomic_write_bytes(store.state_path / "engine_state.bin", raw)
    store._atomic_write_json(store.runs_path / "t1_20261030.json", {"status": "ok"})
    entrypoints.assert_complete_generation(store)


def test_run_v2_day_rejects_not_ready(monkeypatch) -> None:
    class _Host:
        last_day_result = None

        def run_t1(self, day):  # noqa: ANN001, ANN202
            return None

    monkeypatch.setattr(entrypoints, "create_paper_host", lambda **kwargs: _Host())
    with pytest.raises(RuntimeError, match="未真实驱动"):
        entrypoints.run_v2_day("20261030")


def test_run_v2_day_passes_model_override_to_host(monkeypatch) -> None:
    captured = {}

    class _Result:
        driven = True

    class _Host:
        def __init__(self) -> None:
            self.last_day_result = None

        def run_t1(self, day):  # noqa: ANN001, ANN202
            self.last_day_result = _Result()

    host = _Host()

    def factory(**kwargs):  # noqa: ANN003, ANN202
        captured.update(kwargs)
        return host

    monkeypatch.setattr(entrypoints, "load_paper_config", lambda root: {"model_version": 1})
    monkeypatch.setattr(entrypoints, "create_paper_host", factory)
    entrypoints.run_v2_day("20261030", model_version=24022)
    assert captured["config_flat"]["model_version"] == 24022


def test_run_v2_day_resolves_next_from_authority(monkeypatch) -> None:
    """`trade-date next` 恢复 legacy 语义：权威最后处理日之后的下一交易日。"""
    calls = []

    class _Store:
        def get_authority_last_date(self):  # noqa: ANN202
            return "20261030"

    class _Result:
        driven = True

    class _Host:
        store = _Store()
        _calendar_strs = ["20261029", "20261030", "20261102", "20261103"]

        def __init__(self) -> None:
            self.last_day_result = None

        def _next_trade_date(self, day):  # noqa: ANN001, ANN202
            return next((item for item in self._calendar_strs if item > day), None)

        def run_t1(self, day):  # noqa: ANN001, ANN202
            calls.append(day)
            self.last_day_result = _Result()

    monkeypatch.setattr(entrypoints, "create_paper_host", lambda **kwargs: _Host())
    result = entrypoints.run_v2_day("next")
    assert calls == ["20261102"] and result.driven is True


def test_resolve_next_without_authority_uses_first_open_day_from_today() -> None:
    """reset-t0 后无权威处理日：next 回退到给定今日起的最近开市日。"""

    class _Store:
        def get_authority_last_date(self):  # noqa: ANN202
            return None

    class _Host:
        store = _Store()
        _calendar_strs = ["20261208", "20261209", "20261210"]

        def _next_trade_date(self, day):  # noqa: ANN001, ANN202
            raise AssertionError("无权威时不应查询下一交易日")

    assert entrypoints._resolve_next_requested_day(_Host(), today="20261209") == "20261209"


def test_run_v2_day_next_requires_calendar_coverage(monkeypatch) -> None:
    class _Store:
        def get_authority_last_date(self):  # noqa: ANN202
            return "20261231"

    class _Host:
        store = _Store()
        _calendar_strs = ["20261230", "20261231"]

        def _next_trade_date(self, day):  # noqa: ANN001, ANN202
            return None

        def run_t1(self, day):  # noqa: ANN001, ANN202
            raise AssertionError("不应驱动")

    monkeypatch.setattr(entrypoints, "create_paper_host", lambda **kwargs: _Host())
    with pytest.raises(RuntimeError, match="无法解析"):
        entrypoints.run_v2_day("next")


def test_production_switch_requires_explicit_authorization(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="显式授权"):
        entrypoints.assert_production_switch_allowed(tmp_path, authorized=False)


def test_production_switch_rejects_unpassed_gates(tmp_path: Path) -> None:
    (tmp_path / "closeout_status.json").write_text(
        json.dumps({"gates": {"gate1": "PASS", "gate5": "FAIL", "gate6": "PASS", "gate7": "PASS"}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="gate5"):
        entrypoints.assert_production_switch_allowed(tmp_path, authorized=True)


def test_production_switch_accepts_all_required_gates(tmp_path: Path) -> None:
    (tmp_path / "closeout_status.json").write_text(
        json.dumps(
            {
                "verdict": "READY_FOR_FINAL_AUTHORIZATION",
                "gates": {
                    name: "PASS"
                    for name in ("gate1", "gate5", "gate6", "gate7", "gate8")
                },
                "statuses": {"technical_conditions_ready": True},
                "blocked_reasons": [],
            }
        ),
        encoding="utf-8",
    )
    entrypoints.assert_production_switch_allowed(tmp_path, authorized=True)


def test_production_switch_rejects_gate8_blocked(tmp_path: Path) -> None:
    (tmp_path / "closeout_status.json").write_text(
        json.dumps(
            {
                "verdict": "BLOCKED",
                "gates": {
                    "gate1": "PASS", "gate5": "PASS", "gate6": "PASS",
                    "gate7": "PASS", "gate8": "BLOCKED",
                },
                "statuses": {"technical_conditions_ready": False},
                "blocked_reasons": ["gate8"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="gate8"):
        entrypoints.assert_production_switch_allowed(tmp_path, authorized=True)
