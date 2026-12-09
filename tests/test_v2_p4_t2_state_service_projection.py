# -*- coding: utf-8 -*-
"""v2 手工调整 / 重置服务的投影日期契约。

回归背景（2026-12-09）：`reset-t0` 传入的是「操作日期」（当天，如 20261209），
而权威 `portfolio_values` 可能停在更早的业务日（如 20261102）。若把操作日期写进
`account.json` 的 `last_update`，下一次 `check_consistency` 会判定「投影晚于权威
（冲突形态）」并 fail-fast，使日跑永久无法推进。投影日期必须取权威最后处理日。
"""

from types import SimpleNamespace

import pytest

from src.lazybull.v2.hosts.paper import state_service
from src.lazybull.v2.hosts.paper.config_adapter import PaperHostError


class _StoreStub:
    def __init__(self, tmp_path, authority_date):
        self.state_path = tmp_path
        self._authority_date = authority_date
        self.written = {}

    def repair_projections(self):
        return []

    def get_authority_last_date(self):
        return self._authority_date

    def _atomic_write_bytes(self, path, data):
        self.written[path.name] = data

    def _atomic_write_json(self, path, payload, indent=None):
        self.written[path.name] = payload


class _HostStub:
    def _ensure_generation_complete(self, trade_date):
        return None


def _patch_dependencies(monkeypatch, host):
    monkeypatch.setattr(state_service, "state_to_blob", lambda state: {})
    monkeypatch.setattr(state_service, "dumps_blob", lambda blob: b"blob")
    monkeypatch.setattr(state_service, "create_paper_host", lambda **kwargs: host)
    monkeypatch.setattr(
        state_service,
        "build_account_projection",
        lambda capital, positions, date: {"last_update": date},
    )


def test_commit_state_uses_authority_date_not_operation_date(monkeypatch, tmp_path):
    """投影 last_update 取权威最后处理日，而非 reset-t0 传入的当天。"""
    _patch_dependencies(monkeypatch, _HostStub())
    store = _StoreStub(tmp_path, "20261102")
    state = SimpleNamespace(current_capital=1000000.0, positions={})
    blob = {"paper_generation": {"trade_date": "20261102"}}

    account = state_service._commit_state(store, blob, state, trade_date="20261209", data_root=None)

    assert account["last_update"] == "20261102"
    assert store.written["account.json"]["last_update"] == "20261102"


def test_commit_state_falls_back_to_empty_when_no_authority(monkeypatch, tmp_path):
    """空权威（尚未处理任何业务日）时投影日期留空，与 repair_projections 同口径。"""
    _patch_dependencies(monkeypatch, _HostStub())
    store = _StoreStub(tmp_path, None)
    state = SimpleNamespace(current_capital=1000000.0, positions={})
    blob = {"paper_generation": {"trade_date": "20261209"}}

    account = state_service._commit_state(store, blob, state, trade_date="20261209", data_root=None)

    assert account["last_update"] == ""


def test_commit_state_rejects_missing_generation(monkeypatch, tmp_path):
    """缺 paper_generation 的权威快照仍须 fail-fast（身份不可丢失）。"""
    _patch_dependencies(monkeypatch, _HostStub())
    store = _StoreStub(tmp_path, "20261102")
    state = SimpleNamespace(current_capital=1000000.0, positions={})

    with pytest.raises(PaperHostError):
        state_service._commit_state(store, {}, state, trade_date="20261209", data_root=None)
