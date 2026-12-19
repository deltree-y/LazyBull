"""隔离根测试申万发布点、指针与恢复。"""

import json

import pandas as pd
import pytest

from src.lazybull.data import sw_store, sw_sync
from src.lazybull.data.sw_views import resolve_view, validate_receipt
from src.lazybull.v2.store.write_lock import _WriteLock
from test_v2_e4b_sw_source import DAYS, FRIDAY, Client, make_root


def update(root, client, day="20261218", stamp=FRIDAY):
    return sw_sync.sync_day(root, client, day=day, sessions=DAYS, now=lambda: pd.Timestamp(stamp))


def test_missing_base_is_not_bootstrapped(tmp_path):
    client = Client()
    with pytest.raises(FileNotFoundError, match="sw_industry_history"):
        update(tmp_path, client)
    assert client.calls == []


def test_baseline_changed_during_freeze(tmp_path, monkeypatch):
    make_root(tmp_path)
    actual = sw_store.atomic_write

    def fault(path, payload):
        actual(path, payload)
        if path.name == "sw_industry_history.parquet":
            (tmp_path / "raw" / path.name).write_bytes(b"changed")

    monkeypatch.setattr(sw_store, "atomic_write", fault)
    with pytest.raises(ValueError, match="预期"):
        update(tmp_path, Client())
    assert not (tmp_path / sw_store.STORE / "base.json").exists()


def test_failure_before_and_after_head_then_recovery(tmp_path, monkeypatch):
    make_root(tmp_path)
    client = Client()
    actual = sw_sync.publish_head

    def fail(*args):
        raise OSError("指针前中断")

    monkeypatch.setattr(sw_sync, "publish_head", fail)
    with pytest.raises(OSError, match="指针前中断"):
        update(tmp_path, client)
    assert resolve_view(tmp_path, "20261221").groups().loc["300480.SZ", "ind_code"] == "270109"
    monkeypatch.setattr(sw_sync, "publish_head", actual)
    first = update(tmp_path, client)
    assert first["status"] == "success"
    calls = list(client.calls)
    second = update(tmp_path, client)
    assert second == first and client.calls == calls
    ref = first["view_ref"]["generation_ref"]
    events_path = tmp_path / ref["path"]
    manifest = json.loads(events_path.read_bytes())
    events = pd.read_parquet(tmp_path / manifest["files"]["events"]["path"])
    assert events.ts_code.is_unique and len(events) == 2


def test_corrupt_head_preserves_independent_day_and_restores(tmp_path):
    make_root(tmp_path)
    result = update(tmp_path, Client())
    receipt = tmp_path / sw_store.READY / "20261218.json"
    receipt.write_text(json.dumps({"day": "20261218", "industry": result}), encoding="utf-8")
    saved = receipt.read_bytes()
    pointer = tmp_path / sw_store.STORE / "HEAD.json"
    backup = pointer.read_bytes()
    pointer.write_bytes(b"{broken")
    assert resolve_view(tmp_path, "20261218").visible_digest == result["visible_digest"]
    with pytest.raises(ValueError, match="HEAD"):
        resolve_view(tmp_path, "20261221")
    with _WriteLock(tmp_path / sw_store.READY / ".write.lock"):
        sw_store.atomic_write(pointer, backup)
        validate_receipt(tmp_path, "20261218", result)
    assert receipt.read_bytes() == saved
    assert resolve_view(tmp_path, "20261221").groups().loc["300480.SZ", "ind_code"] == "270108"


def test_bad_display_and_escape(tmp_path):
    make_root(tmp_path)
    result = update(tmp_path, Client())
    (tmp_path / result["display_ref"]["path"]).write_bytes(b"different")
    with pytest.raises(ValueError, match="预期"):
        validate_receipt(tmp_path, "20261218", result)
    with pytest.raises(ValueError, match="路径"):
        sw_store.safe_path(tmp_path, "raw/../escaped.parquet")


def test_waiting_for_calendar_then_resolve_without_repeat_request(tmp_path):
    make_root(tmp_path)
    client = Client()
    stamp = pd.Timestamp(FRIDAY)
    sw_sync.sync_day(tmp_path, client, day="20261218", sessions=DAYS[:2], now=lambda: stamp)
    before = len(client.calls)
    assert "302132.SZ" not in resolve_view(tmp_path, "20261221").groups().index
    update(tmp_path, client)
    assert len(client.calls) == before
    assert resolve_view(tmp_path, "20261221").groups().loc["302132.SZ", "ind_code"] == "270109"


def test_old_tool_rejects_before_download(tmp_path, monkeypatch):
    from scripts import download_sw_industry_history as tool
    from types import SimpleNamespace

    make_root(tmp_path)
    update(tmp_path, Client())
    monkeypatch.setattr(
        "sys.argv", ["download_sw_industry_history.py", "--force", "--skip-tushare"]
    )
    monkeypatch.setattr(tool, "setup_logger", lambda: None)
    monkeypatch.setattr(tool, "Storage", lambda: SimpleNamespace(raw_path=tmp_path / "raw"))
    monkeypatch.setattr(tool, "fetch_history_raw", lambda: pytest.fail("旧官网路径被调用"))
    with pytest.raises(ValueError, match="冻结原件禁止"):
        tool.main()


def test_competing_writer_rejected(tmp_path):
    path = tmp_path / sw_store.READY / ".write.lock"
    with _WriteLock(path), pytest.raises(RuntimeError, match="写锁已被持有"):
        with _WriteLock(path):
            pytest.fail("第二写者取得写锁")
