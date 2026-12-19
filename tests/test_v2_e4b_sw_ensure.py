"""原日更入口穿透正式翻页、落盘、重启和同日降级恢复。"""

import json

import pandas as pd
import pytest
import requests

from src.lazybull.data import ensure, structured_sync
from src.lazybull.data.sw_store import READY, STORE
from src.lazybull.data.sw_views import resolve_view
from src.lazybull.v2.store import panel_builder
from test_v2_e4b_sw_source import FRIDAY, Client, make_root


@pytest.fixture
def ready(tmp_path, monkeypatch):
    make_root(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("接管日更访问了申万官网")

    monkeypatch.setattr("src.lazybull.data.sw_industry_pit.fetch_history_raw", forbidden)
    monkeypatch.setattr(structured_sync, "extend_calendar", lambda *args: None)
    monkeypatch.setattr(ensure, "_ensure_value_history", lambda *args: ({}, {}))
    monkeypatch.setattr(structured_sync, "event_start", lambda storage, family, day: "20990101")
    monkeypatch.setattr(structured_sync, "sync_event", lambda *args: 0)
    monkeypatch.setattr(structured_sync, "daily_identities", lambda *args: {"stable": "fixture"})
    built = []
    monkeypatch.setattr(
        panel_builder,
        "build_value_base",
        lambda root, day, **options: built.append((root, day, options)),
    )
    return built


def run(root, day, client, stamp=FRIDAY):
    return ensure.ensure_value_day(root, day, client, industry_now=lambda: pd.Timestamp(stamp))


def test_existing_receipt_and_restarted_next_day(tmp_path, ready):
    friday = Client()
    path = run(tmp_path, "20261218", friday)
    assert [(day, opts) for _, day, opts in ready] == [("20261218", {})]
    raw = path.read_bytes()
    record = json.loads(raw)
    assert set(record) == {
        "day",
        "daily",
        "history",
        "announcements",
        "industry",
        "checked_at",
        "observed_revisions",
        "daily_identities",
    }
    assert record["industry"]["status"] == "success"
    assert resolve_view(tmp_path, "20261218").groups().loc["300480.SZ", "ind_code"] == "270109"
    other = Client()
    run(tmp_path, "20261218", other)
    assert path.read_bytes() == raw and other.calls == []
    monday = run(tmp_path, "20261221", other, "2026-12-21T16:00:01+08:00")
    assert monday.exists() and other.calls
    assert ready[-1][2]["industry_view"].groups().loc["300480.SZ", "ind_code"] == "270108"
    assert resolve_view(tmp_path, "20261218").groups().loc["300480.SZ", "ind_code"] == "270109"
    assert resolve_view(tmp_path, "20261221").groups().loc["302132.SZ", "ind_code"] == "270109"


def test_receipt_failure_then_no_second_issuance(tmp_path, ready, monkeypatch):
    client = Client()
    original = ensure._write_value_receipt

    def abort(*args):
        raise OSError("整日回执前中断")

    monkeypatch.setattr(ensure, "_write_value_receipt", abort)
    with pytest.raises(OSError, match="整日回执前中断"):
        run(tmp_path, "20261218", client)
    assert (tmp_path / STORE / "HEAD.json").exists()
    calls = len(client.calls)
    monkeypatch.setattr(ensure, "_write_value_receipt", original)
    assert run(tmp_path, "20261218", client).exists()
    assert len(client.calls) == calls


def test_current_unproven_infer_uses_pinned_a20_cache(tmp_path, ready, monkeypatch):
    client = Client()
    run(tmp_path, "20261218", client)
    legacy = tmp_path / "features/cs_infer/20261221.parquet"
    legacy.parent.mkdir()
    pd.DataFrame({"ts_code": ["300480.SZ"], "ret_1": [9.0]}).to_parquet(legacy, index=False)
    original = legacy.read_bytes()

    def build(root, day, *, industry_view, replace_infer):
        assert replace_infer
        digest = industry_view.visible_digest
        path = root / "features/a20_base/sw" / day / f"{digest}.parquet"
        path.parent.mkdir(parents=True)
        frame = pd.DataFrame({"trade_date": [day], "ts_code": ["300480.SZ"], "ret_1": [2.0]})
        frame.attrs["sw_visible_digest"] = digest
        frame.to_parquet(path, index=False)
        return path

    monkeypatch.setattr(panel_builder, "build_value_base", build)
    result = run(tmp_path, "20261221", client, "2026-12-21T16:00:01+08:00")
    ref = json.loads(result.read_bytes())["industry"]["base_feature_ref"]
    assert legacy.read_bytes() == original and (tmp_path / ref["path"]).is_file()
    from src.lazybull.features.builder.value_section import _baseline_fields

    index = pd.Index(["300480.SZ"], name="ts_code")
    inputs = _baseline_fields(tmp_path, "20261221", pd.DataFrame(index=index), ["ret_1"])
    assert inputs.loc["300480.SZ", "ret_1"] == 2.0


def test_degraded_retry_preserves_published_date(tmp_path, ready):
    client = Client()
    client.error = requests.Timeout("fixture")
    day = run(tmp_path, "20261218", client)
    raw = day.read_bytes()
    metadata = json.loads(raw)["industry"]
    assert metadata["status"] == "degraded" and metadata["last_success_at"] is None
    assert not (tmp_path / STORE / "HEAD.json").exists()
    client.error = None
    run(tmp_path, "20261218", client, "2026-12-18T16:00:01+08:00")
    assert day.read_bytes() == raw
    assert resolve_view(tmp_path, "20261218").groups().loc["300480.SZ", "ind_code"] == "270109"
    assert resolve_view(tmp_path, "20261221").groups().loc["300480.SZ", "ind_code"] == "270108"


def test_historical_target_uses_no_today_industry_and_frozen_cs_blocks(tmp_path, ready):
    day = "20261218"
    folder = tmp_path / "features/cs_infer"
    folder.mkdir(parents=True)
    pd.DataFrame({"ts_code": ["300480.SZ"]}).to_parquet(folder / f"{day}.parquet")
    client = Client()
    run(tmp_path, day, client, "2026-12-21T16:00:01+08:00")
    assert client.calls == [] and ready == []
    (tmp_path / READY / f"{day}.json").unlink()
    run(tmp_path, day, client)
    pd.DataFrame({"ts_code": ["300480.SZ"]}).to_parquet(folder / "20261221.parquet")
    with pytest.raises(ValueError, match="20261221.*不可覆盖"):
        run(tmp_path, "20261221", client, "2026-12-22T16:00:01+08:00")
    assert not (tmp_path / READY / "20261221.json").exists()
