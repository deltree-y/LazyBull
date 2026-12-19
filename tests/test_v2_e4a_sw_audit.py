"""证据目录、真实形状的合成链路及异常上下界。"""

from pathlib import Path

import pandas as pd
import pytest
from test_v2_e4a_sw_source import CODE_ROWS, Client

from scripts.v2_p7 import e4a_sw_artifacts as artifacts
from scripts.v2_p7 import e4a_sw_audit as audit
from scripts.v2_p7 import e4a_sw_probe as probe
from scripts.v2_p7.e4a_sw_source import pin_inputs
from src.lazybull.common import config
from src.lazybull.data import sw_industry_pit, tushare_client
from src.lazybull.data.market_history import day_path


def test_bounds_and_no_denominator():
    assert audit._bounds(0, 0, 0, 0)["lower"] is None
    bounds = audit._bounds(10, 6, 3, 7)
    assert bounds["complete_case_rate"] == 0.5
    assert bounds["lower"] == 0.3
    assert bounds["upper"] == 0.7
    assert bounds["max_gap"] == 0.4


def test_status_priority():
    stable = {"event_clock_correct": True, "samples": {"x": {"state": "exact"}}}
    assert audit.verdict("complete", stable, [], False)["status"] == "ready_for_review"
    assert audit.verdict("complete", stable, ["gap"], False)["status"] == "needs_evidence"
    assert audit.verdict("needs_evidence", stable, ["gap"], True)["status"] == "blocked"
    assert audit.verdict("blocked", stable, [], False)["status"] == "blocked"
    stable["samples"]["x"]["state"] = "missing_session_or_quote"
    assert audit.verdict("complete", stable, [], False)["status"] == "needs_evidence"


def _fixture(project: Path) -> tuple[Path, list[Path]]:
    root = project / "data"
    (project / "temp").mkdir()
    days = ["20050104", *artifacts.SAMPLES, "20261218", "20261221"]
    calendar = pd.DataFrame({"exchange": "SSE", "cal_date": days, "is_open": 1})
    artifacts.write_frame(root / artifacts.CALENDAR, calendar)
    pd_historical = pd.DataFrame(
        {
            "code6": ["000001", "000002"],
            "in_date": ["20260101", "20260101"],
            "ind_code": ["010101", "010101"],
            "source_updated_at": ["2026-01-01", "2026-01-01"],
        }
    )
    artifacts.write_frame(root / artifacts.REFERENCE[0], pd_historical)
    codes = pd.DataFrame(
        CODE_ROWS, columns=["src", "industry_code", "level", "industry_name", "index_code"]
    )
    codes["industry_code"] = codes.industry_code.str.zfill(6)
    artifacts.write_frame(root / artifacts.REFERENCE[1], codes)
    artifacts.write_frame(
        root / artifacts.STOCK,
        pd.DataFrame(
            {
                "ts_code": ["000001.SZ", "000002.SZ", "920001.BJ"],
                "market": ["主板", "主板", "北交所"],
                "list_date": ["20240101"] * 3,
            }
        ),
    )
    for day in [*artifacts.SAMPLES, "20261218"]:
        artifacts.write_frame(
            day_path(root, "clean/daily", day),
            pd.DataFrame(
                {
                    "ts_code": ["000001.SZ", "000002.SZ"],
                    "trade_date": [day, day],
                    "is_suspended": [0, 0],
                    "is_st": [0, 0],
                    "tradable": [1, 1],
                }
            ),
        )
    quote = day_path(root, "clean/daily", "20261218")
    receipt = root / "features/value_daily_ready/20261218.json"
    artifacts.write_json(
        receipt,
        {
            "day": "20261218",
            "daily_identities": {quote.relative_to(root).as_posix(): pin_inputs([quote])[quote]},
        },
    )
    return root, list(root.rglob("*.parquet")) + [receipt]


def _no_access(*args, **kwargs):
    raise AssertionError("离线执行期间禁止访问网络或生产原件")


def _setup(monkeypatch):
    monkeypatch.setattr(artifacts, "_identities", lambda _project: {"git_head": "fixture"})
    monkeypatch.setattr(probe, "_now", lambda: pd.Timestamp("2026-12-19T14:59:59+08:00"))
    monkeypatch.setattr(tushare_client, "TushareClient", lambda **kwargs: Client())
    monkeypatch.setattr(config, "get_config", _no_config)
    monkeypatch.setattr(sw_industry_pit, "fetch_history_raw", _no_access)


def _no_config():
    return None


def test_live_fixture_replay_and_production_readonly(tmp_path, monkeypatch):
    root, paths = _fixture(tmp_path)
    _setup(monkeypatch)
    original = pin_inputs(paths)
    run = artifacts.evidence_dir(tmp_path, "isolated")
    verdict = probe._new_run(tmp_path, run, live=True)
    assert verdict["status"] == "needs_evidence"
    assert verdict["production_enabled"] is False
    assert pin_inputs(paths) == original
    assert (
        artifacts.read_json(run / "history_check.json")["samples"]["20261218"]["state"] == "exact"
    )
    assert len(pd.read_parquet(run / "deltas.parquet")) == 1
    ledger = pd.read_parquet(run / "exclusion_ledger.parquet")
    summary = pd.read_csv(run / "coverage.csv")
    assert len(ledger) == int(summary.excluded.sum() + summary.unresolved.sum())
    assert set(summary.loc[summary.scope.eq("D_quotes"), "denominator"]) == {2}
    assert set(summary.loc[summary.scope.eq("D_main_board_quotes"), "denominator"]) == {2}
    assert root.exists()
    monkeypatch.setattr(artifacts, "freeze", _no_access)
    monkeypatch.setattr(tushare_client, "TushareClient", _no_access)
    assert probe._replay(tmp_path, run) == verdict
    assert len(list((tmp_path / "temp").glob("*/replay_check.json"))) == 1


def test_tamper_incomplete_and_overwrite(tmp_path, monkeypatch):
    _fixture(tmp_path)
    _setup(monkeypatch)
    run = artifacts.evidence_dir(tmp_path, "isolated")
    probe._new_run(tmp_path, run, live=False)
    assert not (run / "capture.json").exists()
    with pytest.raises(FileExistsError):
        probe._new_run(tmp_path, run, live=False)
    (run / "members.parquet").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="摘要"):
        probe._replay(tmp_path, run)
    (run / "manifest.json").unlink()
    with pytest.raises(ValueError, match="未完成"):
        probe._replay(tmp_path, run)
    with pytest.raises(ValueError, match="run_id"):
        artifacts.evidence_dir(tmp_path, "../outside")


def test_bad_latest_receipt_refuses_to_skip(tmp_path, monkeypatch):
    root, _ = _fixture(tmp_path)
    _setup(monkeypatch)
    artifacts.write_json(
        root / "features/value_daily_ready/20261218.json",
        {
            "day": "20261218",
            "daily_identities": {"clean/daily/2026-12-18.parquet": "invalid"},
        },
    )
    run = artifacts.evidence_dir(tmp_path, "bad_receipt")
    with pytest.raises(ValueError, match="回执损坏"):
        probe._new_run(tmp_path, run, live=False)
    assert artifacts.read_json(run / "verdict.json")["status"] == "blocked"
    assert not (run / "capture.json").exists()


def test_atomic_generation_and_drift(tmp_path):
    (tmp_path / "temp").mkdir()
    assert all(
        value is True for value in probe._fault_check(tmp_path).values() if isinstance(value, bool)
    )
