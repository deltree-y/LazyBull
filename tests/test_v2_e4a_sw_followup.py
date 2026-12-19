"""E4-A 固定 r3 补验，只用合成证据与假客户端。"""

from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from scripts.v2_p7 import e4a_sw_artifacts as artifacts
from scripts.v2_p7 import e4a_sw_attribution as attribution
from scripts.v2_p7 import e4a_sw_followup as followup
from scripts.v2_p7 import e4a_sw_followup_inputs as inputs
from scripts.v2_p7.e4a_sw_source import pin_inputs

KEY = "000001.SZ"
LATE = pd.Timestamp("2026-12-21T16:00:00+08:00")


def quote(day: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts_code": [KEY],
            "trade_date": [day],
            "list_days": [100],
            **{flag: [int(flag == "tradable")] for flag in inputs.FLAGS},
        }
    )


def test_future_quote_and_fixed_calendar(tmp_path: Path) -> None:
    root = tmp_path / "data"
    path = root / "clean/daily/2026-12-21.parquet"
    path.parent.mkdir(parents=True)
    quote(inputs.E).to_parquet(path, index=False)
    parent = tmp_path / inputs.PARENT
    artifacts.write_json(parent / "capture.json", {"observed_at": inputs.OBSERVED_AT})
    clock = followup._fixed_clock(parent, {"D": inputs.D}, [inputs.D, inputs.PRE, inputs.E])
    digest = pin_inputs([path])[path]
    before = inputs.capture_quote(root, tmp_path / "early", inputs.E, clock.observed)
    assert before["state"] == "before_close"
    assert not (tmp_path / "early").exists()
    artifacts.write_json(
        root / f"features/value_daily_ready/{inputs.E}.json",
        {"day": inputs.E, "daily_identities": {"clean/daily/2026-12-21.parquet": digest}},
    )
    run = tmp_path / "late"
    result = inputs.capture_quote(root, run, inputs.E, LATE)
    assert result["receipt_state"] == "verified"
    assert clock.observed.isoformat() == inputs.OBSERVED_AT and clock.checkpoint == inputs.E
    assert_frame_equal(
        pd.read_parquet(run / result["path"]), quote(inputs.E)[artifacts.QUOTE_FIELDS]
    )


def test_bad_receipt_blocks(tmp_path: Path) -> None:
    root = tmp_path / "data"
    artifacts.write_frame(root / "clean/daily/2026-12-21.parquet", quote(inputs.E))
    artifacts.write_json(root / f"features/value_daily_ready/{inputs.E}.json", {"day": inputs.E})
    with pytest.raises(ValueError, match="回执"):
        inputs.capture_quote(root, tmp_path / "run", inputs.E, LATE)


@pytest.mark.parametrize(
    "delist_date,listing_state",
    [
        (None, "unresolved"),
        ("20270101", "listed_by_day"),
        ("20261201", "delisted_by_day"),
    ],
)
def test_listing_name_and_date(delist_date: str | None, listing_state: str) -> None:
    frame = pd.DataFrame(
        [[KEY, "退市示例", "主板", "D", "20100101", delist_date]], columns=inputs.STATUS_FIELDS
    )
    result = attribution.listing_at(frame, inputs.PRE, quote(inputs.PRE).iloc[:0])
    assert result.listing_state.item() == listing_state
    if listing_state == "delisted_by_day":
        assert attribution.listing_at(frame, inputs.PRE, quote(inputs.PRE)).date_conflict.item()


def test_missing_interface_carry_and_version_keys() -> None:
    retained = "000002.SZ"
    index = pd.Index([KEY, retained], name="ts_code")
    old = pd.DataFrame({field: ["old", "old"] for field in attribution.FIELDS}, index=index)
    old = old.assign(sw_version="SW2014", industry_finance_state="non_financial")
    source = old.copy()
    source.loc[KEY] = None
    source.loc[retained, ["sw_version", "sw_l1_code", "l2_name"]] = ["SW2021", "new", "新名称"]
    view = old.copy()
    members = pd.DataFrame(
        {
            "ts_code": [retained],
            "mapping_state": ["mapped"],
            "vendor_in_date": ["20221111"],
            "name": ["示例"],
        }
    )
    stock = pd.DataFrame({"ts_code": list(index), "market": ["主板", "主板"]})
    detail = attribution.comparison(
        {"old": old, "source": source, "view": view}, members, quote(inputs.E), stock, inputs.E, "E"
    )
    absent = detail.loc[detail.ts_code.eq(KEY)].iloc[0]
    assert absent.carried_forward and absent.view_equal and not absent.source_observed
    listing = pd.DataFrame({"day": inputs.E, "ts_code": list(index), "listing_state": "unresolved"})
    coverage, ledger = attribution.coverage(detail, listing)
    counts = coverage.loc[coverage.scope.eq("union") & coverage.metric.eq("ind_code")]
    assert counts.source_observed.tolist() == [1, 1]
    assert counts.view_known.tolist() == [2, 2]
    assert counts.both_known.tolist() == [1, 2]
    assert counts.lower_numerator.tolist() == [1, 2]
    assert counts.upper_numerator.tolist() == [2, 2]
    assert not ledger.empty
    decisions = pd.DataFrame(
        {"ts_code": [retained], "state": ["unchanged"], "old_version": ["SW2014"]}
    )
    kept = attribution.retention(detail, decisions, detail)
    assert kept.source_names_changed.item() and not kept.view_names_changed.item()
    detail.loc[detail.ts_code.eq(retained), "view_sw_l1_code"] = "migrated"
    with pytest.raises(AssertionError):
        attribution.retention(detail, decisions, detail)


@pytest.mark.parametrize("conflict", [False, True])
def test_status_pages_and_conflict(tmp_path: Path, conflict: bool) -> None:
    class FakeClient:
        def query(self, api_name: str, **kwargs: str | int) -> pd.DataFrame:
            assert api_name == "stock_basic" and kwargs["fields"] == ",".join(inputs.STATUS_FIELDS)
            status, offset = kwargs["list_status"], kwargs["offset"]
            keys = {"L": KEY, "D": KEY if conflict else "000002.SZ", "P": "000003.SZ"}
            row = [keys[status], "示例", "主板", status, "20100101", None]
            return pd.DataFrame([row] if offset == 0 else [], columns=inputs.STATUS_FIELDS)

    package = inputs.status_package(tmp_path, FakeClient(), lambda: LATE)
    rows, conflicts, facts = inputs.read_status(tmp_path, package)
    assert all(r["page_rows"] == [1, 0] and r["offsets"] == [0, 1] for r in package["receipts"])
    assert facts["complete"] and facts["blocked"] is conflict
    assert len(rows) == (1 if conflict else 3)
    assert len(conflicts) == (2 if conflict else 0)
    assert conflicts.cross_range.sum() == (2 if conflict else 0)


def test_completed_empty_range_and_isolated_key(tmp_path: Path) -> None:
    class FakeClient:
        def query(self, api_name: str, **kwargs: str | int) -> pd.DataFrame:
            status = kwargs["list_status"]
            sample = {
                "L": [[KEY, "甲", "主板", "L", "20100101", None]],
                "D": [
                    ["000002.SZ", "乙", "主板", "D", "20100102", "20240101"],
                    ["T600018.SH", "丙", None, "D", "19990101", "20060101"],
                ],
                "P": [],
            }
            return pd.DataFrame(
                sample[status] if kwargs["offset"] == 0 else [], columns=inputs.STATUS_FIELDS
            )

    package = inputs.status_package(tmp_path, FakeClient(), lambda: LATE)
    rows, isolated, facts = inputs.read_status(tmp_path, package)
    assert facts["complete"] and not facts["blocked"]
    assert facts["empty_completed_ranges"] == ["P"]
    assert isolated.ts_code.tolist() == ["T600018.SH"] and len(rows) == 2
    _, _, legacy = inputs.read_status(tmp_path, package, rules_version=1)
    assert legacy["blocked"] and not legacy["complete"]


def test_replay_and_status_reuse_keep_parent_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "temp").mkdir()
    parent = artifacts.evidence_dir(tmp_path, inputs.PARENT)
    frozen_file = parent / "manifest.json"
    artifacts.write_json(frozen_file, {"parent": True})
    original = frozen_file.read_bytes()
    monkeypatch.setattr(inputs, "PARENT_SHA", pin_inputs([frozen_file])[frozen_file])
    monkeypatch.setattr(artifacts, "verify", lambda path: {"parent": path.name})
    monkeypatch.setattr(followup, "_now", lambda: pd.Timestamp(inputs.OBSERVED_AT))
    calls = []

    def fake_fetch(run: Path, now: object) -> dict:
        calls.append(run.name)
        artifacts.write_json(run / "status/L.json", {"stub": True})
        return {"receipts": [], "failures": []}

    def calculate(*args: object) -> tuple[dict, dict]:
        return (
            {
                name.removesuffix(".parquet"): pd.DataFrame({"value": [1]})
                for name in followup.REQUIRED
                if name.endswith(".parquet")
            },
            {"verdict": {"status": "needs_evidence"}, "checks": {}, "parent_verdict": {}},
        )

    monkeypatch.setattr(inputs, "fetch_status", fake_fetch)
    monkeypatch.setattr(followup, "_calculate", calculate)
    first, second = (artifacts.evidence_dir(tmp_path, name) for name in ("first", "second"))
    followup.new_run(tmp_path, first, None)
    manifest = followup._verify(first)
    followup.replay(tmp_path, first)
    followup.new_run(tmp_path, second, "first")
    assert calls == ["first"] and followup._verify(first) == manifest
    assert frozen_file.read_bytes() == original
    assert (second / "status/L.json").read_bytes() == (first / "status/L.json").read_bytes()
    (first / "coverage.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="摘要"):
        followup.replay(tmp_path, first)
    frozen_file.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="父清单"):
        inputs.verify_parent(tmp_path)
