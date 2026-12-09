"""A 袖第三轮的公告时钟和版本测试，使用隔离样本。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a_v2_baseline_repair_accounts import check_daily
from scripts.v2_p7.a_v2_step0_r3_events import (
    EventState,
    choose_revisions,
    timestamp_index,
    with_availability,
)
from scripts.v2_p7.a_v2_step0_r3_finance import sparse_fields
from scripts.v2_p7.a_v2_step0_r3_fit import compare_matrices, decision, overlay, row_matrix
from scripts.v2_p7.a_v2_step0_r3_store import cached_label_consumer
from src.lazybull.v2.store import label_refresh
from src.lazybull.v2.train import data_adapter


def test_close_and_date_only_availability() -> None:
    days = timestamp_index(["20190429", "20190430", "20190506", "20190507"])
    frame = pd.DataFrame(
        {
            "ann_date": ["20190430", "20190430", "20190430", "20190505"],
            "timestamp": [None, "2019-04-30 14:59:59", "2019-04-30 15:00:01", None],
        }
    )
    result = with_availability(frame, "ann_date", days, "timestamp")
    assert result["_first"].dt.strftime("%Y%m%d").tolist() == [
        "20190506",
        "20190430",
        "20190506",
        "20190506",
    ]


def test_late_revision_keeps_latest_report_and_fills_only_on_release() -> None:
    days = timestamp_index(["20190429", "20190430", "20190506", "20190507", "20190508"])
    frame = pd.DataFrame(
        {
            "ts_code": ["A"] * 4,
            "ann_date": ["20190428", "20190430", "20190506", "20190507"],
            "end_date": ["20181231", "20190331", "20181231", "20190331"],
            "a": [10.0, 20.0, 100.0, 22.0],
            "b": [1.0, np.nan, 2.0, 3.0],
            "update_flag": ["1"] * 4,
            "_ambiguity": [False] * 4,
        }
    )
    prepared = with_availability(frame, "ann_date", days)
    event = EventState(prepared)
    state = sparse_fields(prepared, ["a", "b"])
    keys = pd.Index(["A"], name="ts_code")
    assert state.at(days[1], keys).loc["A", ["a", "b"]].tolist() == [10.0, 1.0]
    assert state.at(days[2], keys).loc["A", ["a", "b"]].tolist() == [20.0, 1.0]
    assert state.at(days[3], keys).loc["A", ["a", "b"]].tolist() == [20.0, 2.0]
    assert state.at(days[4], keys).loc["A", ["a", "b"]].tolist() == [22.0, 3.0]
    assert event.at(days[3], keys).at["A", "a"] == 20.0


def test_ambiguous_revision_preserves_verifiable_fields() -> None:
    raw = pd.DataFrame(
        {
            "ts_code": ["A"] * 3,
            "ann_date": ["20200101"] * 3,
            "end_date": ["20191231"] * 3,
            "update_flag": ["0", "1", "1"],
            "a": [7.0, 8.0, 9.0],
            "b": [0.0, 1.0, 1.0],
        }
    )
    value = choose_revisions(raw, ["a", "b"], "ann_date").iloc[0]
    assert value["update_flag"] == "1" and value["_ambiguity"]
    assert pd.isna(value["a"]) and value["b"] == 1.0


def test_matrix_uses_real_value_and_missing_position_for_refit(tmp_path) -> None:
    keys = pd.DataFrame({"trade_date": ["20190401", "20190401"], "ts_code": ["B", "A"]})
    old = pd.DataFrame({"event": np.array([np.nan, 1.0], dtype="float32")})
    new = pd.DataFrame({"event": np.array([0.5, 1.0], dtype="float32")})
    labels = pd.Series([0.1, 0.2], dtype="float32")
    old_path, new_path = tmp_path / "old.parquet", tmp_path / "new.parquet"
    old_meta = row_matrix(old_path, old, keys, labels)
    new_meta = row_matrix(new_path, new, keys, labels)
    compared = compare_matrices(old_path, new_path, old_meta, new_meta)
    assert compared["first"]["ts_code"] == "B" and compared["first"]["new"] == 0.5
    assert compared["missing_changes_by_column"] == {"event": 1, "_label": 0}
    before = {"fit": old_meta, "early_stop": old_meta, "config": {}, "upstream": {"hash": "a"}}
    after = {**before, "early_stop": new_meta}
    assert decision(before, after, [{"input": {"hash": "a"}}])[0] == "refit"
    assert decision(before, before, [{"input": {"hash": "a"}}])[0] == "reuse"
    assert decision(before, before, [{"input": {"hash": "b"}}])[0] == "refit"


def test_overlay_preserves_original_domain_labels_and_order() -> None:
    source = pd.DataFrame(
        {"trade_date": ["20190401"] * 3, "ts_code": ["A", "B", "C"], "event": [2.0, 4.0, 5.0]}
    )
    original = pd.DataFrame(
        {
            "trade_date": ["20190401"] * 2,
            "ts_code": ["B", "A"],
            "event": [3.0, np.nan],
            "label": [9.0, 7.0],
        }
    )
    corrected = overlay(original, source.set_index(["trade_date", "ts_code"]), ["event"])
    assert corrected[["ts_code", "event", "label"]].to_numpy().tolist() == [
        ["B", 4.0, 9.0],
        ["A", 2.0, 7.0],
    ]
    assert pd.isna(original.loc[1, "event"])
    partial = overlay(original, source.iloc[1:].set_index(["trade_date", "ts_code"]), ["event"])
    assert pd.isna(partial.loc[1, "event"]) and partial.loc[1, "label"] == 7.0


def test_account_equity_conservation() -> None:
    inputs = SimpleNamespace(anchor="20190329", calendar=["20190401"])
    daily = [
        {
            "trade_date": "20190329",
            "cash": 100,
            "total_value": 100,
            "market_value": 0,
            "receivable": 0,
        },
        {
            "trade_date": "20190401",
            "cash": 25,
            "total_value": 101,
            "market_value": 70,
            "receivable": 6,
        },
    ]
    check_daily(daily, inputs, 100)
    daily[1]["receivable"] = 5
    with pytest.raises(ValueError, match="守恒"):
        check_daily(daily, inputs, 100)


def test_label_readiness_reuse_validates_original_file_digest(tmp_path, monkeypatch) -> None:
    store = SimpleNamespace()
    label = tmp_path / "label.parquet"
    panel = tmp_path / "panel.parquet"
    sample = pd.DataFrame({"trade_date": ["20190401"], "label_value": [1.0]})
    sample.to_parquet(label)
    panel.write_text("panel", encoding="utf-8")
    from scripts.v2_p7.a_v2_baseline_fit import file_sha

    visits = []

    def validate(*args, **kwargs):
        visits.append(args[1])
        return {"output_fingerprints": {"label": file_sha(label)}}, {"label": sample}

    monkeypatch.setattr(data_adapter, "validate_label_day_readiness_and_collect", validate)
    monkeypatch.setattr(label_refresh, "PANEL_GROUPS", {"core": []})
    monkeypatch.setattr(label_refresh, "_LABEL_NAMES", ["label"])
    monkeypatch.setattr(label_refresh, "_label_path", lambda *args: label)
    monkeypatch.setattr(label_refresh, "_panel_partition_path", lambda *args: ("panel", panel))
    from_cache = cached_label_consumer(store, tmp_path / "receipts", file_sha)
    for _ in range(2):
        _, frames = from_cache(store, "20190401", consumer=True, input_watermark="20190506")
        pd.testing.assert_frame_equal(frames["label"], sample)
    assert visits == ["20190401"]
    sample.assign(label_value=2.0).to_parquet(label)
    with pytest.raises(ValueError, match="散列变化"):
        from_cache(store, "20190401", consumer=True, input_watermark="20190506")
