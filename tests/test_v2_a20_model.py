"""A2.0 使用实际种子求均值，验证事件年龄、时间边界与发布身份。"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.lazybull.features.runtime_disclosures import _event_rows
from src.lazybull.v2.common.model_registry import write_model_manifest
from src.lazybull.v2.common.model_schema import VALUE_FEATURE_CANDIDATES
from src.lazybull.v2.core.signal.ml_signal import MLSignal


class Member:
    def __init__(self, seed):
        self.seed = seed

    def get_params(self):
        return {"random_state": self.seed}

    def predict(self, matrix):
        return matrix["forecast_chg_mid"].to_numpy(dtype="float32") + self.seed


def test_published_ranking_requires_date_and_event_ages():
    members = [Member(s) for s in (61, 82, 42)]
    model = MLSignal(model_version=3)
    model.feature_columns = ["forecast_chg_mid"]
    model.model = SimpleNamespace(models=members)
    model._build_model_input = lambda date, frame: (frame, frame)
    model.model_asof = "20251231"
    frame = pd.DataFrame(
        {
            "trade_date": ["20261028"] * 2,
            "ts_code": ["a", "b"],
            "forecast_chg_mid": [1.0, 2.0],
            "forecast_freshness_days": [2, 4],
        }
    )
    ranked = model.rank("20261028", frame)
    assert ranked.ts_code.tolist() == ["b", "a"]
    assert ranked.seed_42.tolist() == [44.0, 43.0]
    np.testing.assert_array_equal(
        ranked.score, ranked[["seed_61", "seed_82", "seed_42"]].mean(axis=1)
    )
    with pytest.raises(KeyError):
        model.rank("20261028", frame.drop(columns="forecast_freshness_days"))
    with pytest.raises(ValueError, match="晚于"):
        model.rank("20251231", frame)
    with pytest.raises(ValueError, match="主键"):
        model.rank("20261029", frame)
    assert model.rank("20261028", frame.head(0)).empty


def test_event_day_excludes_same_day_and_late_old_period():
    events = pd.DataFrame(
        {
            "ts_code": ["a"] * 3,
            "end_date": ["20260630", "20260331", "20260930"],
            "ann_date": ["20261023", "20261024", "20261026"],
            "value": [7, 2, 9],
        }
    )
    at = _event_rows(events, pd.Index(["a"], name="ts_code"), "20261026", "age")
    assert at.loc["a"].tolist() == [7, 3]


def test_execution_restores_previous_published_board_including_ties():
    signal = MLSignal(model_version=2, top_n=2)
    signal.model_asof = "20261031"
    day = pd.Timestamp("20261104")
    board = pd.DataFrame(
        {"trade_date": ["20261104"] * 3, "ts_code": ["b", "a", "c"], "score": [3.0, 3.0, 1.0]}
    )
    assert signal.generate_ranked(day, [], {"features": board}) == [
        ("b", 3.0),
        ("a", 3.0),
        ("c", 1.0),
    ]
    assert signal.generate(day, [], {"features": board}) == {"b": 3.0, "a": 3.0}
    with pytest.raises(ValueError, match="排序"):
        signal.generate_ranked(day, [], {"features": board.iloc[::-1]})
    with pytest.raises(ValueError, match="排名日"):
        signal.generate_ranked(pd.Timestamp("20261105"), [], {"features": board})


def test_registry_checks_three_files_before_deserializing(tmp_path):
    features = list(VALUE_FEATURE_CANDIDATES)
    meta = {
        "version": 1,
        "model_file": "v1_model.joblib",
        "features_file": "v1_features.json",
        "feature_count": len(features),
        "train_params": {"shared_input": {"clock": "maintenance", "asof": "20261031"}},
    }
    (tmp_path / "v1_metadata.json").write_text(json.dumps(meta), encoding="utf8")
    (tmp_path / "v1_features.json").write_text(json.dumps(features), encoding="utf8")
    weights = tmp_path / "v1_model.joblib"
    weights.write_bytes(b"test weights")
    first = write_model_manifest(tmp_path, 1, "20261031")
    assert first == write_model_manifest(tmp_path, 1, "20261031")
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要不符"):
        MLSignal.from_published(tmp_path)
    meta["train_params"]["shared_input"]["arm"] = "size"
    (tmp_path / "v1_metadata.json").write_text(json.dumps(meta), encoding="utf8")
    with pytest.raises(ValueError, match="配方"):
        write_model_manifest(tmp_path, 1, "20261031")


def test_fund_holdings_accumulate_on_actual_publication_clock():
    from src.lazybull.factors.fund_portfolio import disclosed_quarter, fund_events

    calendar = ("20261021", "20261022", "20261023", "20261026")
    records = pd.DataFrame(
        {
            "ts_code": ["F1", "F2", "F1"],
            "end_date": ["20260930"] * 3,
            "symbol": ["000001.SZ"] * 3,
            "ann_date": list(calendar[:3]),
            "stk_float_ratio": [1.0, 3.0, 2.0],
        }
    )
    latest = fund_events(disclosed_quarter(records, calendar))
    assert latest.first_day.tolist() == list(calendar[1:])
    assert latest.fund_count.tolist() == [1.0, 2.0, 2.0]
    assert latest.fund_hold_ratio.tolist() == [1.0, 4.0, 5.0]


def test_lcd_closing_values_require_published_nav(monkeypatch):
    from src.lazybull.v2.hosts.paper.entrypoints import load_display_nav

    values = pd.DataFrame({"trade_date": ["20261030"], "total_value": [995000]})
    store = SimpleNamespace(
        load_config=lambda: {"value_sleeve_version": "A2.0"}, load_all_nav=lambda: values
    )
    record = {
        "run_kind": "t1",
        "trade_date": "20261030",
        "engine": "v2",
        "value_sleeve_version": "A2.0",
        "nav": 995000.0,
    }
    reader = SimpleNamespace(read_json=lambda _: record)
    assert load_display_nav(store, ".", reader) is values
    record["nav"] -= 1
    with pytest.raises(ValueError, match="金额不符"):
        load_display_nav(store, ".", reader)
