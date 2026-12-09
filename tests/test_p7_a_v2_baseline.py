"""第 0 步只用合成输入锁定缺值、排序、时间边界和断点语义。"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7 import a_v2_baseline_scores as scores
from scripts.v2_p7 import a_v2_baseline_tail as tail
from scripts.v2_p7 import a_v2_baseline_inputs as inputs
from scripts.v2_p7.a_v2_baseline import claim
from scripts.v2_p7.a_v2_baseline_fit import matrix_sha
from scripts.v2_p7.a_v2_baseline_inputs import apply_selection, reconstruct_missing
from scripts.v2_p7 import a_v2_baseline_report as report
from scripts.v2_p7.a_v2_baseline_report import dates_of_drawdown


def test_restore_only_same_day_proven_fields() -> None:
    original = pd.DataFrame(
        {"same": [1.0, 2.0], "disagree": [8.0, 9.0], "empty": [np.nan, np.nan]},
        index=["a", "b"],
    )
    backup = pd.DataFrame(
        {"same": [2.0, 3.0, 1.0], "disagree": [90.0, 4.0, 8.0], "empty": [np.nan, 1.0, np.nan]},
        index=["b", "c", "a"],
    )
    result, columns = reconstruct_missing(
        original, backup, pd.Index(["b", "c", "a"]), list(original)
    )
    assert columns == ["same"]
    assert list(result.index) == ["b", "c", "a"]
    assert result.loc["c", "same"] == 3.0
    assert result.loc["c", ["disagree", "empty"]].isna().all()
    pd.testing.assert_frame_equal(result.loc[original.index], original)


def test_stock_qualification_requires_proven_finance_and_known_bounds() -> None:
    frame = pd.DataFrame(
        {
            "amount_ma20": [50000.0, 50000.0, 50000.0, np.nan, 50000.0],
            "total_mv": [500000.0, 500000.0, np.nan, 500000.0, 15000000.0],
            "finance_state": [
                "non_financial",
                "unresolved",
                "non_financial",
                "non_financial",
                "financial",
            ],
            "basic_eligible": [True] * 5,
        }
    )
    thresholds = {"amount_min": 50000.0, "value_min": 500000.0, "value_max": 15000000.0}
    assert apply_selection(frame, thresholds)["eligible"].tolist() == [
        True,
        False,
        False,
        False,
        False,
    ]


def test_dated_st_supersedes_compound_clean_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings = pd.DataFrame({"ts_code": ["b"], "name": ["ST某"], "type": ["ST"]})
    monkeypatch.setattr(inputs, "dated_warning", lambda _day: (warnings, "test"))
    monkeypatch.setattr(inputs, "dated_names", lambda _day, _warnings: (pd.Series(dtype=str), None))
    monkeypatch.setattr(
        inputs,
        "historical_industry",
        lambda _day, _roster: (pd.Series(dtype=str), pd.Series(dtype=str), pd.Series(dtype=str)),
    )
    price = pd.DataFrame(
        {
            "ts_code": ["a", "b", "c"],
            "is_st": [1, 0, 0],
            "tradable": [0, 1, 0],
            "is_suspended": [0, 0, 1],
            "list_days": [500, 500, 500],
        }
    )
    stock = pd.DataFrame({"market": ["主板"] * 3}, index=["a", "b", "c"])
    flags, _ = inputs.qualification("20190909", price, stock, pd.DataFrame())
    assert flags["basic_eligible"].tolist() == [True, False, False]


def test_predictions_label_seed_columns_and_average_in_model_order() -> None:
    class Member:
        def __init__(self, seed: int, score: float):
            self.seed, self.score = seed, score

        def get_params(self) -> dict[str, int]:
            return {"random_state": self.seed}

        def predict(self, x: pd.DataFrame) -> np.ndarray:
            return np.full(len(x), self.score, dtype=np.float32)

    model = SimpleNamespace(models=[Member(82, 1.0), Member(42, 1e8), Member(61, -1e8)])
    signal = SimpleNamespace(model=model, _build_model_input=lambda _day, frame: (frame, frame))
    frame = pd.DataFrame({"ts_code": ["b", "a"], "test": [3.0, 2.0]})
    result = scores.predict("20190102", signal, frame)
    assert list(result) == ["ts_code", "seed_42", "seed_61", "seed_82", "score"]
    assert result["ts_code"].tolist() == ["b", "a"]
    assert result["seed_82"].tolist() == [1.0, 1.0]
    assert result["score"].tolist() == [0.0, 0.0]
    assert np.mean(np.array([1e8, -1e8, 1.0], dtype=np.float32)) != result["score"].iloc[0]


def test_tail_uses_only_mature_outer_window(monkeypatch: pytest.MonkeyPatch) -> None:
    dates = pd.bdate_range("20180101", "20261029").strftime("%Y%m%d")
    cal = pd.DataFrame({"cal_date": dates, "is_open": 1})
    monkeypatch.setattr(tail, "trade_calendar", lambda: cal)
    monkeypatch.setattr(
        tail,
        "params_from_config",
        lambda _config: SimpleNamespace(label_column="neu_y_ret_20", val_ratio=0.2),
    )
    assembly = SimpleNamespace(config=SimpleNamespace(train_window_months=72))
    receipt = tail.tail_boundary(assembly)
    start, training_end, validation_start, validation_end = receipt["dates"]
    assert start < training_end < validation_start < validation_end < receipt["asof"] < tail.TAIL
    assert dates.get_loc(receipt["asof"]) - dates.get_loc(validation_end) == 21


def test_matrix_receipt_binds_order_and_dtype() -> None:
    frame = np.asarray([[1, 2], [3, 4]], dtype=np.float32)
    assert matrix_sha(frame) == matrix_sha(frame.copy(order="F"))
    assert matrix_sha(frame) != matrix_sha(frame[::-1])
    assert matrix_sha(frame) != matrix_sha(frame.astype(np.float64))


def test_drawdown_peak_and_bottom() -> None:
    values = pd.Series([1.0, 1.4, 1.35, 1.5, 1.25, 1.4])
    dates = pd.Series(["1", "2", "3", "4", "5", "6"])
    assert dates_of_drawdown(values, dates) == {"peak": "4", "bottom": "5"}


def test_claim_rejects_live_run(tmp_path: Path) -> None:
    lock = tmp_path / "stage.pid"
    claim(lock, False)
    with pytest.raises(RuntimeError, match="仍有进程"):
        claim(lock, True)


def test_filled_buy_differences_read_signal_day_qualification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(report, "ROOT", tmp_path)
    paths = {key: tmp_path / key for key in ("prior", "new", "fold", "inference")}
    for path in paths.values():
        path.mkdir()
    for stage, stock in (("prior", "a"), ("new", "b")):
        row = {
            "signal_date": "20190401",
            "ranking_date": "20190401",
            "execution_date": "20190402",
            "execution_stage": "open",
            "actual_ts_code": stock,
            "status": "filled",
            "actual_rank": 1,
            "pred_score": 2.1,
            "target_weight": 0.05,
        }
        pd.DataFrame([row]).to_parquet(paths[stage] / "attribution.parquet")
    facts = {
        "ts_code": ["a", "b"],
        "basic_eligible": [True, True],
        "pass_amount": [False, True],
        "pass_value": [True, True],
        "pass_industry": [True, True],
        "in_original": [True, False],
    }
    pd.DataFrame(facts).to_parquet(paths["inference"] / "20190401.parquet")
    result = report.selected_order_delta(tmp_path, paths["prior"], paths["new"], paths["fold"])
    assert result["rows"] == 2
    assert result["first_signal"] == "20190401"
    assert result["old_orders_failing_each_new_rule"]["pass_amount"] == 1
