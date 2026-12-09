"""以合成行情跑现有 CLI、v2 训练器、原生折外交易、发布和恢复。"""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.walk_forward import run_v2
from scripts import train_ml_model
from src.lazybull.factors.hierarchical_industry_neutralization import hierarchical_demean
from src.lazybull.v2.common.model_registry import publish_version, verify_model_manifest
from src.lazybull.v2.common.model_schema import SELECTION_FILTER_COLUMNS
from src.lazybull.v2.core.signal.ml_signal import MLSignal
from src.lazybull.v2.store.data_store import PanelDataStore
from src.lazybull.v2.sleeves import get_sleeve_spec
from src.lazybull.v2.train.trainer import V2Trainer
from src.lazybull.v2.train.value_frames import (
    ColumnQualityAccumulator,
    training_day,
)
from src.lazybull.v2.train.walk_forward import training_core
from src.lazybull.v2.train.walk_forward.data_state import restore_fold
from src.lazybull.v2.train.walk_forward.utils import generate_walk_forward_splits_by_count


def test_v2_wf_cli_uses_compact_info_logging():
    # 在独立进程中初始化 Loguru，避免影响其他测试的日志配置。
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-c",
            """
from loguru import logger
from scripts import walk_forward

def emit_wf_logs(args):
    for level in ('TRACE', 'DEBUG', 'INFO', 'SUCCESS', 'WARNING', 'ERROR', 'CRITICAL'):
        logger.log(level, f'wf-{level.lower()}-message')
    return 'mock-registry'

walk_forward.run_v2 = emit_wf_logs
walk_forward.main()
""",
            "--engine",
            "v2",
            "--final-date",
            "20261031",
        ],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    assert "mock-registry" in result.stdout
    assert "wf-trace-message" not in result.stderr
    assert "wf-debug-message" not in result.stderr
    assert "emit_wf_logs" not in result.stderr
    for level in ("info", "success", "warning", "error", "critical"):
        assert result.stderr.count(f"wf-{level}-message") == 1


def test_window_on_bounded_calendar():
    days = pd.bdate_range("2015-01-01", "2026-10-31").strftime("%Y%m%d").tolist()
    cal = pd.DataFrame({"cal_date": days, "is_open": 1})
    splits = generate_walk_forward_splits_by_count(cal, 3, "20261031", 6, 6, 20, end_at_cutoff=True)
    periods = [[d for d in days if s.test_start <= d <= s.test_end] for s in splits]
    assert all(len(p) >= 120 for p in periods)
    assert sum(periods, []) == days[days.index(periods[0][0]) :]


def test_training_domain_uses_all_industries_before_row_filters():
    codes = list("abcdefgh")
    frame = pd.DataFrame(
        {
            "ts_code": codes,
            "trade_date": "20261008",
            "market": ["主板"] * 7 + ["创业板"],
            "tradable": 1,
            "is_st": [0] * 6 + [1, 0],
            "is_suspended": 0,
            "is_limit_up": 0,
            "sw_industry_code": "01",
            "sw_l1_code": "00",
            "total_mv": 123,
            "amount_ma20": 123,
            "forecast_chg_mid": 10,
            "forecast_freshness_days": 120,
        }
    )
    quote = pd.Series(10.0, index=codes)
    result = training_day(
        frame, quote, quote + np.arange(8), ["forecast_chg_mid"], hierarchical_demean
    )
    assert result.ts_code.tolist() == codes[:6]
    np.testing.assert_allclose(result.neu_y_ret_20, (np.arange(6) - 3.5) / 10)
    assert (result.forecast_chg_mid == 10).all()


def test_streamed_quality_gate_preserves_order_and_removes_pairs():
    cols = ["keep_2", "zscore_x", "zscore_x_sz", "empty", "constant", "keep_1"]
    frame = pd.DataFrame(
        {
            "keep_2": [1.0, 2.0],
            "zscore_x": [1.0, np.nan],
            "zscore_x_sz": [1.0, 2.0],
            "empty": [np.nan, np.nan],
            "constant": [1.0, 1.0],
            "keep_1": [4.0, 5.0],
            **{name: [0, 1] for name in SELECTION_FILTER_COLUMNS},
        }
    )
    gate = ColumnQualityAccumulator(cols)
    gate.observe("20261008", frame)
    assert gate.selected(1.0) == ["keep_2", "keep_1"]


@pytest.fixture
def native_data(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for folder in ("raw", "clean/daily"):
        (data / folder).mkdir(parents=True)
    clock = pd.bdate_range("2024-01-02", periods=305).strftime("%Y%m%d").tolist()
    codes = [f"{600000 + i:06d}.SH" for i in range(32)]
    basic = pd.DataFrame(
        {
            "ts_code": codes,
            "market": "主板",
            "list_date": "20100101",
            "name": codes,
            "industry": "工业",
            "exchange": "SSE",
            "list_status": "L",
        }
    )
    basic.to_parquet(data / "clean/stock_basic.parquet")
    pd.DataFrame({"exchange": "SSE", "cal_date": clock, "is_open": 1}).to_parquet(
        data / "raw/trade_cal.parquet"
    )
    offsets = np.arange(len(codes)) * 0.01
    for i, day in enumerate(clock):
        close = 12 + offsets + np.cos(i / 19 + offsets * 13)
        frame = pd.DataFrame(
            {
                "trade_date": day,
                "ts_code": codes,
                "close": close,
                "open": close,
                "close_adj": close,
                "open_adj": close,
                "tradable": 1,
                "is_limit_up": 0,
                "is_limit_down": 0,
                "is_suspended": 0,
                "is_st": 0,
                "vol": 100000.0,
                "pct_chg": 0.1,
                "list_days": 4000,
            }
        )
        frame.to_parquet(
            data / "clean/daily" / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet", index=False
        )

    def inputs(self, day, columns, **kwargs):
        values = (
            np.random.default_rng(int(day))
            .normal(size=(len(codes), len(columns)))
            .astype("float32")
        )
        frame = pd.DataFrame(values, columns=columns)
        return frame.assign(
            trade_date=day,
            ts_code=codes,
            market="主板",
            sw_industry_code="11",
            sw_l1_code="10",
            tradable=1,
            eligible=True,
            is_limit_up=0,
            is_st=0,
            is_suspended=0,
            amount_ma20=60000.0,
            total_mv=1000000.0,
            express_freshness_days=0.0,
            forecast_freshness_days=0.0,
            consensus_freshness_days=0.0,
        )

    original = training_core.train_xgboost_model

    def small(*args, **kwargs):
        kwargs.update(
            n_estimators=3,
            max_depth=2,
            early_stopping_rounds=2,
            min_best_iteration=1,
            min_child_weight=1,
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(PanelDataStore, "load_value_inputs", inputs)
    monkeypatch.setattr(training_core, "train_xgboost_model", small)
    return data, clock, codes, inputs


def test_single_training_cli(native_data, monkeypatch):
    data, clock, _, _ = native_data
    monkeypatch.setattr(train_ml_model, "get_data_root", lambda: data)
    monkeypatch.setattr(train_ml_model, "project_root", data.parent)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_ml_model.py",
            "--engine=v2",
            "--end-date",
            clock[-1],
            "--start-date",
            clock[6],
            "--batch-id",
            "single",
        ],
    )
    fits = []
    train_fold = V2Trainer.train_fold

    def counted(self, config, *args, **kwargs):
        fits.append(args[:4])
        return train_fold(self, config, *args, **kwargs)

    monkeypatch.setattr(V2Trainer, "train_fold", counted)
    train_ml_model.main()
    train_ml_model.main()
    assert len(fits) == 1 and fits[0][0] == clock[6]
    out = data / "models/stock_selection/v2/single"
    model = verify_model_manifest(out / "deploy/registry")
    assert model["asof"] == clock[-1] and model["version"] == 1
    assert not (out / "folds").exists()
    state = json.loads((out / "data_state.json").read_text("utf8"))
    assert any(row["path"].startswith("clean/daily/") for row in state["input_files"])


def test_current_model_config_requires_value_inputs():
    trainer = V2Trainer(registry=None, main_board_codes=set())
    config = get_sleeve_spec("value").build_model_config()
    with pytest.raises(ValueError, match="需要维护时钟"):
        trainer.train_fold(config, "20200101", "20220101", "20220301", "20230101", None)


def test_native_run(tmp_path, monkeypatch, native_data):
    data, clock, codes, inputs = native_data
    args = SimpleNamespace(
        final_date=clock[-1],
        split_count=1,
        test_window_months=2,
        batch_id="new",
        initial_capital=1_000_000,
        plan_only=False,
    )
    deploy = run_v2(args, tmp_path, data_root=data)
    out = data / "walk_forward/new"
    check = verify_model_manifest(deploy)
    assert check["asof"] == clock[-1] and check["version"] == 2
    meta = json.loads((deploy / "v2_metadata.json").read_text("utf8"))["train_params"]
    assert (
        meta["sleeve_spec_version"] == 2
        and meta["shared_input"]["last_label_maturity"] == clock[-1]
    )
    assert sorted(meta["calibration_order"]) == [42, 61, 82]
    result = restore_fold(out, 0, out / "models/stock_selection")
    assert result["_nav_curve"].shape[0] > 20 and not result["_trades"].empty
    published = MLSignal.from_published(out / "models/stock_selection/published/v1")
    day = result["test_start"]
    board = published.rank(day, inputs(None, day, published.input_columns))
    assert board.ts_code.nunique() == len(codes) and board.score.is_monotonic_decreasing
    state_path = next(out.rglob("data_state_new.json"))
    assert "inputs/supervised/" in state_path.read_text(encoding="utf8")
    assert run_v2(args, tmp_path, data_root=data) == deploy

    def unexpected_fit(*args, **kwargs):
        pytest.fail("已提交的折和部署模型应由原收据恢复")

    monkeypatch.setattr(training_core, "train_xgboost_model", unexpected_fit)
    (out / "complete.json").unlink()
    assert run_v2(args, tmp_path, data_root=data) == deploy
    assert "inputs/supervised/" in state_path.read_text(encoding="utf8")
    source = out / "models/stock_selection"
    with (source / "v2_model.joblib").open("ab") as model:
        model.write(b"changed")
    with pytest.raises(ValueError, match="已有同截止日模型"):
        publish_version(source, deploy, 2, clock[-1])
    (out / "folds/split00/result.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="结果摘要"):
        restore_fold(out, 0, out / "models/stock_selection")
