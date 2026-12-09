"""第 0 步修正用隔离输入验证行业、公告时钟及衰减。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7 import a_v2_baseline_inputs as inputs
from scripts.v2_p7.a_v2_baseline_repair_accounts import buy_qualification, check_daily
from scripts.v2_p7.a_v2_baseline_repair_age import (
    dependencies,
    matched_ages,
    prior_source,
    repair_family,
)
from scripts.v2_p7.a_v2_baseline_repair_attribution import reset_pairs, stock_values
from scripts.v2_p7.a_v2_baseline_repair_scores import crosscheck_transform
from src.lazybull.v2.core.signal.ml_signal import MLSignal


def test_两版一级行业与时点发行人回退(tmp_path, monkeypatch) -> None:
    roster = pd.DataFrame(
        [
            ("switch", "20180101", "20211213", "490000", "非银金融", "851921.SI", "SW2014"),
            ("switch", "20211213", None, "640000", "机械设备", "801890.SI", "SW2021"),
            ("bank", "20211213", None, "480000", "银行", "857851.SI", "SW2021"),
            ("index", "20211213", None, None, None, "801790.SI", "SW2021"),
            ("unknown", "20180101", None, "440000", None, None, "UNMAPPED"),
            ("issuer", "20180101", None, "440000", None, None, "UNMAPPED"),
        ],
        columns=[
            "ts_code",
            "in_date",
            "out_date",
            "l1_code",
            "l1_name",
            "index_code",
            "sw_version",
        ],
    ).assign(ind_code="000000")
    proof = tmp_path / "issuer.parquet"
    pd.DataFrame(
        {
            "source_ts_code": ["issuer", "future", "switch"],
            "finance_state": ["financial", "non_financial", "financial"],
            "company_type_usable_from": ["20211213", "20211214", "20180101"],
        }
    ).to_parquet(proof)
    monkeypatch.setattr(inputs, "archived_day_file", lambda *_: proof)
    _, prior, _ = inputs.historical_industry("20211210", roster)
    code, present, version = inputs.historical_industry("20211213", roster)
    assert prior.to_dict() == {
        "switch": "financial",
        "unknown": "unresolved",
        "issuer": "unresolved",
    }
    assert present.to_dict() == {
        "switch": "non_financial",
        "bank": "financial",
        "index": "financial",
        "unknown": "unresolved",
        "issuer": "financial",
    }
    assert code["switch"] == "640000"
    assert version["switch"] == "SW2021"


def test_公告年龄按当日值的版本匹配且区分缺失与零() -> None:
    age = "forecast_freshness_days"
    value = "forecast_type_score"
    frame = pd.DataFrame({value: [1.0, 2.0, 3.0]}, index=["old", "today", "different"])
    source = pd.DataFrame({value: [1.0, 2.0, 31.0], age: [120.0, 0.0, 9.0]}, index=frame.index)
    result, origin = matched_ages(frame, [("panel", source, "sha")], age, [value])
    assert result.iloc[:2].tolist() == [120, 0]
    assert np.isnan(result.iloc[2])
    assert origin.iloc[2] == "missing"
    assert "cons_revision_freshness_days" in dependencies(["zscore_cons_eps_dispersion"])


def test_日期型事件下一交易日才使用并保留自然日年龄() -> None:
    age = "forecast_freshness_days"
    value = "forecast_type_score"
    raw = pd.DataFrame({"ann_date": ["20261203", "20261204"]})
    assert prior_source("20261204", raw, "ann_date", False)["ann_date"].tolist() == ["20261203"]
    assert len(prior_source("20261207", raw, "ann_date", False)) == 2
    frame = pd.DataFrame(
        {value: [2.0, 1.0], "in_original": [True, True]}, index=["same", "unknown"]
    )

    def rebuild(_family, day, codes, *, inclusive):
        if inclusive:
            return {}
        return {day: pd.DataFrame({"ts_code": codes, age: [1.0], value: [-1.0]})}

    source = SimpleNamespace(same_day_codes=lambda *_: pd.Index(["same"]), rebuild=rebuild)
    found = (
        pd.Series([0.0, np.nan], index=frame.index),
        pd.Series(["panel", "missing"], index=frame.index),
    )
    proof = repair_family("20261204", frame, age, [value], found, source)
    assert frame[value].tolist() == [-1.0, 1.0]
    assert proof["deferred_date_only"].tolist() == [True, False]
    assert proof.loc[0, "age"] == 1
    assert pd.isna(proof.loc[1, "age"])


def test_训练折外和评分使用一次公共衰减() -> None:
    age = "forecast_freshness_days"
    value = "forecast_type_score"
    raw = pd.DataFrame({age: [0.0, 120.0, 240.0, np.nan], value: [8.0] * 4})
    config = SimpleNamespace(metadata={"train_params": {"event_freshness_half_life_days": 120}})
    config._apply_serving_event_decay = lambda frame: MLSignal._apply_serving_event_decay(
        config, frame
    )
    result = crosscheck_transform(config, raw, {age: [value]})
    assert result["weights_0_120_240_missing"] == [1.0, 0.5, 0.25, 1.0]
    assert raw[value].tolist() == [8.0] * 4
    assert config._apply_serving_event_decay(raw.copy())[value].tolist() == [8, 4, 2, 8]


def test_买单按信号日认资格并拦截已知金融(tmp_path) -> None:
    trades = [
        {
            "date": "2019-05-20T00:00:00",
            "signal_date": "2019-05-17T00:00:00",
            "stock": "000728.SZ",
            "action": "buy",
            "price": 10.0,
            "shares": 100,
            "amount": 1000.0,
            "cost": 5.0,
        }
    ]
    flags = pd.DataFrame(
        {
            "trade_date": ["20190517", "20190520"],
            "ts_code": ["000728.SZ"] * 2,
            "finance_state": ["financial", "non_financial"],
            "eligible": [False, True],
        }
    )
    assert buy_qualification(tmp_path / "legacy.parquet", trades, flags, "original") == 1
    with pytest.raises(ValueError, match="信号日不合格"):
        buy_qualification(tmp_path / "fixed.parquet", trades, flags, "finance")


def test_独立账户权益和逐股现金损益守恒() -> None:
    dates = ["20190517", "20190520", "20190521"]
    positions = {"a": {"shares": 4, "last_known_price": 10.0}}
    daily = [
        dict(trade_date=dates[0], nav=1.0, total_value=100, cash=100, market_value=0, receivable=0),
        dict(trade_date=dates[1], nav=0.97, total_value=97, cash=57, market_value=40, receivable=0),
        dict(
            trade_date=dates[2], nav=1.01, total_value=101, cash=57, market_value=40, receivable=4
        ),
    ]
    inputs_account = SimpleNamespace(anchor=dates[0], calendar=dates[1:])
    check_daily(daily, inputs_account, 100)
    trades = pd.DataFrame(
        [{"date": dates[1], "stock": "a", "action": "buy", "amount": 40, "cost": 3}]
    )
    corporate = pd.DataFrame(
        [
            {
                "trade_date": dates[2],
                "kind": "ex",
                "ts_code": "a",
                "cash_receivable": 4,
                "cash_paid": 0,
            }
        ]
    )
    values = stock_values(
        dates[0],
        dates[2],
        pd.DataFrame(daily).set_index("trade_date"),
        {dates[0]: {"positions": {}}, dates[2]: {"positions": positions}},
        trades,
        corporate,
    )
    assert values["net_pnl"].tolist() == [1.0]
    assert values["receivable_change"].tolist() == [4.0]
    assert reset_pairs(daily, daily, dates[1:], "split00")["first_after_reset"].tolist() == [
        True,
        False,
    ]
    daily[-1]["cash"] += 1
    with pytest.raises(ValueError, match="守恒误差"):
        check_daily(daily, inputs_account, 100)
