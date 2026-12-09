"""A2.0 真实日输入的行域、行业时钟、报告修订与价格链。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.lazybull.data.market_history import MarketSources, day_path
from src.lazybull.data.prelabel_history import _MOTHER
from src.lazybull.data.sw_industry_pit import normalize_events, select_batch
from src.lazybull.factors.announcement_utils import choose_revisions, with_availability
from src.lazybull.factors.north_flow import NORTH_NET_BUY_COLS, build_north_flow_lookup_by_date
from src.lazybull.features.builder.value_section import _baseline_fields
from src.lazybull.features.runtime_disclosures import build_disclosures
from src.lazybull.v2.store.data_store import PanelDataStore


def _price(root: Path, day: str, close: float, write_factor: bool = True) -> None:
    for area, field, value in [
        ("raw/daily", "close", close),
        ("raw/adj_factor", "adj_factor", 1.0),
    ]:
        if not write_factor and field == "adj_factor":
            continue
        path = day_path(root, area, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"trade_date": [day], "ts_code": ["A"], field: [value]}).to_parquet(path)


def test_macd_from_calendar_origin_and_revised_day(tmp_path):
    dates = ["20050104", "20050105", "20050106", "20050107", "20050110"]
    for day, close in zip(dates, [10.0, 12.0, 13.0, 14.0, 18.0]):
        _price(tmp_path, day, close, write_factor=(day != dates[2]))
    sources = MarketSources(tmp_path, dates)
    sources.macd(dates[1])
    actual = MarketSources(tmp_path, dates).macd(dates[-1]).at["A"]

    def ref(values):
        px = pd.Series(values)
        spread = px.ewm(span=12, adjust=False).mean() - px.ewm(span=26, adjust=False).mean()
        return (2 * (spread - spread.ewm(span=9, adjust=False).mean())).iloc[-1]

    assert actual == pytest.approx(ref([10, 12, np.nan, 14, 18]))
    _price(tmp_path, dates[1], 17.0)
    revised = MarketSources(tmp_path, dates)
    assert revised.macd(dates[-1]).at["A"] == pytest.approx(ref([10, 17, np.nan, 14, 18]))
    assert revised.macd(dates[-1]).at["A"] != actual


def test_maintenance_revision_visible_at_close():
    rows = pd.DataFrame(
        {
            "ts_code": ["A", "A", "B"],
            "ind_code": ["123456", "654321", "777777"],
            "in_date": ["20200101"] * 3,
            "source_updated_at": ["2020-01-02 11:00", "2020-01-03 16:00", "2020-01-03"],
        }
    )
    events = normalize_events(rows)
    selected = select_batch(events, "20200103").set_index("ts_code")
    assert selected.ind_code.to_dict() == {"A": "123456"}
    assert select_batch(events, "20200106").set_index("ts_code").ind_code.to_dict() == {
        "A": "654321",
        "B": "777777",
    }


def test_announcement_day_and_conflicting_revision():
    raw = pd.DataFrame(
        {
            "ts_code": ["A"] * 3,
            "end_date": ["20191231"] * 3,
            "ann_date": ["20200430"] * 3,
            "update_flag": ["0", "1", "1"],
            "one": [100, 10, 10],
            "two": [10, 11, 12],
        }
    )
    selected = choose_revisions(raw, ["one", "two"], "ann_date")
    visible = with_availability(selected, "ann_date", pd.to_datetime(["2020-04-30", "2020-05-06"]))
    assert visible.iloc[0]["one"] == 10 and np.isnan(visible.iloc[0]["two"])
    assert visible.iloc[0]["_first"] == pd.Timestamp("20200506")


def test_observed_restatement_changes_future_ttm_and_company_type(tmp_path):
    from src.lazybull.data.loader_announcement import report_state_by_observation
    from src.lazybull.factors.cashflow_quality import _CUM_NUMERIC_COLS
    from src.lazybull.factors.fundamental import FinancialSources
    from src.lazybull.universe.base import company_types

    code = pd.Index(["A"], name="ts_code")
    sessions = pd.bdate_range("2024-10-01", "2025-11-10")
    records = []
    for end, ann, ocf in [
        ("20240930", "20241028", 40.0), ("20241231", "20250410", 90.0),
        ("20250930", "20251028", 70.0),
    ]:
        row = dict(ts_code="A", end_date=end, ann_date=ann, f_ann_date=ann,
                   report_type="1", comp_type="1", update_flag="0")
        row.update(dict.fromkeys(_CUM_NUMERIC_COLS, 2e8))
        row["n_cashflow_act"] = ocf * 1e8
        records.append(row)
    for family in ("income", "cashflow"):
        folder = tmp_path / "raw" / family
        folder.mkdir(parents=True)
        original = pd.DataFrame(records)
        original.to_parquet(folder / "base.parquet")
        late = folder / "observed_revisions" / "20251031"
        late.mkdir(parents=True)
        revision = original.iloc[[0]].assign(n_cashflow_act=20e8, update_flag="1")
        if family == "income":
            revision = original.iloc[[-1]].assign(comp_type="2", update_flag="1")
        revision.to_parquet(late / "revision.parquet")

    cols = original.columns.tolist()
    cashflow = report_state_by_observation(
        tmp_path, "cashflow", cols, lambda df: FinancialSources._cashflow_states(df, sessions)[0]
    )
    types = report_state_by_observation(
        tmp_path, "income", cols, lambda df: company_types(df, sessions)
    )
    for day, amount, company in [
        ("20251031", 120e8, "1"), ("20251103", 140e8, "2"), ("20251030", 120e8, "1"),
    ]:
        cash = cashflow(day).at(pd.Timestamp(day), code).loc["A"]
        assert cash.ocf == amount and cash._release == pd.Timestamp("20251028")
        assert types(day).at(pd.Timestamp(day), code).at["A", "comp_type"] == company


def test_unchanged_fields_use_prelabel_keys_and_keep_order(tmp_path):
    day = "20200102"
    for family, tickers, values in [
        ("cs_train", ["A"], [1.0]),
        ("cs_infer", ["C", "A"], [3.0, 9.0]),
    ]:
        path = tmp_path / "features" / family
        path.mkdir(parents=True)
        source = pd.DataFrame({"trade_date": day, "ts_code": tickers, "x": values, "y_ret_20": 100})
        if family == "cs_infer":
            source["infer_only"] = [13.0, 19.0]
        source.to_parquet(path / f"{day}.parquet")
    quote = pd.DataFrame(index=pd.Index(["C", "B", "A"], name="ts_code"))
    projected = _baseline_fields(tmp_path, day, quote, ["x", "infer_only"])
    assert projected.columns.tolist() == ["x", "infer_only"]
    assert projected.index.tolist() == quote.index.tolist()
    np.testing.assert_equal(projected.x.to_numpy(), np.array([3.0, np.nan, 1.0]))
    np.testing.assert_equal(projected.infer_only.to_numpy(), np.array([13.0, np.nan, 19.0]))


def test_missing_day_fails_before_any_model_or_calendar(tmp_path):
    with pytest.raises(FileNotFoundError, match="20261209"):
        PanelDataStore(tmp_path).load_value_inputs("20261209", ["x"])


def test_sealed_prelabel_rows_use_only_verified_columns(tmp_path):
    day = "20190102"
    train = tmp_path / f"features/cs_train/{day}.parquet"
    train.parent.mkdir(parents=True)
    pd.DataFrame({"trade_date": [day], "ts_code": ["A"], "x": [1.0], "z": [2.0]}).to_parquet(train)
    archive = tmp_path / _MOTHER / f"{day}.parquet"
    archive.parent.mkdir(parents=True)
    pd.DataFrame(
        {"trade_date": day, "ts_code": ["A", "B"], "x": [1.0, 3.0], "z": [2.0, 4.0]}
    ).to_parquet(archive)
    receipt = dict(
        original_source=train.relative_to(tmp_path).as_posix(),
        original_source_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        verified_columns=["x"],
        mother=2,
    )
    archive.with_suffix(".json").write_text(json.dumps(receipt), encoding="utf8")
    quote = pd.DataFrame(index=pd.Index(["B", "A"], name="ts_code"))
    got = _baseline_fields(tmp_path, day, quote, ["x", "z"])
    assert got.at["B", "x"] == 3 and np.isnan(got.at["B", "z"])
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要变化"):
        _baseline_fields(tmp_path, day, quote, ["x", "z"])


def test_new_day_without_common_partition_uses_raw_builder(tmp_path, monkeypatch):
    from src.lazybull.v2.store import panel_builder

    day = "20261030"
    path = tmp_path / "features/a20_base" / f"{day}.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"trade_date": [day], "ts_code": ["A"], "x": [0.5]}).to_parquet(path)
    calls = []

    def raw_builder(root, stamp):
        calls.append((root, stamp))
        return path

    monkeypatch.setattr(panel_builder, "build_value_base", raw_builder)
    quote = pd.DataFrame(index=pd.Index(["A"], name="ts_code"))
    assert _baseline_fields(tmp_path, day, quote, ["x"]).at["A", "x"] == 0.5
    assert calls == [(tmp_path, day)]


@pytest.fixture
def north_flow_history(tmp_path):
    """按 TuShare moneyflow_hsgt 分区结构构造休市、恢复和末尾尚未披露的窗口。"""
    calendar = [
        "20190418", "20190419", "20190422", "20190423", "20190509",
        "20190510", "20190513", "20190514", "20190515",
    ]
    source = pd.DataFrame(
        {
            "trade_date": ["20190418", "20190423", "20190509", "20190510", "20190514"],
            "north_money": ["0.0", "-6497.7", "-5680.95", "0.0", "-10899.67"],
        }
    )
    for day, group in source.groupby("trade_date"):
        path = day_path(tmp_path, "raw/moneyflow_hsgt", day)
        path.parent.mkdir(parents=True, exist_ok=True)
        group.to_parquet(path, index=False)
    reference = build_north_flow_lookup_by_date(source, calendar, calendar_dates=calendar)
    return calendar, reference


@pytest.mark.parametrize("day", ["20190419", "20190422", "20190510", "20190513", "20190514"])
def test_a20_north_matches_full_raw_on_both_sides_of_holiday(tmp_path, north_flow_history, day):
    calendar, reference = north_flow_history
    expected = pd.Series(reference[day])[NORTH_NET_BUY_COLS]
    # 有原件的零净买入日保留滚动值；内部休市为中性，恢复日的窗口计入休市。
    frame = pd.DataFrame([expected, expected * np.nan], index=pd.Index(["B", "A"], name="ts_code"))
    actual = build_disclosures(tmp_path, day, frame, calendar)
    assert actual.index.equals(frame.index)
    np.testing.assert_allclose(actual, np.tile(expected, (2, 1)))


def test_a20_north_trailing_gap_stays_missing(tmp_path, north_flow_history):
    calendar, reference = north_flow_history
    day = calendar[-1]
    assert day not in reference
    frame = pd.DataFrame(np.nan, columns=NORTH_NET_BUY_COLS, index=["A"])
    assert build_disclosures(tmp_path, day, frame, calendar).isna().to_numpy().all()
    frame["north_net_buy"] = 0.0
    with pytest.raises(ValueError, match=rf"{day}.*north_net_buy"):
        build_disclosures(tmp_path, day, frame, calendar)


@pytest.mark.parametrize("day", ["20190513", "20190514"])
def test_a20_north_still_rejects_divergent_base(tmp_path, north_flow_history, day):
    calendar, reference = north_flow_history
    frame = pd.DataFrame({"north_net_buy": [reference[day]["north_net_buy"] + 1]}, index=["A"])
    with pytest.raises(ValueError, match=rf"{day}.*north_net_buy"):
        build_disclosures(tmp_path, day, frame, calendar)


def test_a20_north_keeps_columns_missing_across_whole_frozen_section(tmp_path, north_flow_history):
    calendar, _ = north_flow_history
    frame = pd.DataFrame(np.nan, columns=NORTH_NET_BUY_COLS, index=["A"])
    assert build_disclosures(tmp_path, "20190513", frame, calendar).isna().to_numpy().all()


def test_a20_north_rejects_invalid_successor_partition(tmp_path, north_flow_history):
    calendar, reference = north_flow_history
    successor = day_path(tmp_path, "raw/moneyflow_hsgt", "20190514")
    pd.DataFrame({"trade_date": ["20190515"], "north_money": ["0.0"]}).to_parquet(successor)
    frame = pd.DataFrame({"north_net_buy": [reference["20190513"]["north_net_buy"]]}, index=["A"])
    with pytest.raises(ValueError, match=r"2019-?05-?14"):
        build_disclosures(tmp_path, "20190513", frame, calendar)


def test_a20_north_uses_only_successor_date_past_simulation_cutoff(
    tmp_path, north_flow_history, monkeypatch
):
    calendar, reference = north_flow_history
    day = "20190513"
    successor = day_path(tmp_path, "raw/moneyflow_hsgt", "20190514")
    reads = []
    read_parquet = pd.read_parquet

    def capture_columns(path, *args, **kwargs):
        if path == successor:
            reads.append(kwargs.get("columns"))
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", capture_columns)
    frame = pd.DataFrame({"north_net_buy": [reference[day]["north_net_buy"]]}, index=["A"])
    result = build_disclosures(tmp_path, day, frame, [d for d in calendar if d <= day])
    assert result.at["A", "north_net_buy"] == reference[day]["north_net_buy"]
    assert reads == [["trade_date"]]
