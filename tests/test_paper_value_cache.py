"""纸面 A2.0 回放缓存与现金流迟到补录。只使用临时合成数据。"""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.lazybull.data import cashflow_refresh, ensure, structured_sync
from src.lazybull.data.loader_announcement import report_state_by_observation
from src.lazybull.data.sw_store import digest
from src.lazybull.data.tushare_client import CASHFLOW_DEFAULT_FIELDS, TushareClient
from src.lazybull.factors.fundamental import FUNDAMENTAL, FinancialSources
from src.lazybull.features.neutralization import project_finance
from src.lazybull.v2.hosts.paper import value_cache, value_sources
from src.lazybull.v2.store import panel_builder
from src.lazybull.v2.store.data_store import PanelDataStore

DAY = "20261203"
KEY = f"features/a20_base/{DAY}.parquet"


@pytest.fixture(autouse=True)
def observation_day(monkeypatch):
    monkeypatch.setattr(cashflow_refresh, "_observation_day", lambda: "20261219")


def _ready(root):
    base = root / KEY
    base.parent.mkdir(parents=True)
    pd.DataFrame(
        {"ts_code": ["A"], "trade_date": [DAY], "zscore_fcf_yield": [float("nan")]}
    ).to_parquet(base)
    note = root / "features/value_daily_ready" / f"{DAY}.json"
    note.parent.mkdir(parents=True)
    data = dict(
        day=DAY,
        daily_identities={KEY: digest(base.read_bytes())},
        announcements=dict.fromkeys(structured_sync.EVENT_APIS, 0),
        industry=dict(tls_verified=False, industry_events=0, industry_codes=0),
    )
    note.write_text(json.dumps(data))
    return note


def test_published_base_read_never_changes_receipt(tmp_path, monkeypatch):
    note = _ready(tmp_path)
    before = note.read_bytes()
    monkeypatch.setattr(panel_builder, "native_view", lambda *args: None)
    base = tmp_path / KEY
    future = tmp_path / "raw/report_rc/2026-12-31.parquet"
    future.parent.mkdir(parents=True)
    future.write_bytes(b"new")
    assert panel_builder.build_value_base(tmp_path, DAY) == base
    assert note.read_bytes() == before
    base.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="摘要不符"):
        panel_builder.build_value_base(tmp_path, DAY)


def _cash(root):
    folder = root / "raw/cashflow"
    folder.mkdir(parents=True)
    for day, stamp, amount in [
        ("20250930", "20251030", 4.0),
        ("20251231", "20260420", 9.0),
        ("20260930", "20261030", float("nan")),
    ]:
        row = dict.fromkeys(CASHFLOW_DEFAULT_FIELDS.split(","), 2e8)
        row.update(
            ts_code="A",
            end_date=day,
            ann_date=stamp,
            f_ann_date=stamp,
            report_type="1",
            comp_type="1",
            update_flag="0",
            free_cashflow=amount * 1e8,
        )
        path = folder / f"{pd.Timestamp(day):%Y-%m-%d}.parquet"
        pd.DataFrame([row]).to_parquet(path, index=False)
    return path


def test_probe_on_reused_day_observation_and_same_version_ttm(tmp_path, monkeypatch):
    note = _ready(tmp_path)
    old = note.read_bytes()
    monkeypatch.setattr(
        structured_sync, "daily_identities", lambda *a: json.loads(old)["daily_identities"]
    )
    path = _cash(tmp_path)
    before = path.read_bytes()
    client = TushareClient.__new__(TushareClient)
    calls = []
    available = False

    def query(api, *, fields, period, limit, offset):
        assert api == "cashflow_vip" and "free_cashflow" in fields and "net_profit" in fields
        calls.append((period, offset))
        frame = pd.read_parquet(path.with_name(f"{pd.Timestamp(period):%Y-%m-%d}.parquet"))
        if available and period == "20260930":
            frame["free_cashflow"] = 7e8
        return frame.iloc[offset:]

    client.query = query
    ensure.ensure_value_day(tmp_path, DAY, client)
    assert not (path.parent / "observed_revisions").exists()
    available = True
    ensure.ensure_value_day(tmp_path, DAY, client)
    ensure.ensure_value_day(tmp_path, DAY, client)
    assert [n for p, n in calls if p == "20260930"] == [0, 1] * 3
    assert path.read_bytes() == before and note.read_bytes() == old
    files = list(path.parent.glob("observed_revisions/*/*.parquet"))
    assert len(files) == 1 and len(pd.read_parquet(files[0])) == 1
    assert files[0].parent.name == "20261219"
    calendar = pd.bdate_range("20250101", "20261231")
    at = report_state_by_observation(
        tmp_path,
        "cashflow",
        list(pd.read_parquet(path)),
        lambda rows: FinancialSources._cashflow_states(rows, calendar)[0],
    )
    codes = pd.Index(["A"], name="ts_code")
    for day in (DAY, "20261219"):
        assert pd.isna(at(day).at(pd.Timestamp(day), codes).loc["A", "fcf"])
    assert at("20261221").at(pd.Timestamp("20261221"), codes).loc["A", "fcf"] == 12e8


def test_incomplete_probe_does_not_publish(tmp_path):
    path = _cash(tmp_path)
    client = SimpleNamespace(
        _query_with_pagination=lambda *a, **k: pd.read_parquet(path).assign(
            ts_code="B", free_cashflow=4e8
        )
    )
    with pytest.raises(ValueError, match="未覆盖"):
        cashflow_refresh._probe(path, client)
    assert not (path.parent / "observed_revisions").exists()


def test_both_fcf_scores_recover_without_rewriting_historical_inputs(tmp_path):
    """从分期原件到两列标准分，覆盖同一版迟到补值与行业、市值中性化。"""
    path = _cash(tmp_path)
    codes = pd.Index([f"{n:06d}.SZ" for n in range(50)], name="ts_code")
    for source in path.parent.glob("*.parquet"):
        rows = pd.concat([pd.read_parquet(source)] * len(codes), ignore_index=True)
        rows.assign(ts_code=codes).to_parquet(source, index=False)
    fields = dict.fromkeys([*FUNDAMENTAL, "q_ocf_to_sales"], 1.0)
    indicators = pd.read_parquet(path, columns=["ts_code", "ann_date", "end_date", "update_flag"])
    folder = tmp_path / "raw/fina_indicator"
    folder.mkdir()
    indicators.assign(**fields).to_parquet(folder / path.name)
    size = pd.Series([1e6 + i * 1e4 for i in range(len(codes))], index=codes)
    quote = pd.DataFrame({"tradable": 1}, index=codes)
    industry = pd.DataFrame({"sw_industry_code": "X", "sw_l1_code": "Y"}, index=codes)
    calendar = pd.bdate_range("20250101", "20261231")

    def scores(day):
        raw = FinancialSources(tmp_path, calendar).raw_at(day, codes, size)
        result = project_finance(raw, quote, size, industry)
        return result[list(cashflow_refresh.FCF_COLUMNS)]

    assert scores("20261221").isna().all().all()
    updated = pd.read_parquet(path).assign(free_cashflow=7e8)
    client = SimpleNamespace(_query_with_pagination=lambda *a, **kw: updated)
    assert cashflow_refresh._probe(path, client) == len(codes)
    assert scores(DAY).isna().all().all()
    assert scores("20261221").notna().all().all()


def test_events_filter_future_and_react_to_same_size_revisions(tmp_path):
    raw = tmp_path / "raw"
    report = raw / "report_rc/2026-12-31.parquet"
    report.parent.mkdir(parents=True)
    pd.DataFrame({"ann_date": ["20251101"]}).to_parquet(raw / "stk_holdernumber.parquet")
    rows = pd.DataFrame({"report_date": ["20261202"], "ratio": [3.0]})
    rows.to_parquet(report)
    records = {}
    pin = value_sources.event_pin(tmp_path, DAY, {}, records)
    after = pd.concat([rows, rows.assign(report_date=DAY)], ignore_index=True)
    after.to_parquet(report)
    assert value_sources.event_pin(tmp_path, DAY, records, {}) == pin
    seen = raw / "cashflow/observed_revisions" / DAY / "2026-09-30.parquet"
    seen.parent.mkdir(parents=True)
    pd.DataFrame({"ann_date": ["20261031"], "f_ann_date": ["20261031"]}).to_parquet(seen)
    assert value_sources.event_pin(tmp_path, DAY, records, {}) == pin
    assert value_sources.event_pin(tmp_path, "20261204", {}, {}) != pin
    rows.assign(ratio=4.0).to_parquet(report)
    assert value_sources.event_pin(tmp_path, DAY, records, {}) != pin


def test_persistent_inputs_hit_corruption_and_identity_changes(tmp_path, monkeypatch):
    _ready(tmp_path)
    model = SimpleNamespace(input_columns=["x"], model_sha256="a")
    calls = []
    state = ["one"]

    def inputs(self, day, columns):
        calls.append(day)
        return pd.DataFrame({"ts_code": ["A"], "trade_date": [day], "x": [1.0]})

    monkeypatch.setattr(PanelDataStore, "load_value_inputs", inputs)
    monkeypatch.setattr(value_cache, "source_pin", lambda *args: state[0])
    monkeypatch.setattr(value_cache, "recipe", lambda: "v1")

    def load():
        return value_cache.paper_inputs(PanelDataStore(tmp_path), DAY, model)

    pd.testing.assert_frame_equal(load(), load(), check_exact=True)
    assert len(calls) == 1
    (tmp_path / "features/a20_inputs" / f"{DAY}.parquet").write_bytes(b"bad")
    load()
    model.model_sha256 = "b"
    load()
    state[0] = "two"
    load()
    monkeypatch.setattr(value_cache, "recipe", lambda: "v2")
    load()
    assert len(calls) == 5
    changed = iter(["three", "four"])
    monkeypatch.setattr(value_cache, "source_pin", lambda *a: next(changed))
    with pytest.raises(ValueError, match="装配期间"):
        load()


def test_market_only_uses_quoted_boards_and_history_through_signal(tmp_path, monkeypatch):
    days = ["20261202", DAY, "20261204"]
    monkeypatch.setattr(value_sources, "market_calendar", lambda root: days)
    clean = tmp_path / "clean"
    (clean / "daily").mkdir(parents=True)
    pd.DataFrame({"ts_code": ["A"]}).to_parquet(clean / "daily/2026-12-03.parquet")
    stock = clean / "stock_basic.parquet"
    one = pd.DataFrame({"ts_code": ["A"], "market": ["主板"]})
    one.to_parquet(stock)
    daily = tmp_path / "raw/daily"
    daily.mkdir(parents=True)
    before = daily / "2026-12-02.parquet"
    before.write_bytes(b"price0")
    pin = value_sources.market_pin(tmp_path, DAY)
    (daily / "2026-12-04.parquet").write_bytes(b"price2")
    pd.concat([one, one.assign(ts_code="B")]).to_parquet(stock)
    assert value_sources.market_pin(tmp_path, DAY) == pin
    one.assign(market="科创板").to_parquet(stock)
    assert value_sources.market_pin(tmp_path, DAY) != pin
    one.to_parquet(stock)
    before.write_bytes(b"price1")
    assert value_sources.market_pin(tmp_path, DAY) != pin


def test_cashflow_observation_invalidates_only_eligible_days(tmp_path):
    path = _cash(tmp_path)
    pd.DataFrame({"ann_date": ["20251101"]}).to_parquet(
        tmp_path / "raw/stk_holdernumber.parquet"
    )
    pins = {d: value_sources.event_pin(tmp_path, d, {}, {}) for d in (DAY, "20261219", "20261221")}
    client = SimpleNamespace(
        _query_with_pagination=lambda *a, **k: pd.read_parquet(path).assign(free_cashflow=7e8)
    )
    assert cashflow_refresh._probe(path, client) == 1
    for day, pin in pins.items():
        assert (value_sources.event_pin(tmp_path, day, {}, {}) == pin) == (day <= "20261219")


def test_probe_failure_retries_and_respects_model_row_domain(tmp_path):
    note = _ready(tmp_path)
    initial = note.read_bytes()
    _cash(tmp_path)
    base = tmp_path / KEY
    pd.read_parquet(base).assign(zscore_fcf_yield=1.0).to_parquet(base)
    assert not cashflow_refresh._needs_probe(tmp_path, DAY, {})
    cached = tmp_path / "features/a20_inputs" / base.name
    cached.parent.mkdir()
    pd.DataFrame({"zscore_fcf_yield_sz": [float("nan")]}).to_parquet(cached)
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs["period"])
        raise TimeoutError("模拟不可用")

    client = SimpleNamespace(_query_with_pagination=fail)
    for _ in range(2):
        cashflow_refresh.refresh_empty_cashflow(tmp_path, DAY, client, {})
    assert calls == ["20260930", "20260930"]
    assert note.read_bytes() == initial
    assert not (tmp_path / "raw/cashflow/observed_revisions").exists()
