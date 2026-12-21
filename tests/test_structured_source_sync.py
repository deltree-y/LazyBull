"""使用小型原始分区核验财报增量、同报告期修订和有凭据的空日。"""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.lazybull.data.structured_sync import append_versions, sync_event
from src.lazybull.data.tushare_client import TushareClient
from src.lazybull.data import ensure, structured_sync
from src.lazybull.data.market_history import MarketSources, day_path


def test_append_preserves_original_rows_and_accepts_first_reported_value(tmp_path):
    path = tmp_path / "quarter.parquet"
    old = pd.DataFrame({"ts_code": ["A"], "ann_date": ["20261029"], "profit": [None]})
    old.to_parquet(path, index=False)
    new = pd.DataFrame(
        {
            "ts_code": ["A", "A"],
            "ann_date": ["20261029", "20261030"],
            "profit": [float("nan"), 23.0],
        }
    )
    schema = pq.read_schema(path)
    assert pa.types.is_null(schema.field("profit").type)
    assert append_versions(path, new, schema) == 1
    assert append_versions(path, new, schema) == 0
    restored = pd.read_parquet(path)
    assert restored.ann_date.tolist() == ["20261029", "20261030"]
    assert pd.isna(restored.profit[0]) and restored.profit[1] == 23.0


def test_empty_announcement_needs_real_response_schema(tmp_path):
    origin = tmp_path / "raw/stk_holdernumber.parquet"
    origin.parent.mkdir()
    columns = ["ts_code", "ann_date", "end_date", "holder_num"]
    pd.DataFrame([["A", "20261029", "20260930", 17]], columns=columns).to_parquet(origin)
    client = TushareClient.__new__(TushareClient)
    client.query = lambda *args, **kwargs: pd.DataFrame(columns=columns)
    assert sync_event(tmp_path, client, "stk_holdernumber", "20261030", "20261030") == 0
    client.query = lambda *args, **kwargs: pd.DataFrame()
    with pytest.raises(ValueError, match="字段"):
        sync_event(tmp_path, client, "stk_holdernumber", "20261030", "20261030")


def test_first_day_repairs_warmup_sessions_and_full_macd_prefix(tmp_path, monkeypatch):
    from src.lazybull.data import Storage, market_history

    monkeypatch.setattr(market_history, "PRICE_LOOKBACK_DAYS", 3)
    dates = ["20261028", "20261029", "20261030", "20261102", "20261103"]
    root = tmp_path / "data"
    for stamp in dates[:2]:
        for area in ("raw/daily", "raw/adj_factor"):
            path = day_path(root, area, stamp)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    day_path(root, "raw/adj_factor", dates[0]).unlink()
    actual, cleaned = [], []

    def sync(_root, _client, stamp, families=structured_sync.MARKET):
        actual.append((stamp, families))
        return {"daily": 5000}

    monkeypatch.setattr(structured_sync, "sync_market", sync)
    monkeypatch.setattr(structured_sync, "sync_listings", lambda *args: None)
    monkeypatch.setattr(
        ensure,
        "ensure_clean_data_for_date",
        lambda storage, loader, cleaner, client, day: cleaned.append(day) or True,
    )
    counts, repaired = ensure._ensure_value_history(Storage(str(root)), object(), dates, dates[-1])
    assert counts == {"daily": 5000}
    assert repaired == {"macd_repaired_days": 1, "window_repaired_days": 2}
    assert actual == [(dates[0], ("daily", "adj_factor"))] + [
        (d, structured_sync.MARKET) for d in dates[-3:]
    ]
    assert cleaned == dates[-3:] and not (root / "paper").exists()


@pytest.fixture
def sparse_adjustments(tmp_path):
    """取自 2005-01-05 的两张 raw 日表；只在临时根复建有无复权观测的证券。"""
    day = "20050105"
    prices = pd.DataFrame(
        {"ts_code": ["600403.SH", "600018.SH"], "trade_date": day, "close": [9.65, 15.14]}
    )
    factors = pd.DataFrame(
        {"ts_code": ["600403.SH", "000554.SZ"], "trade_date": day, "adj_factor": [1.8, 3.537]}
    )
    for area, frame in (("daily", prices), ("adj_factor", factors)):
        path = day_path(tmp_path, f"raw/{area}", day)
        path.parent.mkdir(parents=True)
        frame.to_parquet(path, index=False)
    return day, factors


def test_paper_sync_preserves_sparse_training_prices(tmp_path, sparse_adjustments):
    day, factors = sparse_adjustments
    path = day_path(tmp_path, "raw/adj_factor", day)
    before = path.read_bytes()
    counts = structured_sync.sync_market(tmp_path, object(), day, families=("daily", "adj_factor"))
    assert counts == {"daily": 2, "adj_factor": len(factors)}
    assert path.read_bytes() == before
    prices, _ = MarketSources(tmp_path, [day]).prices(day)
    assert prices.index.tolist() == ["600403.SH", "600018.SH"]
    assert prices.at["600403.SH", "close_adj"] == pytest.approx(9.65 * 1.8)
    assert prices.at["600018.SH", "close"] == 15.14
    assert pd.isna(prices.at["600018.SH", "adj_factor"])
    assert pd.isna(prices.at["600018.SH", "close_adj"])
    prior_day = "20050104"
    previous = pd.DataFrame(
        {"ts_code": ["600403.SH", "600018.SH"], "trade_date": prior_day, "close": [9.46, 15.02]}
    )
    previous.to_parquet(day_path(tmp_path, "raw/daily", prior_day), index=False)
    factors.assign(trade_date=prior_day).to_parquet(
        day_path(tmp_path, "raw/adj_factor", prior_day), index=False
    )
    hist = MarketSources(tmp_path, [prior_day, day]).macd(day)
    closes = pd.Series([9.46, 9.65]) * 1.8
    diff = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
    expected = 2 * (diff - diff.ewm(span=9, adjust=False).mean())
    assert hist.at["600403.SH"] == pytest.approx(expected.iat[-1])
    assert pd.isna(hist.at["600018.SH"])


@pytest.mark.parametrize("invalid", ["empty", "other_day", "duplicate", "no_match", "no_price"])
def test_paper_sync_rejects_invalid_factor_partition(tmp_path, sparse_adjustments, invalid):
    day, factors = sparse_adjustments
    cases = {
        "empty": factors.iloc[:0],
        "other_day": factors.assign(trade_date="20050104"),
        "duplicate": pd.concat([factors, factors.iloc[:1]], ignore_index=True),
        "no_match": factors.loc[factors.ts_code.eq("000554.SZ")],
        "no_price": factors.assign(adj_factor=[float("nan"), 3.537]),
    }
    cases[invalid].to_parquet(day_path(tmp_path, "raw/adj_factor", day), index=False)
    with pytest.raises(ValueError, match=day):
        structured_sync.sync_market(tmp_path, object(), day, families=("daily", "adj_factor"))


def test_full_paper_market_keeps_quoted_security_coverage_check(tmp_path, sparse_adjustments):
    day, _ = sparse_adjustments
    stock_keys = pd.read_parquet(
        day_path(tmp_path, "raw/daily", day), columns=["ts_code", "trade_date"]
    )
    for family in set(structured_sync.MARKET) - {"daily", "adj_factor"}:
        path = day_path(tmp_path, f"raw/{family}", day)
        path.parent.mkdir(parents=True)
        stock_keys.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=day):
        structured_sync.sync_market(tmp_path, object(), day)


@pytest.mark.parametrize(
    ("saved_locally", "empty", "message"),
    [
        (False, True, "TuShare 暂未返回数据，请待数据更新后重试"),
        (False, False, "交易日期不符，请核查数据来源（TuShare）"),
        (True, True, "本地分区为空，请核查"),
        (True, False, "交易日期不符，请核查数据来源（本地分区"),
    ],
)
def test_required_market_day_reports_data_source(tmp_path, saved_locally, empty, message):
    day, prior_day = "20261221", "20261218"
    path = day_path(tmp_path, "raw/cyq_perf", day)
    prior = day_path(tmp_path, "raw/cyq_perf", prior_day)
    prior.parent.mkdir(parents=True)
    prior_frame = pd.DataFrame({"ts_code": ["600000.SH"], "trade_date": [prior_day]})
    prior_frame.to_parquet(prior, index=False)
    invalid_frame = prior_frame.iloc[:0] if empty else prior_frame
    client = TushareClient.__new__(TushareClient)

    def query(api, *, trade_date, offset, **kwargs):
        assert not saved_locally
        assert (api, trade_date) == ("cyq_perf", day)
        return invalid_frame.iloc[offset:]

    client.query = query
    if saved_locally:
        invalid_frame.to_parquet(path, index=False)
        original = path.read_bytes()

    with pytest.raises(structured_sync.MarketDataValidationError, match=message) as error:
        structured_sync.sync_market(tmp_path, client, day, families=("cyq_perf",))

    assert "20261221 筹码成本和胜率（cyq_perf）" in str(error.value)
    if saved_locally:
        assert path.read_bytes() == original
    else:
        assert not path.exists()


def test_rejected_download_leaves_missing_day_retryable(tmp_path, sparse_adjustments):
    day, factors = sparse_adjustments
    sources = {}
    paths = {}
    for family in ("daily", "adj_factor"):
        path = day_path(tmp_path, f"raw/{family}", day)
        sources[family] = pd.read_parquet(path)
        paths[family] = path
        # 只留下提供 schema 的邻日分区；两张当日原件都须重新抓取。
        sources[family].assign(trade_date="20050104").to_parquet(
            path.with_name("2005-01-04.parquet"), index=False
        )
        path.unlink()
    sources["adj_factor"] = factors.loc[factors.ts_code.eq("000554.SZ")]
    fetches = []

    def query(api, *, offset, trade_date, fields, limit):
        assert trade_date == day and fields.split(",") == list(sources[api])
        fetches.append((api, offset))
        return sources[api].iloc[offset : offset + 1].copy()

    client = TushareClient.__new__(TushareClient)
    client.query = query
    with pytest.raises(ValueError, match=day):
        structured_sync.sync_market(tmp_path, client, day, families=("daily", "adj_factor"))
    assert not paths["adj_factor"].exists() and not paths["daily"].exists()
    fetches.clear()
    sources["adj_factor"] = factors
    structured_sync.sync_market(tmp_path, client, day, families=("daily", "adj_factor"))
    for family, path in paths.items():
        assert [offset for api, offset in fetches if api == family] == [0, 1, 2]
        pd.testing.assert_frame_equal(pd.read_parquet(path), sources[family])
    structured_sync.sync_market(tmp_path, object(), day, families=("daily", "adj_factor"))


def test_old_undated_restatement_keeps_first_actual_observation_date(tmp_path):
    path = tmp_path / "cashflow/2026-06-30.parquet"
    path.parent.mkdir()
    old = pd.DataFrame({"ann_date": ["20260801"], "profit": [10.0]})
    old.to_parquet(path, index=False)
    old_digest = path.read_bytes()
    late = old.assign(profit=11.0)
    assert structured_sync._save_observed_rows(path, late, "20261209", pq.read_schema(path)) == 1
    assert structured_sync._save_observed_rows(path, late, "20261210", pq.read_schema(path)) == 0
    saved = list((path.parent / "observed_revisions").glob("*/*.parquet"))
    assert len(saved) == 1 and saved[0].parent.name == "20261209"
    assert pd.read_parquet(saved[0]).profit.tolist() == [11.0] and path.read_bytes() == old_digest


def test_market_sync_lifts_empty_column_type_on_first_real_value(tmp_path):
    """整列为空的分区落成 null 类型后，真实停牌时段出现时须按实际值提升列类型。

    复现场景：`removed` reset 后首日 suspend_timing 全空（写出 null 类型分区），
    次日 TuShare 返回真实停牌时段，直接按最新分区 schema cast 会报
    `Unsupported cast from large_string to null`。
    """
    columns = ["ts_code", "trade_date", "suspend_timing", "suspend_type"]
    first, second = "20261102", "20261103"
    for day in (first, second):
        prices = pd.DataFrame({"ts_code": ["A.SH"], "trade_date": day, "close": [10.0]})
        factors = pd.DataFrame({"ts_code": ["A.SH"], "trade_date": day, "adj_factor": [1.0]})
        for area, frame in (("daily", prices), ("adj_factor", factors)):
            path = day_path(tmp_path, f"raw/{area}", day)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
    prior = day_path(tmp_path, "raw/suspend", "20261101")
    prior.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([["A.SH", "20261101", None, "S"]], columns=columns).to_parquet(prior, index=False)
    assert pa.types.is_null(pq.read_schema(prior).field("suspend_timing").type)
    batches = {
        first: pd.DataFrame([["A.SH", first, None, "S"]], columns=columns),
        second: pd.DataFrame([["A.SH", second, "09:30-10:30", "S"]], columns=columns),
    }

    def query(api, *, offset, trade_date, fields, limit):
        assert api == "suspend_d" and fields.split(",") == columns
        return batches[trade_date].iloc[offset : offset + limit].copy()

    client = TushareClient.__new__(TushareClient)
    client.query = query
    for day in (first, second):
        assert structured_sync.sync_market(tmp_path, client, day, families=("suspend",)) == {
            "suspend": 1
        }
    empty_day = pq.read_schema(day_path(tmp_path, "raw/suspend", first)).field("suspend_timing")
    assert pa.types.is_null(empty_day.type)
    saved = pd.read_parquet(day_path(tmp_path, "raw/suspend", second))
    assert saved.suspend_timing.tolist() == ["09:30-10:30"]
    typed = pq.read_schema(day_path(tmp_path, "raw/suspend", second)).field("suspend_timing")
    assert not pa.types.is_null(typed.type)


def test_margin_change_uses_twenty_observed_quotes_within_clean_market(tmp_path):
    from src.lazybull.v2.store.panel_builder import _complete_sparse_margin

    dates = pd.date_range("2012-01-02", periods=21, freq="21D").strftime("%Y%m%d").tolist()
    earlier = ["20100104", "20100617"]
    calendar = pd.DataFrame(
        {"exchange": "SSE", "is_open": 1, "cal_date": ["20050104", *earlier, *dates]}
    )
    (tmp_path / "raw").mkdir()
    calendar.to_parquet(tmp_path / "raw/trade_cal.parquet", index=False)
    clean = day_path(tmp_path, "clean/daily", dates[0])
    clean.parent.mkdir(parents=True)
    clean.touch()
    for i, stamp in enumerate([*earlier, *dates]):
        raw = day_path(tmp_path, "raw/margin_detail", stamp)
        raw.parent.mkdir(parents=True, exist_ok=True)
        rows = [["A", stamp, float(i + 1)]]
        if stamp in earlier or stamp in dates[1:]:
            rows.append(["B", stamp, float(i + 5)])
        pd.DataFrame(rows, columns=["ts_code", "trade_date", "rzye"]).to_parquet(raw, index=False)
    base = pd.DataFrame(
        {"ts_code": ["A", "B"], "rzye_chg_5": [None, None], "rzye_chg_20": [None, None]}
    )
    _complete_sparse_margin(tmp_path, dates[-1], base)
    assert base.loc[0, "rzye_chg_20"] == pytest.approx((23.0 - 3) / 3)
    assert pd.isna(base.loc[1, "rzye_chg_20"])
