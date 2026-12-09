"""使用小型原始分区核验财报增量、同报告期修订和有凭据的空日。"""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.lazybull.data.structured_sync import append_versions, sync_event
from src.lazybull.data.tushare_client import TushareClient
from src.lazybull.data import ensure, structured_sync
from src.lazybull.data.market_history import day_path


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
