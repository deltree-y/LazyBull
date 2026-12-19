"""申万正式分页与分路复核。"""

import pandas as pd
import pytest
import requests

from src.lazybull.data.sw_mapping import CODE_FIELDS, MEMBER_FIELDS, SourceConflict
from src.lazybull.data.sw_snapshot import CollectionError, SwDailyClient, fetch_snapshot
from src.lazybull.data.tushare_client.core import ClientCoreMixin

DAYS = ["20050104", "20261218", "20261221", "20261222", "20261223", "20261224"]
FRIDAY = "2026-12-18T15:00:00.000001+08:00"


def codes():
    mapping = [
        ("270000", "L1", "电子", "801080.SI"),
        ("270100", "L2", "电子组件", "801081.SI"),
        ("270108", "L3", "电子配件", "851081.SI"),
        ("270109", "L3", "电子器件", "851082.SI"),
    ]
    return pd.DataFrame([("SW2021", *row) for row in mapping], columns=CODE_FIELDS)


def members():
    return pd.DataFrame(
        [
            (
                "801080.SI",
                "电子",
                "801081.SI",
                "电子组件",
                "851081.SI",
                "电子配件",
                "300480.SZ",
                "甲",
                "20261218",
                None,
                "Y",
            ),
            (
                "801080.SI",
                "电子",
                "801081.SI",
                "电子组件",
                "851082.SI",
                "电子器件",
                "302132.SZ",
                "乙",
                "20261218",
                None,
                "Y",
            ),
        ],
        columns=MEMBER_FIELDS,
    )


def make_root(root):
    raw = root / "raw"
    clean = root / "clean"
    raw.mkdir(parents=True)
    clean.mkdir()
    pd.DataFrame(
        [
            ("300480", "20100104", "270109", "2010-01-04"),
            ("600000", "20100104", "270108", "2010-01-04"),
        ],
        columns=["code6", "in_date", "ind_code", "source_updated_at"],
    ).to_parquet(raw / "sw_industry_history.parquet", index=False)
    table = codes()
    pd.concat([table.assign(src="SW2014"), table], ignore_index=True).to_parquet(
        clean / "sw_industry_code_table.parquet", index=False
    )
    pd.DataFrame({"exchange": "SSE", "cal_date": DAYS, "is_open": 1}).to_parquet(
        raw / "trade_cal.parquet", index=False
    )
    daily = clean / "daily"
    daily.mkdir()
    quotes = pd.DataFrame({"ts_code": ["300480.SZ", "302132.SZ", "920097.BJ"]})
    quotes.to_parquet(daily / "2026-12-18.parquet", index=False)
    quotes.assign(market=["创业板", "创业板", "北交所"]).to_parquet(
        clean / "stock_basic.parquet", index=False
    )


class Client:
    def __init__(self):
        self.calls = []
        self.source = members()
        self.error = None
        self.disagree = False
        self.repeat = False
        self.bad_columns = False
        self.empty_level = False
        self.market_unsupported = False

    def query(self, api, *, fields, limit, offset, **params):
        self.calls.append((api, params, limit, offset))
        assert api in {"index_classify", "index_member_all"}
        assert "trade_date" not in params
        if self.error:
            raise self.error
        if api == "index_classify":
            assert fields.split(",") == CODE_FIELDS
            assert params["src"] == "SW2021"
            frame = codes().loc[lambda rows: rows.level.eq(params["level"])]
            if self.empty_level and params["level"] == "L2":
                frame = frame.iloc[:0]
        else:
            assert fields.split(",") == MEMBER_FIELDS
            assert params["is_new"] == "Y" and "src" not in params
            assert limit == 2000
            frame = self.source
            if "l1_code" in params:
                frame = frame.loc[frame.l1_code.eq(params["l1_code"])]
                if self.disagree:
                    frame = frame.iloc[:-1]
            elif self.market_unsupported:
                raise ValueError("必须指定 l1_code")
        end = offset + 1
        page = frame.iloc[0:1] if self.repeat else frame.iloc[offset:end]
        return page.drop(columns=fields.split(",")[0]) if self.bad_columns else page


def test_short_pages_and_first_crosscheck():
    client = Client()
    result = fetch_snapshot(client, lambda: pd.Timestamp(FRIDAY))
    assert result.raw.ts_code.tolist() == ["300480.SZ", "302132.SZ"]
    assert result.observed.isoformat(timespec="microseconds") == FRIDAY
    assert result.receipts[-2]["page_rows"] == [1, 1, 0]
    assert result.receipts[-1]["params"] == {"is_new": "Y", "l1_code": "801080.SI"}
    assert result.receipts[-1]["offsets"] == [0, 1, 2]
    repeat = fetch_snapshot(
        client, lambda: pd.Timestamp(FRIDAY), requires_crosscheck=lambda *_: False
    )
    assert len(repeat.receipts) == 4


@pytest.mark.parametrize(
    "flag,error",
    [
        ("repeat", "pagination_contract_failed"),
        ("bad_columns", "pagination_contract_failed"),
        ("empty_level", "missing_or_invalid_classify_L2"),
        ("disagree", "source_unstable"),
    ],
)
def test_source_faults(flag, error):
    client = Client()
    setattr(client, flag, True)
    with pytest.raises((CollectionError, SourceConflict), match=error):
        fetch_snapshot(client, lambda: pd.Timestamp(FRIDAY))
    if flag == "disagree":
        assert (
            sum(
                api == "index_classify" and opts["level"] == "L1" and offset == 0
                for api, opts, _, offset in client.calls
            )
            == 2
        )


@pytest.mark.parametrize(
    "fault,reason",
    [
        (requests.Timeout("secret body"), "timeout"),
        (ValueError("权限 secret body"), "permission_or_credentials"),
    ],
)
def test_request_failure_sanitized(fault, reason):
    client = Client()
    client.error = fault
    with pytest.raises(CollectionError, match=reason) as caught:
        fetch_snapshot(client, lambda: pd.Timestamp(FRIDAY))
    assert "secret" not in str(caught.value)


def test_official_wrapper_redacts_before_retry_log(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("TuShare token SECRET_BODY 无效")

    monkeypatch.setattr(ClientCoreMixin, "_query_provider", fail)
    client = object.__new__(SwDailyClient)
    client.max_retries = 1
    client._rate_limit_keywords = ["频率超限"]
    with pytest.raises(ValueError, match="permission_or_credentials") as caught:
        client.query("index_member_all", skip_rate_limit=True)
    assert "SECRET_BODY" not in str(caught.value)


def test_confirmed_scoped_mode():
    client = Client()
    client.market_unsupported = True
    result = fetch_snapshot(client, lambda: pd.Timestamp(FRIDAY))
    assert result.mode == "by_l1"
    client.calls.clear()
    fetch_snapshot(client, lambda: pd.Timestamp(FRIDAY), mode=result.mode)
    assert all("l1_code" in scope for api, scope, _, _ in client.calls if api == "index_member_all")
