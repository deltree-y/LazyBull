"""钉钉 trade 与 pos 的命令路由、收益对照及移动端展示。"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import bot_service
from src.lazybull.data.tushare_client import TushareClient
from src.lazybull.v2.hosts.paper import positions_mobile
from src.lazybull.v2.hosts.paper.state_store import PaperStateStore

START = "20261210"
LAST = "20261218"
NEXT = "20261221"


def _send(handler: bot_service.SimpleHandler, command: str) -> None:
    callback = SimpleNamespace(data={"msgtype": "text", "text": {"content": command}})
    handler.process(callback)


@pytest.fixture
def bot(monkeypatch):
    handler = bot_service.SimpleHandler()
    text, markdown = [], []
    monkeypatch.setattr(handler, "_safe_reply", lambda message, _: text.append(message))
    monkeypatch.setattr(
        handler, "_safe_reply_markdown", lambda title, message, _: markdown.append((title, message))
    )
    return handler, text, markdown


@pytest.mark.parametrize("command", ["trade", "trade next", f"trade {NEXT}"])
def test_trade_default_and_explicit_dates(bot, monkeypatch, command: str) -> None:
    handler, _, markdown = bot
    executed = []
    monkeypatch.setattr(handler, "_resolve_next_trade_date", lambda: NEXT)
    monkeypatch.setattr(bot_service, "_is_ah_intraday_now", lambda: False)
    monkeypatch.setattr(bot_service, "resolve_entry_engine", lambda: "v2")

    def execute(day, progress_callback):
        executed.append(day)
        return "交易完成", day

    monkeypatch.setattr(bot_service, "execute_trade", execute)
    _send(handler, command)
    assert executed == [NEXT]
    assert markdown[0][0] == "交易结果"


@pytest.fixture
def account(tmp_path: Path, monkeypatch) -> PaperStateStore:
    store = PaperStateStore(root_path=str(tmp_path / "paper"))
    (store.root_path / "config.yaml").write_text(
        f"initial_capital: 4000\naccount_start_date: '{START}'\n", encoding="utf-8"
    )
    store._atomic_write_json(store.state_path / "last_trade_date.json", {"last_trade_date": LAST})
    stock = {"buy_price": 10.0, "buy_cost": 0.0, "buy_date": START}
    store._atomic_write_json(
        store.state_path / "account.json",
        {
            "cash": 50.0,
            "last_update": LAST,
            "positions": {
                "000001.SZ": {**stock, "shares": 100},
                "000002.SZ": {**stock, "shares": 125, "buy_date": "20261215"},
                "000003.SZ": {**stock, "shares": 150},
            },
        },
    )
    clean = tmp_path / "clean"
    (clean / "daily").mkdir(parents=True)
    pd.DataFrame(
        {"ts_code": ["000001.SZ", "000002.SZ"], "close": [9.0, 12.0], "pre_close": [10.0, 10.0]}
    ).to_parquet(clean / "daily" / "2026-12-18.parquet")
    pd.DataFrame({"ts_code": ["000001.SZ", "000002.SZ"], "name": ["平安银行", "万科A"]}).to_parquet(
        clean / "stock_basic.parquet"
    )
    monkeypatch.setattr(bot_service, "resolve_entry_engine", lambda: "v2")
    monkeypatch.setattr(bot_service, "PaperStateStore", lambda **kwargs: store)
    monkeypatch.setattr(bot_service, "get_data_root", lambda: str(tmp_path))
    return store


@pytest.mark.parametrize("command", ["pos", "positions", "pos 2026-12-18"])
def test_pos_compact_rows_and_exact_benchmark_dates(
    account, bot, monkeypatch, command: str
) -> None:
    handler, text, markdown = bot
    calls = []
    cols = ["ts_code", "trade_date", "pre_close", "close"]

    def query(self, api_name, fields, ts_code, trade_date, limit, offset):
        calls.append((trade_date, offset))
        assert (api_name, fields, ts_code) == ("index_daily", ",".join(cols), "000903.SH")
        if offset:
            return pd.DataFrame(columns=cols)
        points = {START: (1000.0, 1010.0), LAST: (1030.0, 1040.0)}
        return pd.DataFrame([(ts_code, trade_date, *points[trade_date])], columns=cols)

    monkeypatch.setenv("TS_TOKEN", "fixture")
    monkeypatch.setattr(TushareClient, "query", query)
    _send(handler, command)

    assert not text
    assert calls == [(START, 0), (START, 1), (LAST, 0), (LAST, 1)]
    title, message = markdown[0]
    assert title == "持仓概览"
    assert f"{START} 至 {LAST}" in message
    assert "账户 -1.25% · 中证A100 +4.00%" in message
    assert all(column not in message for column in ("市值", "权重", "现价"))
    rows = [
        line.replace("\u00a0", " ")
        for line in message.splitlines()
        if line.startswith('<font size="2">000')
    ]
    assert len(rows) == 3
    assert all(value in rows[0] for value in ("000002.SZ", "万科A", "1.25", "+20.00%"))
    assert all(value in rows[1] for value in ("000001.SZ", "平安银行", "-10.00%"))
    assert "000003.SZ" in rows[2] and "—" in rows[2]
    assert message.index("累计收益") < message.index("持仓收益")


def test_pos_benchmark_error_preserves_portfolio(account, bot, monkeypatch) -> None:
    handler, text, markdown = bot
    client = SimpleNamespace(
        _query_with_pagination=lambda *args, **kwargs: pd.DataFrame(
            [{"ts_code": "000903.SH", "trade_date": "20261209", "pre_close": 990, "close": 1000}]
        )
    )
    monkeypatch.setattr(positions_mobile, "TushareClient", lambda **kwargs: client)
    _send(handler, "pos")
    assert not text
    assert "账户 -1.25% · 中证A100 —" in markdown[0][1]
    assert "万科A" in markdown[0][1]


def test_pos_no_trade_record(account, bot, monkeypatch) -> None:
    handler, text, markdown = bot
    monkeypatch.setattr(account, "load_last_trade_date", lambda: None)
    _send(handler, "pos")
    assert text == ["当前账户暂无交易记录"]
    assert not markdown


def test_pos_legacy_reads_last_trade_date(bot, monkeypatch) -> None:
    handler, text, markdown = bot
    monkeypatch.setattr(bot_service, "resolve_entry_engine", lambda: "legacy")
    monkeypatch.setattr(
        bot_service, "PaperStorage", lambda: SimpleNamespace(load_last_trade_date=lambda: LAST)
    )
    monkeypatch.setattr(bot_service, "format_positions_mobile", lambda day: f"持仓 {day}")
    _send(handler, "pos")
    assert not text
    assert markdown == [("持仓概览", f"持仓 {LAST}")]
