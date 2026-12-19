# -*- coding: utf-8 -*-
"""国内数据请求的离线回归，在 HTTP 适配器边界观察最终选用的代理。"""

import ast
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pandas as pd
import pytest
import requests
from requests.utils import get_environ_proxies, select_proxy

from src.lazybull.common.data_network import bypass_sdk_proxy, domestic_session, sdk_network
from src.lazybull.data import sw_industry_pit
from src.lazybull.data.tushare_client import TushareClient, core

PROXY = "http://proxy.invalid:8080"


@pytest.fixture(autouse=True)
def _clear_flag(monkeypatch):
    for key in ("LAZYBULL_DOWNLOAD_BYPASS_PROXY", "LAZYBULL_FETCH_BYPASS_PROXY"):
        monkeypatch.delenv(key, raising=False)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(key, PROXY)
        monkeypatch.setenv(key.lower(), PROXY)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "existing.invalid")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "custom-ca.pem")


def _proxy(url: str) -> str | None:
    return select_proxy(url, get_environ_proxies(url))


class TestShouldBypassProxyForDownload:
    """开关读取：单变量直读、单默认值。"""

    def test_default_true(self, _clear_flag):
        assert bypass_sdk_proxy() is True

    def test_true_when_one(self, monkeypatch):
        monkeypatch.setenv("LAZYBULL_DOWNLOAD_BYPASS_PROXY", "1")
        assert bypass_sdk_proxy() is True

    def test_false_when_zero(self, monkeypatch):
        monkeypatch.setenv("LAZYBULL_DOWNLOAD_BYPASS_PROXY", "0")
        assert bypass_sdk_proxy() is False

    def test_false_when_off_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("LAZYBULL_DOWNLOAD_BYPASS_PROXY", "OFF")
        assert bypass_sdk_proxy() is False

    def test_true_when_other_value(self, monkeypatch):
        monkeypatch.setenv("LAZYBULL_DOWNLOAD_BYPASS_PROXY", "yes")
        assert bypass_sdk_proxy() is True


@pytest.fixture
def sent(monkeypatch):
    calls = []

    def send(self, request, **kwargs):
        calls.append((request.url, select_proxy(request.url, kwargs["proxies"]), kwargs))
        response = requests.Response()
        response.status_code = 200
        response.request = request
        response.url = request.url
        response._content = b'{"code":0,"data":{"fields":["col"],"items":[[1]]}}'
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    return calls


@pytest.mark.parametrize("official", [False, True])
def test_tushare_query_without_cli(monkeypatch, sent, official):
    """直接调用纸面 HTTPS 和原始下载 SDK，均不依赖脚本清代理。"""
    monkeypatch.setattr(core.ts, "set_token", lambda token: None)
    monkeypatch.setattr(core, "get_tushare_settings", lambda: {
        "max_retries": 1, "retry_delay": 0, "rate_limit": 500,
        "rate_limit_error_keywords": [], "retry_rate_limit_sleep": 0,
    })
    client = TushareClient(token="test-only", official_https=official, verbose=False)
    frame = client.query("index_classify", fields="col")
    assert frame.col.tolist() == [1]
    assert len(sent) == 1
    url, proxy, options = sent[0]
    assert proxy is None
    assert options["verify"] == "custom-ca.pem"
    if official:
        assert url == "https://api.tushare.pro/"
        assert options["timeout"] == (8, 45)
    assert os.environ["NO_PROXY"] == "existing.invalid"
    assert _proxy("https://external.invalid") == PROXY


def test_realtime_quote_uses_sdk_context(monkeypatch):
    def quote(ts_code):
        assert _proxy("http://hq.sinajs.cn/") is None
        return pd.DataFrame({"ts_code": [ts_code]})

    monkeypatch.setattr(core.ts, "realtime_quote", quote)
    client = object.__new__(TushareClient)
    assert len(client.get_realtime_quote("000001.SZ")) == 1
    assert _proxy("http://hq.sinajs.cn/") == PROXY


def test_sw_download_both_attempts_direct(monkeypatch):
    attempts = []

    def send(self, request, **kwargs):
        assert select_proxy(request.url, kwargs["proxies"]) is None
        attempts.append(kwargs["verify"])
        if len(attempts) == 1:
            raise requests.exceptions.SSLError("test")
        response = requests.Response()
        response.status_code = 200
        response._content = b" " * 1024
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    monkeypatch.setattr(pd, "read_excel", lambda stream: pd.DataFrame([[1, 2, 3, 4]]))
    assert not sw_industry_pit.fetch_history_raw().attrs["tls_verified"]
    assert attempts == ["custom-ca.pem", False]


def test_direct_session_ignores_system_proxy_even_on_redirect(monkeypatch):
    urls = []

    def send(self, request, **kwargs):
        assert select_proxy(request.url, kwargs["proxies"]) is None
        urls.append(request.url)
        response = requests.Response()
        response.request = request
        response.url = request.url
        response._content = b""
        response.status_code = 200
        if len(urls) == 1:
            response.status_code = 302
            response.headers["Location"] = "https://static.cninfo.com.cn/file"
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    monkeypatch.setattr(requests.sessions, "get_environ_proxies", lambda *a, **kw: {"all": PROXY})
    with domestic_session() as session:
        session.get("https://www.cninfo.com.cn/")
    assert len(urls) == 2


def test_concurrent_sdk_exit_and_error_restore():
    entered, release = Event(), Event()

    def worker():
        with sdk_network(lcd=True):
            entered.set()
            assert release.wait(5)
            assert _proxy("https://push2.eastmoney.com") is None
            assert _proxy("https://external.invalid") == PROXY

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with pytest.raises(RuntimeError, match="test"):
                with sdk_network():
                    task = pool.submit(worker)
                    assert entered.wait(5)
                    assert _proxy("https://existing.invalid") is None
                    raise RuntimeError("test")
        finally:
            release.set()
        task.result()
    assert os.environ["NO_PROXY"] == "existing.invalid"
    assert _proxy("https://push2.eastmoney.com") == PROXY


@pytest.mark.parametrize("original", [None, "*"])
def test_absent_and_wildcard_no_proxy(monkeypatch, original):
    if original is None:
        monkeypatch.delenv("NO_PROXY")
    else:
        monkeypatch.setenv("NO_PROXY", original)
    with sdk_network():
        assert _proxy("https://api.tushare.pro") is None
        if original:
            assert _proxy("https://external.invalid") is None
    assert os.getenv("NO_PROXY") == original


def test_sdk_explicit_opt_out(monkeypatch):
    monkeypatch.setenv("LAZYBULL_DOWNLOAD_BYPASS_PROXY", "0")
    with sdk_network():
        assert _proxy("https://api.tushare.pro") == PROXY
        assert os.environ["NO_PROXY"] == "existing.invalid"


def test_data_downloads_do_not_open_unconfigured_requests_sessions():
    """新入口绕过统一网络层时，在接入阶段暴露问题。"""
    root = Path(__file__).resolve().parents[1]
    calls = []
    for folder in ("src/lazybull/data", "scripts/raw_download", "scripts/respi", "scripts/v2_p7"):
        for path in (root / folder).rglob("*.py"):
            source = path.read_text(encoding="utf-8-sig")
            if "import requests" not in source:
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call) and ast.unparse(node.func) in {
                    "requests.Session", "requests.session", "requests.get",
                    "requests.post", "requests.request",
                }:
                    calls.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not calls, f"请经 common.data_network 选择国内取数会话：{calls}"
