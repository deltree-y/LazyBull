"""国内数据源的 HTTP 直连策略。消息推送等非数据请求不使用此模块。"""

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import requests


def configure_direct_session(session: requests.Session) -> None:
    """仅为数据源专用会话关闭代理，保留用户指定的 CA 证书。"""
    session.trust_env = False
    session.proxies.clear()
    bundle = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("CURL_CA_BUNDLE")
    if bundle:
        session.verify = bundle


def domestic_session() -> requests.Session:
    """创建国内取数会话，由调用方在下载完成后关闭。"""
    session = requests.Session()
    configure_direct_session(session)
    return session


def domestic_request(method: str, url: str, **kwargs: Any) -> requests.Response:
    """单次国内取数，连接与重定向都使用同一专用会话。"""
    with domestic_session() as session:
        if kwargs.get("verify") is True:
            kwargs["verify"] = session.verify
        return session.request(method, url, **kwargs)


# SDK 自行创建连接，无法传入 Session。TuShare Pro 的旧版端点使用 waditu，
# 实时行情、efinance 和 AKShare 分别访问新浪与东方财富（含动态编号子域）。
_SDK_DOMAINS = (
    "api.tushare.pro",
    "api.waditu.com",
    ".sinajs.cn",
    ".sina.com.cn",
    ".sina.cn",
    ".eastmoney.com",
)
_LOCK = threading.Lock()
_active = 0
_saved: dict[str, str | None] = {}


def bypass_sdk_proxy(*, lcd: bool = False) -> bool:
    """沿用原下载与 LCD 的显式退出开关。"""
    key = "LAZYBULL_FETCH_BYPASS_PROXY" if lcd else "LAZYBULL_DOWNLOAD_BYPASS_PROXY"
    return os.getenv(key, "1").strip().lower() not in {"0", "false", "off", "no"}


def _add_sdk_domains() -> None:
    """先同时保存两种拼写，兼容 Windows 环境变量大小写不敏感。"""
    _saved.update({key: os.getenv(key) for key in ("NO_PROXY", "no_proxy")})
    entries = [item.strip() for value in _saved.values() if value for item in value.split(",")]
    combined = dict.fromkeys(item for item in entries if item)
    combined.update(dict.fromkeys(_SDK_DOMAINS))
    value = "*" if "*" in combined else ",".join(combined)
    for key in _saved:
        os.environ[key] = value


@contextmanager
def sdk_network(*, lcd: bool = False) -> Iterator[None]:
    """并发 SDK 调用共享临时域名例外，最后一个退出时恢复，网络等待期间不持锁。"""
    global _active
    if not bypass_sdk_proxy(lcd=lcd):
        yield
        return
    with _LOCK:
        if not _active:
            _add_sdk_domains()
        _active += 1
    try:
        yield
    finally:
        with _LOCK:
            _active -= 1
            if not _active:
                for key, value in _saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                _saved.clear()
