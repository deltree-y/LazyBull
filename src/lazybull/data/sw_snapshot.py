"""正式 HTTPS 申万快照与分路复核。"""

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd
import requests
from loguru import logger

from .sw_mapping import (
    CODE_FIELDS,
    INDEXES,
    LEVELS,
    MEMBER_FIELDS,
    SourceConflict,
    normalize_codes,
)
from .sw_transition import shanghai
from .tushare_client import TushareClient
from .tushare_client.core import _RATE_LIMIT_MSG_FREQ, ClientCoreMixin, _is_rate_limit_error

QUERY_ERRORS = (requests.RequestException, OSError, ValueError, KeyError, TypeError)
logger = logger.bind(module="sw_snapshot")


class CollectionError(RuntimeError):
    """只公开受控分类和请求范围，避免供应商异常夹带凭证。"""

    def __init__(self, reason: str, status: str, scope: str) -> None:
        super().__init__(f"{scope} {reason}")
        self.reason, self.status, self.scope = reason, status, scope


def _category(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, _SafeQueryError):
        return exc.reason, "needs_evidence"
    message = str(exc)
    if isinstance(exc, requests.exceptions.SSLError):
        return "tls_failure", "needs_evidence"
    if isinstance(exc, requests.exceptions.Timeout):
        return "timeout", "needs_evidence"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"http_{exc.response.status_code}", "needs_evidence"
    if any(key in message for key in ("限流", "频率超限", "频次超限", "rate limit")):
        return "rate_limited", "needs_evidence"
    if isinstance(exc, (requests.ConnectionError, OSError)):
        return "connection_failure", "needs_evidence"
    if any(key in message for key in ("权限", "积分", "token")):
        return "permission_or_credentials", "needs_evidence"
    if _scope_required(message):
        return "scope_required", "needs_evidence"
    if any(key in message for key in ("字段与请求", "没有进展", "未取得空尾页")):
        return "pagination_contract_failed", "blocked"
    return "provider_response_error", "needs_evidence"


def _scope_required(message: str) -> bool:
    if "不支持全市场" in message:
        return True
    required = any(key in message for key in ("必须指定", "至少输入", "至少提供", "不能为空"))
    return required and any(
        key in message
        for key in (
            "l1_code",
            "l2_code",
            "l3_code",
            "ts_code",
            "行业代码",
            "指数代码",
        )
    )


class _SafeQueryError(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason} {detail}".strip())
        self.reason = reason


class SwDailyClient(TushareClient):
    """在正式客户端记录重试日志前遮蔽申万供应商异常正文。"""

    def _query_provider(self, api_name: str, fields: str | None, params: dict) -> pd.DataFrame:
        if api_name not in {"index_member_all", "index_classify"}:
            return super()._query_provider(api_name, fields, params)
        try:
            return super()._query_provider(api_name, fields, params)
        except QUERY_ERRORS as exc:
            reason, _ = _category(exc)
            message = str(exc)
            detail = self._safe_retry_detail(reason, message)
            raise _SafeQueryError(reason, detail) from None

    def _safe_retry_detail(self, reason: str, message: str) -> str:
        if reason == "scope_required":
            return "请确认参数"
        if reason in {"http_429", "rate_limited"} or _is_rate_limit_error(
            message, self._rate_limit_keywords
        ):
            freq = _RATE_LIMIT_MSG_FREQ.search(message)
            return f"频率超限({int(freq[1])}次/分钟)" if freq else "频率超限"
        return ""


@dataclass
class _PageCounter:
    client: Any
    sizes: list[int] = field(default_factory=list)
    pages: list[pd.DataFrame] = field(default_factory=list)
    offsets: list[int] = field(default_factory=list)
    requests: int = 0

    def query(self, api_name: str, **kwargs: Any) -> pd.DataFrame:
        self.requests += 1
        self.offsets.append(kwargs["offset"])
        frame = self.client.query(api_name, **kwargs)
        if isinstance(frame, pd.DataFrame):
            self.sizes.append(len(frame))
            self.pages.append(frame.copy())
        return frame


@dataclass
class Capture:
    raw: pd.DataFrame
    codes: pd.DataFrame
    observed: pd.Timestamp
    receipts: list[dict]
    attempt: int
    mode: str
    raw_codes: pd.DataFrame


@dataclass
class _Collector:
    client: Any
    now: Callable[[], pd.Timestamp]
    save: Callable[[str, pd.DataFrame, dict], None]
    receipts: list[dict] = field(default_factory=list)

    def query(
        self, scope: str, api: str, fields: list[str], limit: int, **params: str
    ) -> pd.DataFrame:
        counter = _PageCounter(self.client)
        start = shanghai(self.now())
        state = "complete"
        result = pd.DataFrame(columns=fields)
        try:
            result = ClientCoreMixin._query_with_pagination(
                counter, api, page_limit=limit, fields=fields, **params
            )
            if any(size > limit for size in counter.sizes):
                raise SourceConflict("page_exceeds_limit")
        except SourceConflict as exc:
            state = exc.reason
            raise
        except QUERY_ERRORS as exc:
            state, status = _category(exc)
            raise CollectionError(state, status, scope) from None
        finally:
            raw = (
                pd.concat(counter.pages, ignore_index=True)
                if counter.pages
                else pd.DataFrame(columns=fields)
            )
            finish = shanghai(self.now())
            record = {
                "scope": scope,
                "api": api,
                "fields": fields,
                "params": params,
                "limit": limit,
                "started_at": start.isoformat(timespec="microseconds"),
                "finished_at": finish.isoformat(timespec="microseconds"),
                "seconds": (finish - start).total_seconds(),
                "requests": counter.requests,
                "pages": len(counter.sizes),
                "offsets": counter.offsets,
                "page_rows": counter.sizes,
                "rows": len(raw),
                "unique_rows": len(result),
                "state": state,
            }
            self.receipts.append(record)
            self.save(scope, raw, record)
            logger.info(
                "{} {} {} 页、{} 行 {}",
                finish.isoformat(timespec="microseconds"),
                scope,
                len(counter.sizes),
                len(raw),
                state,
            )
        return result

    def members(self, scope: str, **params: str) -> pd.DataFrame:
        frame = self.query(scope, "index_member_all", MEMBER_FIELDS, 2000, is_new="Y", **params)
        for key, value in params.items():
            wrong = ~frame[key].astype("str").fillna("").eq(value)
            if wrong.any():
                raise SourceConflict("wrong_requested_level", frame.loc[wrong])
        return frame


def _classifications(collector: _Collector, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for level in LEVELS:
        frame = collector.query(
            f"{prefix}_codes_{level}",
            "index_classify",
            CODE_FIELDS,
            3000,
            src="SW2021",
            level=level,
        )
        if frame.empty or not frame.level.astype("str").fillna("").eq(level).all():
            raise SourceConflict(f"missing_or_invalid_classify_{level}", frame)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), normalize_codes(frames)


def _by_level(collector: _Collector, codes: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return pd.concat(
        [
            collector.members(f"{prefix}_{code}", l1_code=code)
            for code in codes.loc[codes.level.eq("L1"), "index_code"]
        ],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)


def _rows(frame: pd.DataFrame) -> set[tuple]:
    keys = ["ts_code", *INDEXES, "in_date", "out_date", "is_new"]
    return set(frame[keys].astype("str").fillna("").itertuples(index=False, name=None))


def _market(collector: _Collector, prefix: str, mode: str) -> pd.DataFrame | None:
    if mode == "by_l1":
        return None
    try:
        return collector.members(f"{prefix}_market")
    except CollectionError as exc:
        if exc.reason != "scope_required":
            raise
        return None


def fetch_snapshot(
    client: Any,
    now: Callable[[], pd.Timestamp],
    *,
    requires_crosscheck: Callable[[pd.DataFrame, pd.DataFrame], bool] | None = None,
    mode: str = "market",
    save: Callable[[str, pd.DataFrame, dict], None] = lambda scope, frame, record: None,
) -> Capture:
    """首次及有疑点时独立分组复核，矛盾后完整重取一次。"""
    collector = _Collector(client, now, save)
    for attempt in (1, 2):
        prefix = f"attempt{attempt}"
        raw_codes, codes = _classifications(collector, prefix)
        market = _market(collector, prefix, mode)
        crosscheck = market is not None and (
            attempt == 2 or requires_crosscheck is None or requires_crosscheck(codes, market)
        )
        partitioned = _by_level(collector, codes, prefix) if market is None or crosscheck else None
        if crosscheck and _rows(market) != _rows(partitioned):
            continue
        raw = partitioned if market is None else market
        if raw.empty:
            raise SourceConflict("empty_members_batch")
        observed = shanghai(now())
        active_mode = "by_l1" if market is None else "market"
        return Capture(raw, codes, observed, collector.receipts, attempt, active_mode, raw_codes)
    raise SourceConflict("source_unstable")
