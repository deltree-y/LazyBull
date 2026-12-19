"""只读冻结输入，按正式 HTTPS 客户端采集并独立交叉核对。"""

from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
import requests
from loguru import logger

from src.lazybull.data.market_history import market_calendar
from src.lazybull.data.sw_industry_pit import market_close
from src.lazybull.data.tushare_client.core import ClientCoreMixin

from .e4a_sw_mapping import (
    CODE_FIELDS,
    INDEXES,
    LEVELS,
    MEMBER_FIELDS,
    SourceConflict,
    normalize_codes,
)

SHANGHAI = "Asia/Shanghai"
READ_ERRORS = (OSError, ValueError, KeyError, TypeError)
QUERY_ERRORS = (requests.RequestException, OSError, ValueError, KeyError, TypeError)
logger = logger.bind(module="e4a_sw_source")


class CollectionError(RuntimeError):
    """只公开受控分类和请求范围，避免供应商异常夹带凭证。"""

    def __init__(self, reason: str, status: str, scope: str) -> None:
        super().__init__(f"{scope} {reason}")
        self.reason, self.status, self.scope = reason, status, scope


def pin_inputs(paths: Iterable[Path]) -> dict[Path, str | None]:
    result = {}
    for path in paths:
        if not path.is_file():
            result[path] = None
            continue
        with path.open("rb") as stream:
            result[path] = file_digest(stream, "sha256").hexdigest()
    return result


def read_reference(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    return (
        pd.read_parquet(root / "raw/sw_industry_history.parquet"),
        pd.read_parquet(root / "clean/sw_industry_code_table.parquet"),
        market_calendar(root),
    )


def shanghai(now: pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(now)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("观测时刻须带真实时区")
    return stamp.tz_convert(SHANGHAI)


def local_time(now: pd.Timestamp) -> pd.Timestamp:
    return shanghai(now).tz_localize(None)


def first_close(sessions: list[str], now: pd.Timestamp) -> str | None:
    local = local_time(now)
    day = local.strftime("%Y%m%d")
    return next((d for d in sessions if d >= day and market_close(d) >= local), None)


def _category(exc: Exception) -> tuple[str, str]:
    message = str(exc)
    if isinstance(exc, requests.exceptions.SSLError):
        return "tls_failure", "needs_evidence"
    if isinstance(exc, requests.exceptions.Timeout):
        return "timeout", "needs_evidence"
    if isinstance(exc, (requests.ConnectionError, OSError)):
        return "connection_failure", "needs_evidence"
    if any(key in message for key in ("权限", "积分", "token")):
        return "permission_or_credentials", "needs_evidence"
    if any(key in message for key in ("必须指定", "至少输入", "参数", "至少提供", "不能为空")):
        return "query_rejected", "needs_evidence"
    if any(key in message for key in ("字段与请求", "没有进展", "未取得空尾页")):
        return "pagination_contract_failed", "blocked"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"http_{exc.response.status_code}", "needs_evidence"
    return "provider_response_error", "needs_evidence"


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
        start = self.now()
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
            finish = self.now()
            record = {
                "scope": scope,
                "api": api,
                "fields": fields,
                "params": params,
                "limit": limit,
                "started_at": start.isoformat(),
                "finished_at": finish.isoformat(),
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
                finish.isoformat(),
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


def _partitioned(
    collector: _Collector, codes: pd.DataFrame, prefix: str, level: str
) -> pd.DataFrame:
    key = f"{level.lower()}_code"
    frames = [
        collector.members(f"{prefix}_{code}", **{key: code})
        for code in codes.loc[codes.level.eq(level), "index_code"]
    ]
    return pd.concat(frames, ignore_index=True).drop_duplicates(ignore_index=True)


def _independent(collector: _Collector, codes: pd.DataFrame, prefix: str) -> pd.DataFrame:
    try:
        return collector.members(f"{prefix}_market")
    except CollectionError as exc:
        if exc.reason != "query_rejected":
            raise
    return _partitioned(collector, codes, f"{prefix}_l3", "L3")


def _collect_codes(collector: _Collector, prefix: str) -> pd.DataFrame:
    frames = [
        collector.query(
            f"{prefix}_codes_{lvl}", "index_classify", CODE_FIELDS, 3000, src="SW2021", level=lvl
        )
        for lvl in LEVELS
    ]
    for lvl, frame in zip(LEVELS, frames):
        if frame.empty or not frame.level.astype("str").fillna("").eq(lvl).all():
            raise SourceConflict(f"missing_or_invalid_classify_{lvl}", frame)
    return normalize_codes(frames)


def _member_difference(primary: pd.DataFrame, independent: pd.DataFrame) -> pd.DataFrame:
    keys = ["ts_code", *INDEXES]
    return (
        primary[keys]
        .drop_duplicates()
        .merge(independent[keys].drop_duplicates(), on=keys, how="outer", indicator=True)
        .query("_merge != 'both'")
        .reset_index(drop=True)
    )


def fetch_snapshot(
    client: Any,
    now: Callable[[], pd.Timestamp],
    save: Callable[[str, pd.DataFrame, dict], None] = lambda scope, frame, record: None,
) -> Capture:
    """批次不一致至多重取一次，保留所有已收到的页与范围。"""
    collector = _Collector(client, now, save)
    for attempt in (1, 2):
        prefix = f"attempt{attempt}"
        codes = _collect_codes(collector, prefix)
        primary = _partitioned(collector, codes, f"{prefix}_l1", "L1")
        independent = _independent(collector, codes, prefix)
        observed = now()
        if primary.empty or independent.empty:
            raise SourceConflict("empty_members_batch")
        difference = _member_difference(primary, independent)
        save(f"{prefix}_cross_keys", difference, {"rows": len(difference)})
        if difference.empty:
            return Capture(primary, codes, observed, collector.receipts, attempt)
    raise SourceConflict("source_unstable", difference)
