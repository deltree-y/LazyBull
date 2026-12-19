"""固定 r3 的观察时点，封存补验所需行情与上市状态。"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from loguru import logger

from src.lazybull.data.market_history import day_path
from src.lazybull.data.sw_industry_pit import market_close

from . import e4a_sw_artifacts as artifacts
from .e4a_sw_mapping import SourceConflict
from .e4a_sw_source import CollectionError, _Collector, local_time, pin_inputs, shanghai

PARENT = "e4a_20261219_r3"
PARENT_SHA = "e548fc14627b545e577789238c788b4a695c227962dec8b126edc3bba761ba6a"
D, PRE, E = "20261130", "20261218", "20261221"
OBSERVED_AT = "2026-12-19T16:36:30.835771+08:00"
STATUS_FIELDS = ["ts_code", "name", "market", "list_status", "list_date", "delist_date"]
STATUS_RANGES = ("L", "D", "P")
FLAGS = ["is_st", "is_suspended", "tradable", "is_limit_up", "is_limit_down"]


def verify_parent(project: Path) -> tuple[Path, dict]:
    parent = artifacts.evidence_dir(project, PARENT)
    path = parent / "manifest.json"
    if pin_inputs([path])[path] != PARENT_SHA:
        raise ValueError("r3 父清单外部摘要不符")
    return parent, artifacts.verify(parent)


def capture_quote(root: Path, run: Path, day: str, now: pd.Timestamp) -> dict:
    quote = day_path(root, "clean/daily", day)
    receipt = root / "features/value_daily_ready" / f"{day}.json"
    record = {"original": quote.relative_to(root).as_posix(), "receipt_state": "unavailable"}
    if local_time(now) < market_close(day):
        return {**record, "state": "before_close"}
    pins = pin_inputs([quote, receipt])
    if pins[quote] is None:
        return {**record, "state": "missing_quote"}
    frame = artifacts._quote(quote, day)
    if (
        set(artifacts.QUOTE_FIELDS) != set(frame)
        or not frame[FLAGS].isin([0, 1]).all().all()
        or not frame.ts_code.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").fillna(False).all()
    ):
        raise ValueError(f"{day} 清洗行情字段、键或标志异常")
    if pins[receipt] is not None:
        _freeze_receipt(root, run, day, quote, receipt, pins)
        record.update(receipt_state="verified", receipt_sha256=pins[receipt])
    else:
        record["receipt_state"] = "missing_receipt"
    projection = artifacts._record_projection(
        quote, run / "quotes" / f"{day}.parquet", frame, root, run, pins[quote]
    )
    if artifacts.changed_inputs(pins):
        raise ValueError(f"{day} input_changed")
    return {**record, **projection, "state": "captured"}


def _freeze_receipt(
    root: Path, run: Path, day: str, quote: Path, receipt: Path, pins: dict
) -> None:
    payload = artifacts.read_json(receipt)
    if (
        payload.get("day") != day
        or payload.get("daily_identities", {}).get(quote.relative_to(root).as_posix())
        != pins[quote]
    ):
        raise ValueError(f"{day} 当日回执与清洗行情摘要不符")
    artifacts._copy_checked(receipt, run / "receipts" / receipt.name, pins[receipt])


def capture_suspension(root: Path, run: Path, day: str, now: pd.Timestamp) -> dict:
    source = day_path(root, "raw/suspend", day)
    record = {"original": source.relative_to(root).as_posix()}
    if local_time(now) < market_close(day):
        return {**record, "state": "before_close"}
    digest = pin_inputs([source])[source]
    if digest is None:
        return {**record, "state": "missing_suspend"}
    fields = ["ts_code", "trade_date", "suspend_type", "suspend_timing"]
    frame = pd.read_parquet(source, columns=fields)
    if not frame.trade_date.eq(day).all() or not frame.suspend_type.isin(["S", "R"]).all():
        raise ValueError(f"{day} 停复牌原始分区异常")
    projection = artifacts._record_projection(
        source, run / "suspend" / f"{day}.parquet", frame, root, run, digest
    )
    if artifacts.changed_inputs({source: digest}):
        raise ValueError(f"{day} 停复牌分区 input_changed")
    return {**record, **projection, "state": "captured"}


def status_package(run: Path, client: object, now: Callable[[], pd.Timestamp]) -> dict:
    def save(scope: str, frame: pd.DataFrame, record: dict) -> None:
        artifacts.write_frame(run / f"status/{scope}.parquet", frame)
        artifacts.write_json(run / f"status/{scope}.json", record)

    collector = _Collector(client, now, save)
    failures = []
    for status in STATUS_RANGES:
        try:
            collector.query(status, "stock_basic", STATUS_FIELDS, 2000, list_status=status)
        except CollectionError as exc:
            failures.append({"range": status, "state": exc.status, "reason": exc.reason})
        except SourceConflict as exc:
            failures.append({"range": status, "state": "blocked", "reason": exc.reason})
    return {"receipts": collector.receipts, "failures": failures}


def fetch_status(run: Path, now: Callable[[], pd.Timestamp]) -> dict:
    from src.lazybull.common.config import get_config
    from src.lazybull.data.tushare_client import TushareClient

    logger.disable("src.lazybull.data.tushare_client.core")
    logger.disable("src.lazybull.common.data_network")
    try:
        get_config()
        client = TushareClient(official_https=True, verbose=False)
    except ValueError:
        return {
            "receipts": [],
            "failures": [{"range": "L/D/P", "state": "needs_evidence", "reason": "configuration"}],
        }
    return status_package(run, client, now)


def _status_rows(run: Path, receipt: dict) -> pd.DataFrame:
    scope = receipt["scope"]
    raw = pd.read_parquet(run / f"status/{scope}.parquet")
    unique = raw.drop_duplicates(ignore_index=True)
    pages = receipt["page_rows"]
    if (
        receipt != artifacts.read_json(run / f"status/{scope}.json")
        or receipt["api"] != "stock_basic"
        or receipt["params"] != {"list_status": scope}
        or receipt["fields"] != STATUS_FIELDS
        or list(raw) != STATUS_FIELDS
        or pages[-1:] != [0]
        or receipt["requests"] != len(pages)
        or len(raw) != sum(pages)
        or len(unique) != receipt["unique_rows"]
    ):
        raise ValueError(f"上市状态回执未核平 {scope}")
    shanghai(pd.Timestamp(receipt["finished_at"]))
    return unique.assign(requested_status=scope)


def read_status(
    run: Path, package: dict, rules_version: int = 2
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    by_range = {row["scope"]: row for row in package["receipts"]}
    frames = [
        _status_rows(run, by_range[key])
        for key in STATUS_RANGES
        if key in by_range and by_range[key]["state"] == "complete"
    ]
    schema = [*STATUS_FIELDS, "requested_status"]
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=schema)
    rows = rows.astype("str")
    wrong = ~rows.list_status.fillna("").eq(rows.requested_status)
    invalid = ~rows.ts_code.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").fillna(False)
    duplicate = rows.ts_code.duplicated(keep=False)
    cross_range = rows.groupby("ts_code").requested_status.transform("nunique").gt(1)
    conflicts = rows.assign(
        wrong_range=wrong, invalid_key=invalid, repeated_key=duplicate, cross_range=cross_range
    ).loc[wrong | invalid | duplicate]
    # 同一证券任一条越界即隔离整个证券，保留原始行供追查。
    valid = rows.loc[~rows.ts_code.isin(conflicts.ts_code), STATUS_FIELDS]
    counts = {key: int(rows.requested_status.eq(key).sum()) for key in STATUS_RANGES}
    facts = {
        "unique_rows_by_range": counts,
        "exact_duplicates": sum(
            r["rows"] - r["unique_rows"] for r in by_range.values() if r["state"] == "complete"
        ),
        "conflict_rows": len(conflicts),
        "usable_rows": len(valid),
        "complete": len(frames) == len(STATUS_RANGES) and all(counts.values()),
        "blocked": bool(len(conflicts))
        or any(r["state"] == "blocked" for r in package["failures"]),
    }
    # 首批清单保留当时的判定，后续批次以空尾页和实质键冲突分别判定。
    if rules_version == 2:
        facts.update(
            complete=len(frames) == len(STATUS_RANGES) and counts["L"] > 0 and counts["D"] > 0,
            blocked=bool((wrong | duplicate).any())
            or any(r["state"] == "blocked" for r in package["failures"]),
            invalid_key_rows=int(invalid.sum()),
            wrong_range_rows=int(wrong.sum()),
            duplicate_key_rows=int(duplicate.sum()),
            cross_range_rows=int(cross_range.sum()),
            empty_completed_ranges=[
                key
                for key in STATUS_RANGES
                if key in by_range and by_range[key]["state"] == "complete" and not counts[key]
            ],
        )
    return valid, conflicts, facts
