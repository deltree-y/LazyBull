"""A2.2 的研究专用财报原件。按季度、报表类型分页到空，原子归档后可离线复用。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src.lazybull.common.data_network import domestic_session
from scripts.v2_p7.a21_age_sources import ROOT, check_pin, read_json, sha, write_json

OUT = ROOT / "data/reports/v2_a22_receivables_20261208"
BASE = ROOT / "data/reports/v2_a21_inv_turn_age_20261208"
SOURCE = OUT / "source"
ENDPOINT = "https://api.tushare.pro"
META = ["ts_code", "ann_date", "end_date", "update_flag"]
STMT = [*META, "f_ann_date", "report_type", "comp_type"]
FIELDS = {
    "fina_indicator_vip": [*META, "ar_turn", "arturn_days", "assets_turn"],
    "income_vip": [*STMT, "revenue", "total_revenue"],
    "balancesheet_vip": [*STMT, "accounts_receiv", "notes_receiv", "total_assets"],
    "disclosure_date": ["ts_code", "end_date", "actual_date"],
}
PERIODS = pd.date_range("2010-12-31", "2026-09-30", freq="QE-DEC").strftime("%Y%m%d").tolist()
LIMIT = 3000
_CLIENT = threading.local()
Job = tuple[str, str, str]


def frozen() -> dict:
    data = read_json(OUT / "freeze.json")
    for name, expected in data["sha256"].items():
        check_pin(ROOT / name, expected)
    return data


def jobs() -> list[Job]:
    return [(family, period, kind) for period in PERIODS for family in FIELDS
            for kind in (("1", "4", "5") if family in ("income_vip", "balancesheet_vip") else ("all",))]


def location(job: Job) -> Path:
    family, period, kind = job
    return SOURCE / family / f"{period}_{kind}"


def query(job: Job) -> dict[str, str]:
    family, period, kind = job
    params = {"end_date" if family == "disclosure_date" else "period": period}
    if kind != "all":
        params["report_type"] = kind
    return params


def page(job: Job, offset: int) -> list:
    family = job[0]
    if not hasattr(_CLIENT, "session"):
        _CLIENT.session = domestic_session()
    fields = FIELDS[family]
    payload = {"api_name": family, "token": os.environ["TS_TOKEN"], "fields": ",".join(fields),
               "params": {**query(job), "limit": LIMIT, "offset": offset}}
    for attempt in range(4):
        try:
            resp = _CLIENT.session.post(ENDPOINT, json=payload, timeout=(10, 45))
            resp.raise_for_status()
            obj = resp.json()
        except (requests.Timeout, requests.HTTPError) as exc:
            if attempt == 3 or (isinstance(exc, requests.HTTPError) and resp.status_code < 500):
                raise
            time.sleep(1 + 2 * attempt)
            continue
        if obj.get("code") != 0:
            message = str(obj.get("msg", ""))
            if attempt < 3 and any(x in message for x in ("每分钟", "频率", "频次", "稍后再试")):
                time.sleep(15 * (attempt + 1))
                continue
            raise ValueError(f"TuShare 接口未返回数据 {job}, offset={offset}, code={obj.get('code')}")
        data = obj["data"]
        batch = data["items"]
        if batch and data["fields"] != fields:
            raise ValueError(f"TuShare 原件字段或顺序变化 {job}")
        return batch
    raise RuntimeError(f"分页重试耗尽 {job}")


def collect(job: Job) -> tuple[pd.DataFrame, dict]:
    fields = FIELDS[job[0]]
    rows, pages, seen = [], [], set()
    while True:
        batch = page(job, len(rows))
        pages.append(len(batch))
        if not batch:
            break
        signature = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest()
        if signature in seen:
            raise ValueError(f"分页未推进 {job}，偏移 {len(rows)}")
        seen.add(signature)
        rows.extend(batch)
    frame = pd.DataFrame(rows, columns=fields).drop_duplicates()
    for col in set(fields).intersection([*STMT, "actual_date"]):
        frame[col] = frame[col].astype("string")
    if len(frame) and (not frame.end_date.eq(job[1]).all() or frame.ts_code.isna().any()):
        raise ValueError(f"财报原件跨期或缺证券键 {job}")
    returned = sorted(frame.report_type.dropna().unique()) if "report_type" in frame else []
    info = {"api": job[0], "params": query(job), "fields": fields, "pages": pages,
            "source_rows": len(rows), "distinct_rows": len(frame), "issuers": frame.ts_code.nunique(),
            "returned_report_types": returned}
    return frame.sort_values(fields, kind="stable").reset_index(drop=True), info


def validated(job: Job) -> dict:
    dest = location(job)
    r = read_json(dest / "receipt.json")
    if (r["api"], r["params"], r["fields"]) != (job[0], query(job), FIELDS[job[0]]) or r["pages"][-1] != 0:
        raise ValueError(f"封存分片未按本查询取至空页 {job}")
    check_pin(dest / "rows.parquet", r["sha256"])
    return r


def fetch(job: Job) -> tuple[Job, dict]:
    dest = location(job)
    if not dest.exists():
        frame, info = collect(job)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # 常规项目目录权限随文件保留，个人 Windows 私有临时目录的 ACL 不应被移入研究归档。
        ready = ROOT / "temp" / f"a22_ar_fetch_{uuid.uuid4().hex}"
        ready.mkdir()
        try:
            p = ready / "rows.parquet"
            frame.to_parquet(p, index=False, compression="zstd")
            info.update(sha256=sha(p), fetched_at=datetime.now().astimezone().isoformat(timespec="seconds"))
            write_json(ready / "receipt.json", info)
            try:
                ready.rename(dest)
            except FileExistsError:
                check_pin(dest / p.name, info["sha256"])
        finally:
            if ready.exists():
                for name in ("rows.parquet", "receipt.json"):
                    (ready / name).unlink(missing_ok=True)
                ready.rmdir()
    return job, validated(job)


def download() -> None:
    frozen()
    existing = OUT / "tables/receipt.json"
    if existing.is_file():
        summary = read_json(existing)
        check_pin(OUT / "source_receipt.json", summary["source_sha256"])
        for family, r in summary["files"].items():
            check_pin(OUT / "tables" / f"{family}.parquet", r["sha256"])
        return
    load_dotenv(ROOT / ".env")
    queue = jobs()
    # 首个真实原件同时确认网络、凭据、接口协议，失败时不启动后续网络请求。
    fetch(("fina_indicator_vip", PERIODS[0], "all"))
    results = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for count, (job, info) in enumerate(pool.map(fetch, queue), 1):
            results["/".join(job)] = sha(location(job) / "receipt.json")
            if count % 32 == 0 or count == len(queue):
                print(f"完成 {count}/{len(queue)} 个季度查询，最近一期 {job[1]}", flush=True)
    write_json(OUT / "source_receipt.json", {"endpoint": ENDPOINT, "periods": PERIODS,
               "parts": results, "freeze_sha256": sha(OUT / "freeze.json"), "code": sha(Path(__file__))})


def dataset(family: str) -> pd.DataFrame:
    if family not in FIELDS:
        raise ValueError(f"未知来源 {family}")
    receipt = read_json(OUT / "source_receipt.json")
    pieces = []
    for job in (entry for entry in jobs() if entry[0] == family):
        path = location(job)
        check_pin(path / "receipt.json", receipt["parts"]["/".join(job)])
        proof = validated(job)
        if proof["distinct_rows"]:
            pieces.append(pd.read_parquet(path / "rows.parquet"))
    if not pieces:
        return pd.DataFrame(columns=FIELDS[family])
    return pd.concat(pieces, ignore_index=True).drop_duplicates(ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", required=True, action="store_true", help="查询官方接口并保留独立分片")
    parser.parse_args()
    download()
