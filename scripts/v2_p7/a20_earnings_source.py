"""A2.0 六列公告审计的来源边界及 TuShare 结构化对照回包。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv

from src.lazybull.common.data_network import domestic_session
from scripts.v2_p7.a21_age_sources import BASE, ROOT, YEAR, check_pin, read_json, sha, write_json
from scripts.v2_p7.a_v2_step0_r3_inputs import RUN as R3

OUT = ROOT / "data/reports/v2_a20_earnings_input_audit_20261208"
POOL = ROOT / "data/reports/v2_a21_inv_turn_age_20261208"
OLD_CAL = ROOT / "data/reports/v2_a22_receivables_20261208/tables"
FC = ["forecast_type_score", "forecast_chg_mid"]
EX = ["express_revenue_yoy", "express_profit_yoy", "express_roe", "express_surprise"]
FIELDS = {"forecast": FC, "express": EX}
SAMPLES = ["20230606", "20240205", "20261019"]
ENDPOINT = "https://api.tushare.pro"
REMOTE = {
    "express_vip": [
        "ts_code",
        "end_date",
        "ann_date",
        "update_flag",
        "revenue",
        "or_last_year",
        "yoy_sales",
        "n_income",
        "yoy_net_profit",
        "np_last_year",
        "yoy_dedu_np",
        "diluted_roe",
    ],
    "disclosure_date": ["ts_code", "end_date", "actual_date"],
}


def frozen() -> dict:
    result = read_json(OUT / "freeze.json")
    for name, pin in result["sha256"].items():
        check_pin(ROOT / name, pin)
    return result


def source_jobs() -> list[tuple[str, str]]:
    periods = pd.date_range("2005-03-31", "2026-09-30", freq="QE-DEC").strftime("%Y%m%d").tolist()
    return [("express_vip", day) for day in periods] + [
        ("disclosure_date", day) for day in periods if day < "20101231"
    ]


def remote_page(session: requests.Session, name: str, params: dict, fields: list[str]) -> list:
    payload = {
        "api_name": name,
        "token": os.environ["TS_TOKEN"],
        "params": params,
        "fields": ",".join(fields),
    }
    for attempt in range(4):
        try:
            response = session.post(ENDPOINT, json=payload, timeout=(10, 45))
            response.raise_for_status()
            data = response.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
            continue
        if data.get("code") == 0:
            rows = data["data"]["items"]
            if rows and data["data"]["fields"] != fields:
                raise ValueError(f"{name} 的返回字段不符 {params}")
            return rows
        if not any(t in str(data.get("msg")) for t in ("频率", "频次", "每分钟", "稍后")):
            raise ValueError(f"TuShare {name} 查询失败，状态 {data.get('code')}，参数 {params}")
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"TuShare {name} 多次查询未成功 {params}")


def fetch(job: tuple[str, str]) -> dict:
    name, period = job
    dest = OUT / "api" / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{period}.parquet"
    note = path.with_suffix(".json")
    fields = REMOTE[name]
    if note.exists():
        pin = read_json(note)
        check_pin(path, pin["sha256"])
        if pin["pages"][-1] != 0 or pin["fields"] != fields:
            raise ValueError(f"{note} 的查询与封存件不符")
        return pin
    records, counts, seen = [], [], set()
    param = "period" if name == "express_vip" else "end_date"
    with domestic_session() as session:
        while True:
            batch = remote_page(
                session, name, {param: period, "limit": 2000, "offset": len(records)}, fields
            )
            counts.append(len(batch))
            if not batch:
                break
            digest = hashlib.sha256(json.dumps(batch, ensure_ascii=False).encode()).hexdigest()
            if digest in seen:
                raise ValueError(f"{name}/{period} 分页重复")
            seen.add(digest)
            records.extend(batch)
    df = pd.DataFrame(records, columns=fields).drop_duplicates()
    if not df.end_date.eq(period).all() or df.ts_code.isna().any():
        raise ValueError(f"{name}/{period} 报告期或证券键错误")
    df.sort_values(fields, kind="stable").to_parquet(path, index=False, compression="zstd")
    pin = {
        "api": name,
        "period": period,
        "fields": fields,
        "pages": counts,
        "distinct": len(df),
        "sha256": sha(path),
        "retrieved": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json(note, pin)
    return pin


def download() -> None:
    frozen()
    jobs = source_jobs()
    if not all((OUT / "api" / a / f"{b}.json").is_file() for a, b in jobs):
        load_dotenv(ROOT / ".env")
        fetch(("express_vip", "20251231"))
    with ThreadPoolExecutor(max_workers=3) as workers:
        receipts = list(workers.map(fetch, jobs))
    result = {"endpoint": ENDPOINT, "freeze_sha256": sha(OUT / "freeze.json"), "parts": receipts}
    write_json(OUT / "api_receipt.json", result)


def api_table(name: str) -> pd.DataFrame:
    receipt = read_json(OUT / "api_receipt.json")
    check_pin(OUT / "freeze.json", receipt["freeze_sha256"])
    frames = []
    for r in receipt["parts"]:
        if r["api"] == name:
            p = OUT / "api" / name / f"{r['period']}.parquet"
            check_pin(p, r["sha256"])
            frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", required=True)
    parser.parse_args()
    download()
