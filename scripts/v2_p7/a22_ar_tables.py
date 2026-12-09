"""把 A2.2 已校验的逐次响应整理为四份离线研究表。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.v2_p7.a22_ar_source import (
    FIELDS, OUT, check_pin, dataset, frozen, jobs, location, read_json, sha, write_json,
)

INPUT = OUT / "tables"


def pack() -> None:
    frozen()
    INPUT.mkdir(exist_ok=True)
    if (INPUT / "receipt.json").is_file():
        pin = read_json(INPUT / "receipt.json")
        check_pin(OUT / "source_receipt.json", pin["source_sha256"])
        check_pin(INPUT / "quarter_queries.csv", pin["catalog_sha256"])
        for family in FIELDS:
            check_pin(INPUT / f"{family}.parquet", pin["files"][family]["sha256"])
        return
    summary, files = [], {}
    for job in jobs():
        detail = read_json(location(job) / "receipt.json")
        summary.append({"api": job[0], "period": job[1], "query_type": job[2],
                        "pages": "|".join(map(str, detail["pages"])), "rows": detail["source_rows"],
                        "deduplicated": detail["distinct_rows"], "issuers": detail["issuers"],
                        "types": "|".join(detail["returned_report_types"]), "sha256": detail["sha256"]})
    for family in FIELDS:
        table = dataset(family)
        path = INPUT / f"{family}.parquet"
        table.to_parquet(path, index=False, compression="zstd")
        files[family] = {"sha256": sha(path), "rows": len(table)}
    catalog = INPUT / "quarter_queries.csv"
    pd.DataFrame(summary).to_csv(catalog, index=False, encoding="utf-8-sig")
    write_json(INPUT / "receipt.json", {"files": files, "catalog_sha256": sha(catalog),
               "source_sha256": sha(OUT / "source_receipt.json"), "code": sha(Path(__file__))})


def table(family: str) -> pd.DataFrame:
    r = read_json(INPUT / "receipt.json")
    check_pin(OUT / "source_receipt.json", r["source_sha256"])
    path = INPUT / f"{family}.parquet"
    check_pin(path, r["files"][family]["sha256"])
    return pd.read_parquet(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, action="store_true", help="逐片校验后写合并研究表")
    parser.parse_args()
    pack()
