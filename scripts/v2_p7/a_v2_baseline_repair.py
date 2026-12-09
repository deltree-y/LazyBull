"""第 0 步冻结权重修正入口，仅运行评分、撮合与核验。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from scripts.v2_p7 import (
    a_v2_baseline_inputs,
    a_v2_baseline_repair_age,
    a_v2_baseline_repair_scores,
    a_v2_baseline_scores,
)
from scripts.v2_p7.a_v2_baseline_fit import PARENT, ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_repair_scores import PILOT_DAYS, score_segment, verify_files
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS
from src.lazybull.v2.common import freshness
from src.lazybull.v2.core.signal import ml_signal


def bind_repair(run: Path, parent_id: str) -> Path:
    parent = PARENT / parent_id
    if run == parent or parent.resolve() == run.resolve():
        raise ValueError("父运行归档只读，修正必须分配新的运行编号")
    delivery = read_json(parent / "delivery_receipt.json")
    if delivery["run_id"] != parent_id or len(delivery["cuda_seed_receipts"]) != 45:
        raise ValueError("父运行交付回执未证明 15 组三种子")
    verify_files(ROOT, {delivery["report_path"]: delivery["report_sha256"]})
    verify_files(parent, {"step0_result.json": delivery["machine_result_sha256"]})
    verify_files(ROOT, delivery["training_and_replay_logs"])
    sources = [
        a_v2_baseline_inputs,
        a_v2_baseline_scores,
        a_v2_baseline_repair_age,
        a_v2_baseline_repair_scores,
        freshness,
        ml_signal,
    ]
    identity = {
        "run_id": run.name,
        "parent_run": parent_id,
        "parent_delivery_sha256": file_sha(parent / "delivery_receipt.json"),
        "score_sources": {
            Path(module.__file__).relative_to(ROOT).as_posix(): file_sha(Path(module.__file__))
            for module in sources
        },
        "new_fits": 0,
        "new_data_fee_yuan": 0,
        "evidence_grade": "H",
    }
    pin = run / "repair_identity.json"
    if run.exists() and not pin.is_file():
        raise ValueError(f"修正编号已被占用：{run}")
    run.mkdir(parents=True, exist_ok=True)
    if pin.exists() and read_json(pin) != identity:
        raise ValueError(f"修正运行身份冲突：{run}")
    if not pin.exists():
        write_json(pin, identity)
    return parent


def inspect_pilot(run: Path) -> dict[str, Any]:
    evidence = {}
    for name, day, expected in [("split00", PILOT_DAYS[0], 7), ("tail", PILOT_DAYS[1], 3)]:
        directory = run / ("folds" if name == "split00" else "pilot_scores") / name
        source = read_json(directory / "daily_sources.json")
        facts = next(row for row in source if row["day"] == day)
        if facts["r1_age_only_probe"]["replacements"] != expected:
            raise ValueError(f"{day} 旧公告年龄问题复核与登记的前二十差不符")
        if not all(facts["ranked"].values()):
            raise ValueError(f"{day} 定向样例某一口径缺评分")
        evidence[day] = facts
    path = run / "folds/split00/qualification.parquet"
    audit = pd.read_parquet(path)
    examples = audit.loc[
        audit["trade_date"].eq("20190517")
        & audit["ts_code"].isin(["600901.SH", "000728.SZ", "600109.SH"])
    ]
    if len(examples) != 3 or not examples["r1_eligible"].all() or examples["eligible"].any():
        raise ValueError("2019-05-17 三只已知金融股资格定向门失败")
    evidence["20190517"]["financial_examples"] = examples[
        ["ts_code", "sw_l1_code", "industry_version", "original_rank"]
    ].to_dict("records")
    return evidence


def run_repair(run: Path, parent: Path, phase: str) -> None:
    if phase in {"repair-pilot", "repair-all"}:
        score_segment(run, parent, "split00")
        score_segment(run, parent, "tail", selected_days=[PILOT_DAYS[1]])
        write_json(run / "pilot_scores.json", inspect_pilot(run))
        logger.info("修正基准首折评分及两日探针通过")
        from scripts.v2_p7.a_v2_baseline_repair_accounts import replay_pilot

        replay_pilot(run, parent)
        logger.info("首折交叠窗两档资金及买入资格通过")
    if phase in {"repair-all", "repair-scores"}:
        if not (run / "pilot_accounts.json").is_file():
            raise ValueError("全窗评分需要首折评分及账户验证")
        for name in ALL_SEGMENTS:
            score_segment(run, parent, name)
    if phase in {"repair-all", "repair-replay"}:
        from scripts.v2_p7.a_v2_baseline_repair_accounts import replay_all

        replay_all(run, parent)
    if phase in {"repair-all", "repair-report"}:
        from scripts.v2_p7.a_v2_baseline_repair_report import publish

        publish(run, parent)
