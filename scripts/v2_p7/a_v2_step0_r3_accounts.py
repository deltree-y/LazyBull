"""独立现金账户和四种口径的逐日归因。"""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile
from typing import Any

import pandas as pd
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import ANCHOR, END, START, open_days, trade_calendar
from scripts.v2_p7.a_v2_baseline_repair_accounts import (
    CAPITALS,
    account_directory,
    buy_qualification,
    check_daily,
    make_inputs,
    prepare_market,
    replay_window,
)
from scripts.v2_p7.a_v2_baseline_repair_attribution import (
    account_readout,
    nav_pair,
    rank_differences,
    trade_differences,
    transaction_frame,
)
from scripts.v2_p7.a_v2_baseline_repair_report import first_rank, records
from scripts.v2_p7.a_v2_baseline_repair_scores import verify_files
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS
from scripts.v2_p7.a_v2_step0_r3_inputs import KEYS, R1, R2, parquet_atomic
from scripts.v2_p7.a_v2_step0_r3_score import ARMS, NEW_ARMS

PAIRS = (
    ("r2", "events"),
    ("events", "input"),
    ("input", "refit"),
    ("r2", "input"),
    ("r2", "refit"),
)


def score_file(run: Path, arm: str, name: str) -> tuple[Path, Path, list[str]]:
    root = R2 if arm == "r2" else run
    folder = root / "folds" / name
    files = {"r2": ("scores.json", "finance_age"), "refit": ("refit_scores.json", "refit")}
    receipt_name, key = files.get(arm, ("frozen_scores.json", arm))
    receipt = folder / receipt_name
    info = read_json(receipt)
    file = folder / f"{key}_ranked.parquet"
    verify_files(folder, {file.name: info["files"][file.name]})
    days = info["binding"]["days"] if arm == "refit" else info["days"]
    return file, receipt, days


def load_rankings(run: Path, arm: str) -> tuple[dict, dict]:
    rankings, identity = {}, {}
    for segment in ALL_SEGMENTS:
        path, receipt, days = score_file(run, arm, segment)
        if set(days) & rankings.keys():
            raise ValueError(f"{segment} 重复消费信号日")
        identity[segment] = {"scores": file_sha(path), "receipt": file_sha(receipt), "days": days}
        rankings.update(dict.fromkeys(days, ()))
        frame = pd.read_parquet(path, columns=[*KEYS, "score", "rank"])
        if not set(frame["trade_date"]).issubset(days):
            raise ValueError(f"{segment} 排名超出登记日域")
        for day, rows in frame.groupby("trade_date", sort=False):
            if (
                rows["rank"].tolist() != list(range(1, len(rows) + 1))
                or rows["ts_code"].duplicated().any()
            ):
                raise ValueError(f"{day} 排名序号或股票键异常")
            rankings[day] = list(zip(rows["ts_code"], rows["score"].astype(float)))
    if len(rankings) != 1921:
        raise ValueError(f"{arm} 评分日数量 {len(rankings)} 不符")
    return rankings, identity


def account_path(run: Path, arm: str, capital: int) -> Path:
    return account_directory(
        R2 / "accounts/finance_age" if arm == "r2" else run / "accounts" / arm, capital
    )


def seed_corporate_book(run: Path) -> None:
    old = R2 / "corporate_full"
    new = run / "corporate_full"
    pin = new / "input_receipt.json"
    if pin.is_file():
        return
    receipt = read_json(old / pin.name)
    hashes = receipt["corporate_resolved"]
    verify_files(old, hashes)
    for rel in hashes:
        target = new / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(old / rel, target)
    verify_files(new, hashes)
    write_json(pin, receipt)


def validate_ranking_qualification(run: Path, arm: str) -> pd.DataFrame:
    flags = []
    for name in ALL_SEGMENTS:
        columns = [*KEYS, "finance_state", "industry_version", "eligible", "sw_l1_code"]
        source = R2 if arm == "r2" else run
        qualification = pd.read_parquet(
            source / "folds" / name / "qualification.parquet", columns=columns
        )
        if qualification.loc[qualification["eligible"], "finance_state"].ne("non_financial").any():
            raise ValueError(f"{name} 金融资格异常")
        path, _, _ = score_file(run, arm, name)
        ranked = pd.read_parquet(path, columns=[*KEYS, "rank"]).rename(
            columns={"rank": f"{arm}_rank"}
        )
        checked = qualification.merge(ranked, on=KEYS, how="outer", validate="one_to_one")
        scored = checked[f"{arm}_rank"].notna()
        if (
            not checked.loc[scored, "eligible"].eq(True).all()
            or not checked.loc[scored, "finance_state"].eq("non_financial").all()
        ):
            raise ValueError(f"{name} 排名存在金融股、证据不足或不具资格")
        flags.append(checked)
    return pd.concat(flags, ignore_index=True)


def replay_accounts(run: Path, arms: tuple[str, ...] = NEW_ARMS) -> None:
    calendar = open_days(trade_calendar())
    dates = [d for d in calendar if START <= d <= END]
    if len(dates) != 1838 or calendar[calendar.index(START) - 1] != ANCHOR:
        raise ValueError("连续账户日历数量或锚点变动")
    market = None
    for arm in arms:
        ranks, identity = load_rankings(run, arm)
        inputs = make_inputs(ranks, dates, calendar, {"arm": arm, "segments": identity})
        if arm != "r2" and market is None:
            seed_corporate_book(run)
            market = prepare_market(run, R1, inputs)
        flags = validate_ranking_qualification(run, arm)
        for capital in CAPITALS:
            book = (
                account_path(run, arm, capital)
                if arm == "r2"
                else replay_window(
                    run / "accounts" / arm,
                    inputs,
                    capital,
                    market,
                    full_state=True,
                )
            )
            check_daily(read_json(book / "daily.json"), inputs, capital)
            out = run / "analysis" / arm / str(capital)
            out.mkdir(parents=True, exist_ok=True)
            if (out / "account.json").is_file():
                continue
            trades = read_json(book / "trades.json")
            buys = buy_qualification(out / "buy_qualification.parquet", trades, flags, arm)
            summary = account_readout(book, capital, out)
            summary["drawdown_yuan"] = summary["peak_equity"] - summary["bottom_equity"]
            summary["directory"] = book.relative_to(ROOT).as_posix()
            summary["financial_exposures"] = {"eligible": 0, "ranked": 0, "buys": buys}
            summary["conditions"] = {
                "cagr_at_least_26": summary["cagr"] >= 0.26,
                "cagr_over_25_and_mdd_under_20": summary["cagr"] > 0.25 and summary["mdd"] < 0.20,
            }
            write_json(out / "account.json", summary)
            logger.info(
                "{} 本金 {} 的连续账户已核对，年化 {:.4%}，回撤 {:.4%}",
                arm,
                capital,
                summary["cagr"],
                summary["mdd"],
            )


def compare_scores(run: Path, left: str, right: str, out: Path) -> dict:
    numbers, first_scores, first_execution_window = [], [], []
    for name in ALL_SEGMENTS:
        paths = [score_file(run, arm, name)[0] for arm in (left, right)]
        old, new = [pd.read_parquet(path, columns=[*KEYS, "score", "rank"]) for path in paths]
        paired = old.merge(
            new, on=KEYS, how="outer", suffixes=("_old", "_new"), validate="one_to_one"
        )
        diff = paired.loc[paired["score_old"].ne(paired["score_new"])].copy()
        numbers.append(
            {
                "segment": name,
                "rows": len(paired),
                "changed": len(diff),
                "changed_ranked_domain": int(
                    paired[["score_old", "score_new"]].isna().any(axis=1).sum()
                ),
            }
        )
        if len(diff):
            first_scores.append(diff.loc[diff["trade_date"].eq(diff["trade_date"].min())])
            executed = diff.loc[diff["trade_date"].ge(START)]
            first_execution_window.append(
                executed.loc[executed["trade_date"].eq(executed["trade_date"].min())]
            )
        parquet_atomic(diff, out / f"{name}_score_diff.parquet")
    examples = [
        pd.concat(items, ignore_index=True) if items else pd.DataFrame(columns=KEYS)
        for items in (first_scores, first_execution_window)
    ]
    return {
        "segments": numbers,
        "changed": sum(s["changed"] for s in numbers),
        "first_score_change": [
            records(f.loc[f["trade_date"].eq(f["trade_date"].min())].head(5)) for f in examples
        ],
    }


def compare_pair(run: Path, left: str, right: str, readings: dict) -> dict:
    name = f"{right}_minus_{left}"
    out = run / "analysis" / name
    out.mkdir(parents=True, exist_ok=True)
    left_rank, _ = load_rankings(run, left)
    right_rank, _ = load_rankings(run, right)
    rank_changes = rank_differences(left_rank, right_rank)
    parquet_atomic(rank_changes, out / "top20_diff.parquet")
    result = {
        "scores": compare_scores(run, left, right, out),
        "first_top20_member_change": first_rank(rank_changes, account=False, member_only=True),
        "first_account_top20_member_change": first_rank(
            rank_changes, account=True, member_only=True
        ),
        "affected_top20_member_days": int(
            rank_changes.loc[
                rank_changes["old_top20"].ne(rank_changes["new_top20"]), "signal_date"
            ].nunique()
        ),
        "accounts": {},
    }
    for capital in CAPITALS:
        key = str(capital)
        old, new = readings[left][key], readings[right][key]
        trades = trade_differences(
            transaction_frame(account_path(run, left, capital)),
            transaction_frame(account_path(run, right, capital)),
            left_rank,
            right_rank,
        )
        parquet_atomic(trades, out / f"orders_{capital}.parquet")
        daily = [
            pd.read_parquet(run / "analysis" / arm / key / "daily_nav.parquet")
            for arm in (left, right)
        ]
        paired = nav_pair(*daily)
        parquet_atomic(paired, out / f"daily_{capital}.parquet")
        first_nav = paired.loc[paired["equity_delta_yuan"].abs().gt(0.005)].head(1)
        trade_date = trades["date"].min() if not trades.empty else None
        result["accounts"][key] = {
            "delta_equity": new["final_equity"] - old["final_equity"],
            "delta_cagr_pp": 100 * (new["cagr"] - old["cagr"]),
            "delta_mdd_pp": 100 * (new["mdd"] - old["mdd"]),
            "delta_drawdown_yuan": new["drawdown_yuan"] - old["drawdown_yuan"],
            "first_trade_date": trade_date,
            "first_trades": records(trades.loc[trades["date"].eq(trade_date)]),
            "first_nav_change": records(first_nav[["trade_date", "equity_delta_yuan"]]),
        }
    write_json(out / "comparison.json", result)
    return result
