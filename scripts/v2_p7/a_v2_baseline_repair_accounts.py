"""第 0 步独立现金账户及同一引擎的逐折重置对照。"""

from __future__ import annotations

from copy import copy
from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import ANCHOR, END, START, open_days, trade_calendar
from scripts.v2_p7.a_v2_baseline_repair_scores import ARMS, verify_files
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS, HISTORICAL_FOLDS, account_output
from scripts.v2_p7.cashflow_sleeve_split.accounts import (
    build_baseline_inputs,
    build_corporate_book,
    verify_corporate_input,
)
from scripts.v2_p7.operating_monthly_baseline import (
    BaselineInputs,
    Rankings,
    load_baseline_prices,
    run_baseline_account,
)
from src.lazybull.v2.core.execution.price_index import prepare_price_index

CAPITALS = (1_000_000, 2_000_000)
RESET_OUTPUTS = ("daily", "trades", "corporate", "ending", "baseline_identity", "validation")


def load_repair_rankings(
    run: Path, parent: Path, names: tuple[str, ...]
) -> tuple[dict[str, Rankings], dict[str, dict]]:
    rankings: dict[str, Rankings] = {arm: {} for arm in ARMS}
    identities = {}
    for name in names:
        out, old = run / "folds" / name, parent / "folds" / name
        proof = read_json(out / "scores.json")
        verify_files(out, proof["files"])
        legacy = read_json(old / "scores.json")
        verify_files(old, {"ranked.parquet": legacy["files"]["ranked.parquet"]})
        days = proof["days"]
        if legacy["identity"]["days"] != days:
            raise ValueError(f"{name} 评分对照日历不合")
        paths = {
            "original": old / "ranked.parquet",
            **{arm: out / f"{arm}_ranked.parquet" for arm in ARMS[1:]},
        }
        identities[name] = {
            "days": days,
            "paths": {arm: p.relative_to(ROOT).as_posix() for arm, p in paths.items()},
            "r1_receipt_sha256": file_sha(old / "scores.json"),
            "repair_receipt_sha256": file_sha(out / "scores.json"),
        }
        for arm, path in paths.items():
            frame = pd.read_parquet(path, columns=["trade_date", "ts_code", "score", "rank"])
            if set(days) & rankings[arm].keys() or not set(frame["trade_date"]).issubset(days):
                raise ValueError(f"{name} {arm} 评分边界重复或跨段")
            rankings[arm].update({day: [] for day in days})
            for day, group in frame.groupby("trade_date", sort=False):
                if group["rank"].tolist() != list(range(1, len(group) + 1)):
                    raise ValueError(f"{name} {arm} {day} 排名非连续")
                rankings[arm][day] = list(zip(group["ts_code"], group["score"].astype(float)))
    return rankings, identities


def make_inputs(
    ranked: Rankings, dates: list[str], clock: list[str], score_identity: dict
) -> BaselineInputs:
    if not dates or not set(dates).issubset(ranked):
        raise ValueError("账户至少一个执行日且每日须登记评分状态")
    anchor = clock[clock.index(dates[0]) - 1]
    return build_baseline_inputs(
        {day: ranked[day] for day in dates if ranked[day]},
        dates,
        anchor,
        score_identity,
        allowed_empty=[day for day in dates if not ranked[day]],
        full_calendar=clock,
    )


def window_book(book: Any, inputs: BaselineInputs) -> Any:
    """沿用完整事件簿及交易日映射，重置后权利仅来自本账户登记日持仓。"""
    result = copy(book)
    result._days = (inputs.anchor, *inputs.calendar)
    return result


def check_daily(daily: list[dict], inputs: BaselineInputs, capital: int) -> None:
    if [row["trade_date"] for row in daily] != [inputs.anchor, *inputs.calendar]:
        raise ValueError(f"账户 {capital} 净值点日历错配")
    if daily[0]["cash"] != capital or daily[0]["total_value"] != capital:
        raise ValueError(f"账户 {capital} 未以独立现金起步")
    for row in daily:
        parts = row["cash"] + row["market_value"] + row["receivable"]
        if abs(row["total_value"] - parts) > 0.005:
            raise ValueError(f"{row['trade_date']} 账户 {capital} 权益超出半分守恒误差")


def historical_windows(parent: Path, clock: list[str]) -> dict[str, list[str]]:
    """折内与连续配对采用 R1 实际折内执行日，再取冻结评分覆盖交集。"""
    from scripts.v2_p7.a_v2_baseline_report import fold_path, latest_batch, read_table

    batch = latest_batch(parent, "point_in_time")
    result = {}
    for name in HISTORICAL_FOLDS:
        original = read_table(fold_path(batch, name), "daily")
        days = set(read_json(parent / "folds" / name / "scores.json")["identity"]["days"])
        actual = pd.to_datetime(original["trade_date"], errors="raise").dt.strftime("%Y%m%d")
        covered = set(actual) & days
        dates = [day for day in clock if START <= day <= END and day in covered]
        if not dates or dates != clock[clock.index(dates[0]) : clock.index(dates[-1]) + 1]:
            raise ValueError(f"{name} 折内配对日为空或存在交易日断层")
        result[name] = dates
    return result


def replay_window(
    folder: Path, inputs: BaselineInputs, capital: int, market: tuple, *, full_state: bool
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    pin = folder / f"cash_{capital}.json"
    binding = {
        "capital": capital,
        "rankings": inputs.identity,
        "anchor": inputs.anchor,
        "days": list(inputs.calendar),
    }
    if pin.exists():
        stored = read_json(pin)
        if stored["binding"] != binding:
            raise ValueError(f"账户断点身份不符：{pin}")
        output = folder / stored["directory"]
        verify_files(output, stored["files"])
        return output
    prices, indexes, book = market
    output = account_output(folder, capital)
    result = run_baseline_account(
        ROOT,
        inputs=inputs,
        prices=prices,
        indexes=indexes,
        capital=capital,
        corporate_book=window_book(book, inputs),
        output=output if full_state else None,
        progress=lambda count, total: logger.info("{} {} 元 {}/{}", folder, capital, count, total),
    )
    check_daily(result["daily"], inputs, capital)
    if not full_state:
        output.mkdir()
        for key in RESET_OUTPUTS:
            from scripts.v2_p7.buffer_native_replay import write_json as write_account_json

            write_account_json(output / f"{key}.json", result[key])
    write_json(
        pin,
        {
            "directory": output.name,
            "files": {path.name: file_sha(path) for path in sorted(output.glob("*.json"))},
            "binding": binding,
            "seconds": result["baseline_identity"]["seconds"],
        },
    )
    return output


def prepare_market(run: Path, parent: Path, inputs: BaselineInputs) -> tuple:
    start = perf_counter()
    before = read_json(parent / "accounts/inputs.json")
    corporate = verify_corporate_input(ROOT)
    prices, prices_identity = load_baseline_prices(ROOT, inputs)
    parent_files = before["prices"]["files"]
    if corporate != before["corporate"] or any(
        parent_files.get(path) != sha for path, sha in prices_identity["files"].items()
    ):
        raise ValueError("回放公司行为或日行情与 R1 冻结输入不同")
    if inputs.calendar[-1] == END and prices_identity["files"] != parent_files:
        raise ValueError("全窗回放行情覆盖与 R1 不同")
    r1_corporate = parent / "accounts/corporate_cash_1000000/corporate_resolved"
    if not r1_corporate.is_dir():
        raise FileNotFoundError(f"首轮已清理公司行为证据缺失：{r1_corporate}")
    work = run / ("corporate_full" if inputs.calendar[-1] == END else "corporate_pilot")
    if work.exists():
        from scripts.v2_p7.buffer_native_corporate import NativeCorporateBook

        binding = read_json(work / "input_receipt.json")
        verify_files(work, binding["corporate_resolved"])
        book = NativeCorporateBook(
            calendar=[inputs.anchor, *inputs.calendar],
            dividend_dir=work / "corporate_resolved/dividend",
        )
        book.resolve_audit = binding["resolve_audit"]
    else:
        book = build_corporate_book(ROOT, [inputs.anchor, *inputs.calendar], work=work)
        resolved = work / "corporate_resolved"
        binding = {
            "corporate_resolved": {
                path.relative_to(work).as_posix(): file_sha(path)
                for path in sorted(resolved.rglob("*"))
                if path.is_file()
            },
            "resolve_audit": book.resolve_audit,
        }
        for path in sorted((resolved / "dividend").glob("*.parquet")):
            if file_sha(r1_corporate / "dividend" / path.name) != file_sha(path):
                raise ValueError(f"解析后的公司行为分区与 R1 不同：{path.name}")
        write_json(work / "input_receipt.json", binding)
    write_json(
        work / "market.json",
        {
            "prices": prices_identity,
            "corporate_input": corporate,
            "corporate_source_manifest_sha256": file_sha(ROOT / corporate["manifest_relative"]),
            "seconds": perf_counter() - start,
        },
    )
    return prices, prepare_price_index(prices), book


def account_directory(root: Path, capital: int) -> Path:
    receipt = read_json(root / f"cash_{capital}.json")
    directory = root / receipt["directory"]
    verify_files(directory, receipt["files"])
    return directory


def buy_qualification(out: Path, trades: list[dict], flags: pd.DataFrame, arm: str) -> int:
    buys = pd.DataFrame([trade for trade in trades if trade["action"] == "buy"])
    buys = buys[
        ["date", "signal_date", "stock", "action", "price", "shares", "amount", "cost"]
    ].copy()
    buys["trade_date"] = pd.to_datetime(buys["signal_date"]).dt.strftime("%Y%m%d")
    buys = buys.rename(columns={"stock": "ts_code"})
    audit = buys.merge(flags, on=["trade_date", "ts_code"], how="left", validate="many_to_one")
    if audit["finance_state"].isna().any():
        raise ValueError(f"{arm} 买入存在不可匹配的信号日资格")
    financial = int(audit["finance_state"].eq("financial").sum())
    if arm != "original" and (financial or not audit["eligible"].all()):
        raise ValueError(f"{arm} 买入股票在信号日不合格")
    audit.to_parquet(out, index=False, compression="zstd")
    return financial


def audit_buys(run: Path, parent: Path, names: tuple[str, ...], *, pilot: bool) -> dict:
    columns = [
        "trade_date",
        "ts_code",
        "finance_state",
        "sw_l1_code",
        "industry_version",
        "eligible",
        "original_rank",
        "finance_rank",
        "finance_age_rank",
    ]
    flags = pd.concat(
        [
            pd.read_parquet(run / "folds" / name / "qualification.parquet", columns=columns)
            for name in names
        ],
        ignore_index=True,
    )
    out = run / ("pilot_accounts" if pilot else "accounts")
    results = {}
    last_score = flags["trade_date"].max()
    for arm in ARMS:
        for capital in CAPITALS:
            base = parent / "accounts" if arm == "original" else out / arm
            path = account_directory(base, capital)
            trades = read_json(path / "trades.json")
            if pilot and arm == "original":
                trades = [
                    trade
                    for trade in trades
                    if trade["date"][:10].replace("-", "") <= last_score
                ]
            destination = out / f"{arm}_{capital}_buy_qualification.parquet"
            results[f"{arm}_{capital}"] = buy_qualification(destination, trades, flags, arm)
            if not pilot and arm == "original" and results[f"{arm}_{capital}"] != 33:
                raise ValueError(f"R1 {capital} 档已知金融股买单未复现到 33 笔")
    return results


def replay_pilot(run: Path, parent: Path) -> None:
    rankings, identity = load_repair_rankings(run, parent, ("split00",))
    clock = open_days(trade_calendar())
    dates = [day for day in clock if START <= day <= max(rankings["original"])]
    inputs = make_inputs(rankings["original"], dates, clock, identity)
    market = prepare_market(run, parent, inputs)
    for arm in ARMS[1:]:
        current = make_inputs(rankings[arm], dates, clock, {"arm": arm, "scores": identity})
        for capital in CAPITALS:
            replay_window(run / "pilot_accounts" / arm, current, capital, market, full_state=True)
    results = audit_buys(run, parent, ("split00",), pilot=True)
    if any(results[f"original_{capital}"] < 3 for capital in CAPITALS):
        raise ValueError("首折连续账户未复现原账至少三笔金融股误买")
    write_json(run / "pilot_accounts.json", {"buy_financial": results, "days": dates})


def replay_all(run: Path, parent: Path) -> None:
    if not (run / "pilot_accounts.json").is_file():
        replay_pilot(run, parent)
    rankings, identity = load_repair_rankings(run, parent, ALL_SEGMENTS)
    clock = open_days(trade_calendar())
    dates = [day for day in clock if START <= day <= END]
    initial = make_inputs(rankings["original"], dates, clock, identity)
    if len(dates) != 1838 or initial.anchor != ANCHOR:
        raise ValueError("连续账户未覆盖规定的 1,838 个区间和现金起点")
    for capital in CAPITALS:
        stored = account_directory(parent / "accounts", capital)
        check_daily(read_json(stored / "daily.json"), initial, capital)
    market = prepare_market(run, parent, initial)
    for arm in ARMS[1:]:
        current = make_inputs(rankings[arm], dates, clock, {"arm": arm, "scores": identity})
        for capital in CAPITALS:
            replay_window(run / "accounts" / arm, current, capital, market, full_state=True)
    buys = audit_buys(run, parent, ALL_SEGMENTS, pilot=False)
    write_json(run / "accounts/buy_audit.json", buys)
    for name, window in historical_windows(parent, clock).items():
        for arm, ranked in rankings.items():
            current = make_inputs(ranked, window, clock, {"arm": arm, "scores": identity[name]})
            for capital in CAPITALS:
                folder = run / "resets" / name / arm
                replay_window(folder, current, capital, market, full_state=False)
