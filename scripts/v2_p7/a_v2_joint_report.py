"""组合筛选的四本独立净账、配对区间和预定门槛。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import ROOT, read_json, write_json
from scripts.v2_p7.a_v2_baseline_repair_accounts import account_directory
from scripts.v2_p7.a_v2_baseline_repair_attribution import (
    nav_pair,
    stock_values,
    trade_differences,
    transaction_frame,
)
from scripts.v2_p7.a_v2_baseline_report import dates_of_drawdown
from scripts.v2_p7.a_v2_joint_accounts import ARMS, CAPITALS, load_rankings
from scripts.v2_p7.a_v2_step0_r3_inputs import parquet_atomic
from scripts.v2_p7.cashflow_sleeve_split.metrics import bootstrap_diff, chain_frame, segment_metrics

ANCHOR = "20230605"
FIRST_END = "20241210"
EXT_END = "20261029"
LABELS = {"control": "干净对照", "combo": "策略组合"}


def gate(pairs: list[dict]) -> str:
    if all(row["cagr"] >= 0.02 and row["mdd"] <= 0.01 for row in pairs):
        return "收益路径"
    if all(row["mdd"] <= -0.03 and row["cagr"] >= -0.01 for row in pairs):
        return "防守路径"
    return "未达门槛"


def summary(daily: pd.DataFrame) -> dict:
    daily = daily.reset_index(drop=True)
    nav = daily["nav"] / daily["nav"].iloc[0]
    points = dates_of_drawdown(nav, daily["trade_date"])
    interval_count = len(nav) - 1
    equity = daily.set_index("trade_date")["total_value"]
    return {
        "end_equity": float(equity.iloc[-1]),
        "profit": float(equity.iloc[-1] - equity.iloc[0]),
        "cagr": float(nav.iloc[-1] ** (252 / interval_count) - 1),
        "mdd": float((1 - nav / nav.cummax()).max()),
        **points,
        "peak_loss": float(equity.at[points["peak"]] - equity.at[points["bottom"]]),
        "fees": float(daily["fees"].iloc[1:].sum()),
        "buy_amount": float(daily["buy_amount"].iloc[1:].sum()),
        "mean_exposure": float((daily["market_value"] / daily["total_value"]).iloc[1:].mean()),
        "intervals": interval_count,
    }


def account_evidence(
    book: Path, frames: pd.DataFrame, trades: pd.DataFrame, windows: dict
) -> pd.DataFrame:
    states = {row["trade_date"]: row for row in read_json(book / "states.json")}
    company = pd.DataFrame(read_json(book / "corporate.json")["rows"])
    window_rows = [
        stock_values(start, stop, frames.set_index("trade_date"), states, trades, company).assign(
            window=label
        )
        for label, (start, stop) in windows.items()
    ]
    return pd.concat(window_rows, ignore_index=True)


def original_order_comparison(
    run: Path, capital: int, end: str, trades: dict, output: Path
) -> None:
    path = run / "engineering" / f"original_exposure_{capital}.parquet"
    old = pd.read_parquet(path)
    old = old.loc[old["ranking_date"].between(ANCHOR, end)].copy()
    keys = ["date", "stock"]
    for arm in ARMS:
        recent = trades[arm].query("action == 'buy'")
        amounts = recent.groupby(keys)["amount"].sum().rename(f"{arm}_same_day_buy_amount")
        old = old.merge(amounts, on=keys, how="left", validate="many_to_one")
        old[f"{arm}_same_day_buy_amount"] = old[f"{arm}_same_day_buy_amount"].fillna(0)
        old[f"{arm}_same_day_alternatives"] = (
            old["date"]
            .map(recent.groupby("date")["stock"].agg(lambda values: "|".join(sorted(set(values)))))
            .fillna("")
        )
    parquet_atomic(old, output / "original_exposure_orders.parquet")


def evidence_pair(run: Path, capital: int, end: str, ranks: dict) -> dict:
    books = {arm: account_directory(run / "accounts" / end / arm, capital) for arm in ARMS}
    daily = {arm: pd.DataFrame(read_json(book / "daily.json")) for arm, book in books.items()}
    trades = {arm: transaction_frame(book) for arm, book in books.items()}
    output = run / "analysis" / end / str(capital)
    output.mkdir(parents=True, exist_ok=True)
    expected = 368 if end == FIRST_END else 823
    for arm, frame in daily.items():
        if len(frame) != expected + 1 or (
            frame["trade_date"].iloc[0],
            frame["trade_date"].iloc[-1],
        ) != (ANCHOR, end):
            raise ValueError(f"{end} {capital} {arm} 净账日期或区间数不符")
        if end == EXT_END:
            previous = account_directory(run / "accounts" / FIRST_END / arm, capital)
            prefix = frame.loc[frame["trade_date"].le(FIRST_END)].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                prefix, pd.DataFrame(read_json(previous / "daily.json")), check_exact=True
            )
    paired = nav_pair(daily["control"], daily["combo"])
    parquet_atomic(paired, output / "daily_pair.parquet")
    trade_pairs = trade_differences(
        trades["control"], trades["combo"], ranks["control"], ranks["combo"]
    )
    parquet_atomic(trade_pairs, output / "trade_pair.parquet")
    original_order_comparison(run, capital, end, trades, output)
    stats = {arm: summary(frame) for arm, frame in daily.items()}
    diffs = {
        key: stats["combo"][key] - stats["control"][key]
        for key in ("profit", "cagr", "mdd", "fees", "mean_exposure", "buy_amount")
    }
    price_windows = {"全段": (ANCHOR, end), "2024 压力期": ("20240103", "20240207")}
    live_dates = daily["combo"]["trade_date"].tolist()
    batches = read_json(books["combo"] / "breadth_batches.json")
    triggers = [row for row in batches if "execution_date" in row]
    for row in triggers:
        day = row["signal_date"]
        i = live_dates.index(day)
        if i + 20 < len(live_dates):
            price_windows[f"{day} 后20日"] = day, live_dates[i + 20]
    stats["windows"] = {}
    attribution = {}
    for arm, book in books.items():
        pnl = account_evidence(book, daily[arm], trades[arm], price_windows)
        parquet_atomic(pnl, output / f"{arm}_stock_pnl.parquet")
        attribution[arm] = pnl.groupby("window")["net_pnl"].sum().to_dict()
    for name in price_windows:
        stats["windows"][name] = {
            **{arm: float(attribution[arm][name]) for arm in ARMS},
            "delta": float(attribution["combo"][name] - attribution["control"][name]),
        }
    buy_pairs = trade_pairs.loc[trade_pairs["action"].eq("buy")]
    stats["buy_changes"] = {
        "added": int(buy_pairs["old_shares"].eq(0).sum()),
        "removed": int(buy_pairs["new_shares"].eq(0).sum()),
        "resized": int((buy_pairs["old_shares"].gt(0) & buy_pairs["new_shares"].gt(0)).sum()),
        "first_execution_day": None if buy_pairs.empty else str(buy_pairs.iloc[0]["date"]),
    }
    stats["triggers"] = {
        "n": len(triggers),
        "unknown": sum(row["decision"] == "unknown" for row in batches),
        "executed": sum(row["executed"] for row in triggers),
    }
    stats["diffs"] = diffs
    stats["uncertainty"] = bootstrap_diff(
        daily["control"], daily["combo"], anchor_nav=1.0, label=str(capital)
    )
    if end == EXT_END:
        extension = {
            arm: summary(frame.loc[frame["trade_date"].ge(FIRST_END)])
            for arm, frame in daily.items()
        }
        stats["extension"] = {
            **extension,
            "diffs": {
                key: extension["combo"][key] - extension["control"][key] for key in ("cagr", "mdd")
            },
        }
        stats["tail"] = {
            arm: segment_metrics(chain_frame(frame.to_dict("records"), arm), "20260203", EXT_END)
            for arm, frame in daily.items()
        }
    write_json(output / "summary.json", stats)
    return stats


def percent(value: float) -> str:
    return f"{value:.2%}"


def publish(run: Path, end: str, segments: tuple[str, ...]) -> dict:
    ranks, _ = load_rankings(run, segments)
    accounts = {str(capital): evidence_pair(run, capital, end, ranks) for capital in CAPITALS}
    decision = gate([account["diffs"] for account in accounts.values()])
    continued = decision != "未达门槛"
    result = {
        "end": end,
        "decision": decision,
        "continue": continued,
        "accounts": accounts,
        "new_fits": sum(
            read_json(path)["new_fits"] for path in (run / "groups").glob("*/complete.json")
        ),
    }
    result["evidence"] = {
        "engineering": read_json(run / "engineering/complete.json"),
        "groups": {p.parent.name: read_json(p) for p in (run / "groups").glob("*/coverage.json")},
        "source_seconds": read_json(run / f"inputs/complete_{end}.json")["seconds"],
        "phase_seconds": read_json(
            run / ("wall_first.json" if end == FIRST_END else "wall_extend.json")
        )["seconds"],
    }
    if end == EXT_END:
        field = "cagr" if decision == "收益路径" else "mdd"
        result["extend_recommendation"] = continued and all(
            (1 if field == "cagr" else -1) * a["extension"]["diffs"][field] > 0
            for a in accounts.values()
        )
    write_json(run / f"result_{end}.json", result)
    lines = render(result, run)
    report = ROOT / "docs/reports" / f"{run.name}.md"
    if end == EXT_END:
        prior = report.read_text(encoding="utf-8")
        first = prior.split("\n## 延长段与累计", 1)[0]
        lines = [first, "## 延长段与累计", "", *lines[2:]]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def render_rebounds(accounts: dict) -> list[str]:
    rebounds = {
        capital: {
            date: value["delta"]
            for date, value in row["windows"].items()
            if date.endswith("后20日")
        }
        for capital, row in accounts.items()
    }
    lines = [
        "",
        "| 减半信号日及其后 20 个交易日 | 100 万档净损益差（元） | 200 万档净损益差（元） |",
        "| --- | ---: | ---: |",
    ]
    for date in sorted(set().union(*(set(dates) for dates in rebounds.values()))):
        amounts = [rebounds[str(capital)].get(date) for capital in CAPITALS]
        formatted = ["—" if amount is None else f"{amount:+,.2f}" for amount in amounts]
        lines.append(f"| {date} | {formatted[0]} | {formatted[1]} |")
    return lines


def render(result: dict, run: Path) -> list[str]:
    continued = result["continue"]
    verdict = "继续延长段" if continued else "结束本轮组合筛选"
    if result["end"] == EXT_END:
        verdict = (
            "建议安排全历史验证与拆项"
            if result["extend_recommendation"]
            else "结果待证，结束本轮筛选"
        )
    lines = [
        f"# P7 v2 A 袖组合筛选 · {run.name}",
        "",
        f'**{result["decision"]}，{verdict}。** 现金锚 2023-06-05，末日 {result["end"]}。'
        f'真实新拟合 {result["new_fits"]} 次，采购费 0 元。',
        "",
        "| 本金 | 策略 | 期末权益（元） | 净赚（元） | 净年化 | 最大回撤 | 峰值日 → 谷值日 | 峰谷跌去（元） |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for capital, row in result["accounts"].items():
        for arm in ARMS:
            a = row[arm]
            lines.append(
                f'| {int(capital) // 10000} 万 | {LABELS[arm]} | {a["end_equity"]:,.2f} | '
                f'{a["profit"]:,.2f} | {percent(a["cagr"])} | {percent(a["mdd"])} | '
                f'{a["peak"]} → {a["bottom"]} | {a["peak_loss"]:,.2f} |'
            )
    lines += [
        "",
        "差额统一为策略组合减干净对照，最大回撤以正幅度计。",
        "",
        "| 本金 | 净赚差（元） | 年化差（百分点） | 回撤差（百分点） | 费用差（元） | 平均仓位差（百分点） | 买入额差（元） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for capital, row in result["accounts"].items():
        d = row["diffs"]
        lines.append(
            f'| {int(capital) // 10000} 万 | {d["profit"]:+,.2f} | {100*d["cagr"]:+.3f} | '
            f'{100*d["mdd"]:+.3f} | {d["fees"]:+,.2f} | {100*d["mean_exposure"]:+.3f} | {d["buy_amount"]:+,.2f} |'
        )
    lines += ["", "## 成交及同日配对", ""]
    for capital, row in result["accounts"].items():
        diff = row["buy_changes"]
        u = row["uncertainty"]
        labels = " / ".join(
            f'{LABELS[arm]}费用 {row[arm]["fees"]:,.2f} 元、仓位 {row[arm]["mean_exposure"]:.2%}、'
            f'距 26% 年化 {100*(row[arm]["cagr"]-.26):+.2f} 点、距 20% 回撤 '
            f'{100*(row[arm]["mdd"]-.2):+.2f} 点'
            for arm in ARMS
        )
        intervals = "，".join(
            f'{name} [{q["p5"]*100:+.2f}, {q["p95"]*100:+.2f}]'
            for name, q in [("年化差", u["cagr_diff"]), ("回撤差", u["mdd_loss_diff"])]
        )
        lines += [
            f'- {int(capital)//10000} 万档。{labels}。实际买单新增 {diff["added"]}、移除 {diff["removed"]}、'
            f'调整金额或股数 {diff["resized"]}，首次差异 {diff["first_execution_day"]}。'
            f'减半执行 {row["triggers"]["n"]} 批，广度无法判定 {row["triggers"]["unknown"]} 批。'
            f"同日配对中央 90% 区间（百分点）为 {intervals}。"
        ]
        pressure = row["windows"]["2024 压力期"]["delta"]
        rebound = [v["delta"] for k, v in row["windows"].items() if k.endswith("后20日")]
        lines += [
            f"  2024-01-03 至 02-07 压力期差额 {pressure:+,.2f} 元。"
            f"触发后有完整 20 日的窗口共 {len(rebound)} 个，各窗可能重叠。"
        ]
        if "extension" in row:
            e = row["extension"]["diffs"]
            tail = row["tail"]
            lines += [
                f'  后 455 区间净年化差 {e["cagr"]*100:+.2f} 点，最大回撤差 {e["mdd"]*100:+.2f} 点。'
                f'尾段干净对照累计 {tail["control"]["total_return"]:+.2%}、策略组合累计 '
                f'{tail["combo"]["total_return"]:+.2%}。从共同现金锚重放，首段逐日权益已逐值复核。'
            ]
    lines += render_rebounds(result["accounts"])
    lines += [
        "",
        "20 个交易日循环块、2,000 次，种子 42。区间反映已研究历史窗内的路径变动。证据等级 H，样本较短，覆盖已知的 2024 年压力期。",
        "",
        "## 输入、公告与预算",
        "",
    ]
    evidence = result["evidence"]
    case = evidence["engineering"]["dedt_order"]
    exposed = evidence["engineering"]["parent_exposures"]["accounts"]["1000000"]
    lines += [
        f'R3 实物复现 {case["changed_scores"]} 个候选改分，600059.SH 由第 33 升至第 11。'
        f'两档分别复现原 04-02 买单及单列替换。全窗原暴露每档 {exposed["total"]} 笔，'
        f'第一段每档 {exposed["first_window"]} 笔。逐笔比较见机器证据。',
        "",
        "| 折 | 拟合行 | 1A 有效零 | 1A 非零 | 1A 缺证 | 1B 有值 | 1B 时钟与两类旧年龄皆异 | 1B 独立版本／其中可区分 | 入模新增项 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for group, item in sorted(evidence["groups"].items()):
        fit = item["purposes"]["fit"]
        labels = "、".join(item["included"]) or "沿用干净对照模型"
        lines.append(
            f'| {group} | {fit["rows"]:,} | {fit["support_zero"]:,} | {fit["support_nonzero"]:,} | '
            f'{fit["support_missing"]:,} | {fit["age_present"]:,} | {fit["age_usable_clock_distinct_both"]:,} | '
            f'{fit["age_versions"]:,}／{fit["age_distinct_versions"]:,} | {labels} |'
        )
    lines += [
        "",
        f'公告源实耗 {evidence["source_seconds"]/60:.2f} 分钟，阶段实耗 {evidence["phase_seconds"]/60:.2f} 分钟。'
        "两套模型用同一经核验的标签、样本权重与基础矩阵。披露缺证及矩阵差异分别在逐用途收据登记。",
        "",
        "1A 按当期已公开的报告期和正常披露期限判断旧值是否有效。"
        "[上市公司定期报告披露期限](https://www.csrc.gov.cn/csrc/c100028/c1002922/content.shtml)",
        "",
        "## 复算",
        "",
        f"证据根 `{run.relative_to(ROOT).as_posix()}`。折内列、标签、权重及种子收据在 `groups/`，"
        "逐日原分在 `scores/`，订单、持仓、预算和日账在 `accounts/`，同日净值、成交及逐股归因在 `analysis/`。",
        "",
        "`python -m scripts.v2_p7.a_v2_joint_screen first`",
        "",
    ]
    return lines
