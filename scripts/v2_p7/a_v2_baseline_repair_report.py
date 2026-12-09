"""将三种第 0 步口径和两档账户交付为可复核历史报告。"""

from __future__ import annotations

from codecs import BOM_UTF16_BE, BOM_UTF16_LE
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from time import time
from tomllib import loads as parse_toml
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import GAP, START
from scripts.v2_p7.a_v2_baseline_repair_accounts import (
    CAPITALS,
    account_directory,
    load_repair_rankings,
)
from scripts.v2_p7.a_v2_baseline_repair_attribution import (
    PAIRS,
    account_readout,
    compounded,
    nav_pair,
    rank_differences,
    reset_pairs,
    trade_differences,
    transaction_frame,
)
from scripts.v2_p7.a_v2_baseline_repair_scores import ARMS
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS, HISTORICAL_FOLDS
from scripts.v2_p7.a_v2_baseline_scores import SCORE_FIELDS
from src.lazybull.v2.store.store_identity import workspace_identity

LABELS = {"original": "首轮原账", "finance": "只修金融资格", "finance_age": "两项均修"}
PAIR_LABELS = ("金融资格", "公告年龄与可用时点", "两项合计")
FAMILY_LABELS = {
    "forecast_freshness_days": "业绩预告",
    "express_freshness_days": "业绩快报",
    "consensus_freshness_days": "一致预期研报",
    "cons_revision_freshness_days": "研报修订",
}


def first_rank(frame: pd.DataFrame, *, account: bool, member_only: bool) -> dict:
    selected = frame
    if account:
        selected = selected.loc[selected["signal_date"].ge(START)]
    if member_only:
        selected = selected.loc[selected["old_top20"].ne(selected["new_top20"])]
    if selected.empty:
        return {}
    day = selected["signal_date"].iloc[0]
    return {"day": day, "rows": records(selected.loc[selected["signal_date"].eq(day)])}


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def input_audit(run: Path) -> tuple[dict, pd.DataFrame]:
    coverage, age_rows = [], []
    for name in ALL_SEGMENTS:
        folder = run / "folds" / name
        coverage.extend(read_json(folder / "daily_sources.json"))
        age_rows.append(pd.read_parquet(folder / "event_age.parquet"))
    days = pd.DataFrame(coverage)
    events = pd.concat(age_rows, ignore_index=True)
    missing = events.loc[events["has_values"] & events["age"].isna()].copy()
    families = {}
    for family, group in events.groupby("family"):
        flags = group["age"].notna()
        families[family] = {
            "candidate_days": len(group),
            "has_age": int(flags.sum()),
            "age_missing_with_event_value": int((~flags & group["has_values"]).sum()),
            "age_zero": int(group["age"].eq(0).sum()),
            "missing_panel_has_age": int((~group["in_original"] & flags).sum()),
            "date_only_deferred": int(group["deferred_date_only"].sum()),
            "sources": group["source"].value_counts().to_dict(),
        }
    results = {
        "score_days": len(days),
        "r1_missing_entire_column_days": len(days),
        "r1_eligible": int(days["r1_eligible"].sum()),
        "repaired_eligible": int(days["eligible"].sum()),
        "r1_known_finance_qualified": int(days["r1_known_finance_qualified"].sum()),
        "unknown_passing_other_rules": int(days["unknown_passing_other_rules"].sum()),
        "ages": families,
        "r1_missing_stockdays_after_age_repair": int(
            len(missing[["trade_date", "ts_code"]].drop_duplicates())
        ),
        "quality_refused": {
            arm: [row["day"] for row in coverage if row["ranked"][arm] == 0] for arm in ARMS
        },
    }
    if len(days) != 1921 or days["day"].duplicated().any():
        raise ValueError("三臂评分日期覆盖与第 0 步合同不符")
    return results, missing


def qualification_only_scores(run: Path, parent: Path) -> dict:
    keys = ["trade_date", "ts_code"]
    fields = [*keys, *SCORE_FIELDS]
    counts = {}
    for name in ALL_SEGMENTS:
        left = pd.read_parquet(parent / "folds" / name / "ranked.parquet", columns=fields)
        right = pd.read_parquet(run / "folds" / name / "finance_ranked.parquet", columns=fields)
        same = left.merge(right, on=keys, suffixes=("_r1", "_only"), validate="one_to_one")
        mismatches = sum(
            int(same[f"{key}_r1"].ne(same[f"{key}_only"]).sum()) for key in SCORE_FIELDS
        )
        if mismatches:
            raise ValueError(f"{name} 只修资格改变了共同股票日的逐种子分数")
        counts[name] = len(same)
    return {"common_rows_by_segment": counts, "common_rows": sum(counts.values()), "mismatches": 0}


def summarize_resets(run: Path, arm: str, capital: int, daily: list[dict], output: Path) -> dict:
    segments = []
    for name in HISTORICAL_FOLDS:
        root = run / "resets" / name / arm
        identity = read_json(root / f"cash_{capital}.json")["binding"]
        folder = account_directory(root, capital)
        reset_daily = read_json(folder / "daily.json")
        segments.append(reset_pairs(daily, reset_daily, identity["days"], name))
    joined = pd.concat(segments, ignore_index=True)
    overlap = joined.loc[~joined["first_after_reset"]]
    joined.to_parquet(output / "fold_reset_vs_continuous.parquet", index=False)
    priced_days = set(joined["trade_date"])
    not_paired = [
        row["trade_date"]
        for row in daily[1:]
        if row["trade_date"] not in priced_days and row["trade_date"] < GAP
    ]
    return {
        "within_fold_intervals": len(overlap),
        "fold_entry_intervals": int(joined["first_after_reset"].sum()),
        "reset": compounded(overlap["reset_return"]),
        "continuous": compounded(overlap["continuous_return"]),
        "reset_including_entry": compounded(joined["reset_return"]),
        "continuous_including_entry": compounded(joined["continuous_return"]),
        "unmatched_historical_days": not_paired,
        "unmatched_fold_entry_days": joined.loc[joined["first_after_reset"], "trade_date"].tolist(),
    }


def fallback_use(
    missing: pd.DataFrame,
    ranking: dict,
    trades: pd.DataFrame,
    out: Path,
) -> dict[str, Any]:
    keys = missing[["trade_date", "ts_code", "family"]]
    head = pd.DataFrame(
        [
            (day, code, rank)
            for day, group in ranking.items()
            for rank, (code, _) in enumerate(group[:20], 1)
        ],
        columns=["trade_date", "ts_code", "rank"],
    )
    impacted = head.merge(keys, on=["trade_date", "ts_code"], how="inner")
    buys = trades.loc[trades["action"].eq("buy")].reset_index(names="order_row")
    matches = buys.merge(
        keys, left_on=["signal_date", "stock"], right_on=["trade_date", "ts_code"], how="inner"
    )
    impacted.to_parquet(out / "age_missing_top20.parquet", index=False)
    matches.to_parquet(out / "age_missing_buys.parquet", index=False)
    unique = matches.drop_duplicates("order_row")
    return {
        "top20_stock_days": len(impacted[["trade_date", "ts_code"]].drop_duplicates()),
        "top20_days": int(impacted["trade_date"].nunique()),
        "buy_trades": len(unique),
        "buy_amount_yuan": float(unique["amount"].sum()),
        "by_family": {
            family: {"trades": len(group), "amount": float(group["amount"].sum())}
            for family, group in matches.groupby("family")
        },
    }


def account_evidence(run: Path, parent: Path, rankings: dict, missing: pd.DataFrame) -> dict:
    result = {}
    before = read_json(parent / "step0_result.json")["accounts"]
    for arm in ARMS:
        result[arm] = {}
        for capital in CAPITALS:
            base = parent / "accounts" if arm == "original" else run / "accounts" / arm
            folder = account_directory(base, capital)
            scope = run / "analysis" / arm / str(capital)
            scope.mkdir(parents=True, exist_ok=True)
            metrics = account_readout(folder, capital, scope)
            if metrics["points"] != 1839 or metrics["intervals"] != 1838:
                raise ValueError(f"{arm} {capital} 连续账本点数或区间数不符")
            metrics["directory"] = folder.relative_to(ROOT).as_posix()
            if arm == "original":
                expected = before[str(capital)]["segments"]["full"]
                if abs(metrics["cagr"] - expected["cagr"]) > 1e-12:
                    raise ValueError(f"首轮 {capital} 的净年化未复算")
                if abs(metrics["mdd"] - expected["mdd_loss"]) > 1e-12:
                    raise ValueError(f"首轮 {capital} 的最大回撤未复算")
            daily = read_json(folder / "daily.json")
            metrics["same_engine_reset"] = summarize_resets(run, arm, capital, daily, scope)
            if arm == "finance_age":
                metrics["local_age_fallback"] = fallback_use(
                    missing, rankings[arm], transaction_frame(folder), scope
                )
            result[arm][str(capital)] = metrics
    return result


def comparison_evidence(run: Path, accounts: dict, rankings: dict) -> dict:
    result = {}
    for left, right in PAIRS:
        name = f"{right}_minus_{left}"
        scope = run / "analysis" / name
        scope.mkdir(parents=True, exist_ok=True)
        rank_changes = rank_differences(rankings[left], rankings[right])
        rank_changes.to_parquet(scope / "top20_diff.parquet", index=False)
        result[name] = {
            "first_top20_change": first_rank(rank_changes, account=False, member_only=False),
            "first_top20_member_change": first_rank(rank_changes, account=False, member_only=True),
            "first_account_top20_member_change": first_rank(
                rank_changes, account=True, member_only=True
            ),
            "affected_top20_days": int(rank_changes["signal_date"].nunique()),
            "affected_top20_member_days": int(
                rank_changes.loc[
                    rank_changes["old_top20"].ne(rank_changes["new_top20"]), "signal_date"
                ].nunique()
            ),
            "accounts": {},
        }
        for capital in CAPITALS:
            key = str(capital)
            old, new = accounts[left][key], accounts[right][key]
            trades = trade_differences(
                transaction_frame(ROOT / old["directory"]),
                transaction_frame(ROOT / new["directory"]),
                rankings[left],
                rankings[right],
            )
            trades.to_parquet(scope / f"orders_{capital}.parquet", index=False)
            navs = [
                pd.read_parquet(run / "analysis" / arm / key / "daily_nav.parquet")
                for arm in (left, right)
            ]
            paired = nav_pair(*navs)
            paired.to_parquet(scope / f"daily_{capital}.parquet", index=False)
            pnl_delta(run, scope, left, right, key)
            differing = paired.loc[paired["equity_delta_yuan"].abs().gt(0.005), "trade_date"]
            result[name]["accounts"][key] = {
                "delta_equity": new["final_equity"] - old["final_equity"],
                "delta_cagr_pp": 100 * (new["cagr"] - old["cagr"]),
                "delta_mdd_pp": 100 * (new["mdd"] - old["mdd"]),
                "first_nav_change": differing.iloc[0] if len(differing) else None,
                "order_diff_rows": len(trades),
                "first_trade_date": trades["date"].iloc[0] if not trades.empty else None,
                "first_trades": records(trades.loc[trades["date"].eq(trades["date"].min())]),
            }
    return result


def pnl_delta(run: Path, output: Path, left: str, right: str, capital: str) -> None:
    keys = ["ts_code", "window"]
    sets = [
        pd.read_parquet(run / "analysis" / arm / capital / "stock_pnl.parquet")
        .set_index(keys)
        .drop(columns=["opening_date", "ending_date"])
        for arm in (left, right)
    ]
    sets[1].subtract(sets[0], fill_value=0.0).reset_index().to_parquet(
        output / f"stock_pnl_delta_{capital}.parquet", index=False
    )


def report_relative(run: Path, path: str = "") -> str:
    return f"../../{run.relative_to(ROOT).as_posix()}/{path}".rstrip("/")


def money(value: float) -> str:
    return f"{value:,.2f}"


def rank_cells(first: dict, *, members: bool = True) -> str:
    if not first:
        return "无"
    changes = [
        f"{row['ts_code']}（{row['old_rank'] or '—'}→{row['new_rank'] or '—'}）"
        for row in first["rows"]
        if not members or row["old_top20"] != row["new_top20"]
    ]
    visible = changes if members else changes[:6]
    return (
        f"{first['day']}，"
        + "、".join(text.replace(".0→", "→").replace(".0）", "）") for text in visible)
        + ("等" if len(visible) < len(changes) else "")
    )


def render_tables(result: dict) -> list[str]:
    lines = [
        "| 口径 | 本金 | 期末权益（元） | 净赚（元） | 净 CAGR | 最大回撤 | 峰值日 | 谷值日 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for arm, values in result["accounts"].items():
        for capital, row in values.items():
            lines.append(
                f"| {LABELS[arm]} | {int(capital)//10000} 万 | {money(row['final_equity'])} | "
                f"{money(row['net_profit'])} | {row['cagr']:.5%} | {row['mdd']:.5%} | "
                f"{row['peak']} | {row['bottom']} |"
            )
    lines += [
        "",
        "| 变化（后一口径减前一口径） | 本金 | 期末权益差（元） | 净 CAGR 差（百分点） | 回撤幅度差（百分点） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, comparison in zip(PAIR_LABELS, result["comparisons"].values()):
        for capital, row in comparison["accounts"].items():
            lines.append(
                f"| {label} | {int(capital)//10000} 万 | {row['delta_equity']:+,.2f} | "
                f"{row['delta_cagr_pp']:+.5f} | {row['delta_mdd_pp']:+.5f} |"
            )
    return lines


def render_trades(result: dict) -> list[str]:
    lines = ["", "## 前二十与首笔成交变化", ""]
    for label, comparison in zip(PAIR_LABELS, result["comparisons"].values()):
        first = comparison["first_top20_change"]
        lines.extend(
            [
                f"**{label}**。全评分窗首次名次变化 {rank_cells(first, members=False)}。"
                f"首次成员变化 {rank_cells(comparison['first_top20_member_change'])}。"
                f"连续账户窗首次成员变化 {rank_cells(comparison['first_account_top20_member_change'])}。"
                f"全窗有 {comparison['affected_top20_member_days']:,} 日更换前二十成员。",
                "",
            ]
        )
        for capital, row in comparison["accounts"].items():
            lines.extend(
                [
                    f"{int(capital)//10000} 万元首个成交差异日 {row['first_trade_date']}，"
                    f"首个权益变化日 {row['first_nav_change']}。同日变动如下，名次取信号日完整截面。",
                    "",
                    "| 信号日 | 股票 | 买卖 | 旧名次 | 新名次 | 旧额（元） | 新额（元） |",
                    "| --- | --- | --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for order in row["first_trades"]:
                action = "买" if order["action"] == "buy" else "卖"
                lines.append(
                    f"| {order['signal_date']} | {order['stock']} | {action} | "
                    f"{int(order['old_rank']) if order['old_rank'] else '—'} | "
                    f"{int(order['new_rank']) if order['new_rank'] else '—'} | "
                    f"{money(order['old_amount'])} | {money(order['new_amount'])} |"
                )
            lines.append("")
    return lines


def render_account_details(result: dict) -> list[str]:
    lines = [
        "## 费用、仓位和损益",
        "",
        "| 口径 | 本金 | 交易费用（元） | 平均股票仓位 | 价格与股数损益（元） | "
        "分红与应收增量（元） | 历史段净 CAGR | 接缝收益 | 尾段收益 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, accounts in result["accounts"].items():
        for capital, row in accounts.items():
            pnl = row["pnl"]["full"]
            segment = row["segments"]
            lines.append(
                f"| {LABELS[arm]} | {int(capital)//10000} 万 | {money(row['fees'])} | "
                f"{row['mean_exposure']:.2%} | {money(pnl['price_and_shares_pnl'])} | "
                f"{money(pnl['dividend_entitled'])} | "
                f"{segment['pre_seam']['cagr_descriptive']:.5%} | "
                f"{segment['seam']['total_return']:.5%} | {segment['tail']['total_return']:.5%} |"
            )
    lines += ["", "逐股以实际卖出现金减买入现金、交易费用，加分红权益和首末裸股市值差还原。", ""]
    for capital, row in result["accounts"]["finance_age"].items():
        cagr, mdd = row["cagr"], row["mdd"]
        target_a = "达到" if cagr >= 0.26 else "未达到"
        target_b = "达到" if cagr > 0.25 and mdd < 0.20 else "未达到"
        lines.append(
            f"- {int(capital)//10000} 万档{target_a}净 CAGR ≥26%，距 26% 为 "
            f"{(cagr-0.26)*100:+.5f} 个百分点。{target_b}净 CAGR >25% 且最大回撤 <20%，"
            f"CAGR 距 25% 为 {(cagr-0.25)*100:+.5f} 个百分点，"
            f"回撤幅度距 20% 为 {(mdd-0.20)*100:+.5f} 个百分点。"
        )
        tail = row["main_contributors"]["tail"]["losses"]
        trough = row["main_contributors"]["drawdown"]["losses"]
        tail_text = "、".join(f"{item['ts_code']}（{money(item['net_pnl'])} 元）" for item in tail)
        trough_text = "、".join(
            f"{item['ts_code']}（{money(item['net_pnl'])} 元）" for item in trough
        )
        lines.append(f"  尾段贡献最低为 {tail_text}。峰谷窗贡献最低为 {trough_text}。")
    return lines


def render_coverage(result: dict, run: Path) -> list[str]:
    data = result["qualification_and_age"]
    buy = result["buy_audit"]
    financial = result["r1_financial_buys"]
    shared_scores = result["qualification_only_scores"]["common_rows"]
    lines = [
        "",
        "## 资格和公告覆盖",
        "",
        f"16 段覆盖 {data['score_days']:,} 个评分日。R1 的 {data['r1_eligible']:,} 个合格股票日中，"
        f"{data['r1_known_finance_qualified']:,} 个已证实为金融。修正合格股票日 "
        f"{data['repaired_eligible']:,}，另有 {data['unknown_passing_other_rules']:,} 个股票日"
        "通过其他条件但行业未证。SW2014、SW2021 均按有效起点含、终点不含查找，一级码使用 "
        "480000/490000，行业指数使用 801780/801790，保留有时点证明的发行人类别回退。",
        "",
        f"R1 两档已知金融股买单分别为 {buy['original_1000000']}、{buy['original_2000000']} 笔，"
        f"金额为 {money(financial['1000000']['amount'])}、{money(financial['2000000']['amount'])} 元。"
        "两个修正口径中，已知银行和非银金融通过资格、出现在排名和被买入均为零。"
        "2019-05-17 信号中的江苏金租、国元证券、国金证券于 05-20 成交，"
        f"逐笔附信号日资格、名次和金额。只修资格与 R1 共同有评分的 "
        f"{shared_scores:,} 个股票日，三种子分数与均分全相同。 "
        f"[账户取证]({report_relative(run, 'accounts')})",
        "",
        "| 事件年龄 | 合格股票日中有年龄 | 原 panel 缺席仍获年龄 | 日期型同日改用前版或暂缺 | 有值却缺年龄 | 实际年龄 0 天 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for family, row in data["ages"].items():
        lines.append(
            f"| {FAMILY_LABELS[family]} | {row['has_age']:,} | "
            f"{row['missing_panel_has_age']:,} | {row['date_only_deferred']:,} | "
            f"{row['age_missing_with_event_value']:,} | {row['age_zero']:,} |"
        )
    lines += [
        "",
        "15 组模型消费预告、快报和一致预期三类事件。公共映射也识别研报修订年龄，"
        "本批模型的特征清单未消费该族。优先用同日同证券可核对的原值版本接回年龄，"
        "其次复用本地原始事件版本。只有日期的公告或研报在下一交易日可见。"
        "当原值来自当日未可用记录时，用该日已可见的上一版本重建原值，再按自然日衰减。"
        "有值而仍无法核实对应年龄的行按原公共规则取权重 1，区分于确证为零天。",
        "",
        "按相同输入比对训练变换、折外评估和账户打分，0、120、240 天的权重分别为 1、1/2、1/4。"
        "原资格只补同日源的两个旧问题样例分别更换 7 只、3 只。"
        f" [首折与尾段核验]({report_relative(run, 'pilot_scores.json')})",
        "",
    ]
    for capital, row in result["accounts"]["finance_age"].items():
        facts = row["local_age_fallback"]
        lines.append(
            f"- {int(capital)//10000} 万档，局部回退关联前二十 "
            f"{facts['top20_stock_days']:,} 个股票日、{facts['top20_days']:,} 日，"
            f"涉及买入 {facts['buy_trades']:,} 笔、{money(facts['buy_amount_yuan'])} 元。"
        )
    counts = "、".join(
        f"{LABELS[arm]} {len(days)} 日" for arm, days in data["quality_refused"].items()
    )
    lines += [
        "",
        f"质量门整日拒评为{counts}，逐日日期在清单中。完整历史挂牌名单只覆盖 119 日，"
        "其余日沿用 R1 的当日行情与风险警示原表可读简称，缺少原始退市整理状态的日子保留资料缺口。"
        "R1 和只修金融资格口径保留首轮事件评分约定，公告修正差额包含接回衰减及同日未可用版本的隔离。",
    ]
    return lines


def render_reset(result: dict) -> list[str]:
    proof = result["accounts"]["finance_age"][str(CAPITALS[0])]
    seam, tail = proof["segments"]["seam"], proof["segments"]["tail"]
    excluded = proof["same_engine_reset"]["unmatched_historical_days"]
    lines = [
        "",
        "## 同窗折内重置与连续结转",
        "",
        "每个历史折取 R1 实际折内交易日、冻结评分段、连续账户日历的交集。"
        "重置账每折以对应本金全现金起步。折内比较使用同一评分、行情、费用及公司行为事件簿，"
        "严格配对前后端点均落在折内的收益区间。折首现金起步区间单列，"
        f"2026-01-06 至 2026-02-02 为 v14 接缝（{seam['trading_days']} 个区间），"
        f"02-03 起为 v15 尾段（{tail['trading_days']} 个区间）。接缝和尾段收益列在上表。",
        "",
        "| 口径 | 本金 | 折内同窗区间 | 重置 CAGR／回撤 | 连续 CAGR／回撤 | 另列折首区间 | 未配对历史区间 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, accounts in result["accounts"].items():
        for capital, row in accounts.items():
            reset = row["same_engine_reset"]
            left, right = reset["reset"], reset["continuous"]
            lines.append(
                f"| {LABELS[arm]} | {int(capital)//10000} 万 | {reset['within_fold_intervals']:,} | "
                f"{left['cagr']:.5%}／{left['mdd']:.5%} | {right['cagr']:.5%}／{right['mdd']:.5%} | "
                f"{reset['fold_entry_intervals']} | {len(reset['unmatched_historical_days'])} |"
            )
    if excluded:
        lines += [
            "",
            f"另有 {len(excluded)} 个历史区间有连续账和有效评分、没有 R1 实际折内执行日。"
            f"区间终点从 {excluded[0]} 至 {excluded[-1]}，逐日清单见机器结果。",
        ]
    return lines


def capture_code(run: Path) -> dict:
    implementation = workspace_identity(ROOT)
    destination = run / "code"
    destination.mkdir(exist_ok=True)
    names = {}
    for source in sorted(Path(__file__).parent.glob("a_v2_baseline*.py")):
        copyfile(source, destination / source.name)
        names[source.relative_to(ROOT).as_posix()] = file_sha(source)
    manifest = parse_toml((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        **implementation,
        "package_version": manifest["tool"]["poetry"]["version"],
        "research_sources": names,
    }


def checks() -> dict:
    urls = {
        "directed_tests": "logs/p7_a_step0_repair_tests_final_20261206.log",
        "complexity_src": "logs/p7_a_step0_repair_complexity_src_20261206.log",
        "complexity_src_scripts": "logs/p7_a_step0_repair_complexity_scripts_20261206.log",
    }
    result = {}
    for name, location in urls.items():
        path = ROOT / location
        if not path.exists():
            continue
        content = path.read_bytes()
        encoding = "utf-16" if content.startswith((BOM_UTF16_LE, BOM_UTF16_BE)) else "utf-8-sig"
        lines = content.decode(encoding).splitlines()
        result[name] = {
            "log": location,
            "sha256": file_sha(path),
            "terminal": [line.strip() for line in lines if line.strip()][-1],
        }
    return result


def measure(run: Path) -> dict:
    score_seconds = sum(
        read_json(run / "folds" / name / "scores.json")["seconds"] for name in ALL_SEGMENTS
    )
    paths = [
        path
        for folder in ("accounts", "pilot_accounts", "resets")
        for path in (run / folder).rglob("cash_*.json")
    ]
    timing = {
        "scores": score_seconds,
        "accounts": sum(read_json(path)["seconds"] for path in paths),
    }
    started = (run / "repair_identity.json").stat().st_mtime
    timing["started_at"] = datetime.fromtimestamp(started, tz=ZoneInfo("Asia/Shanghai")).isoformat()
    timing["elapsed_seconds"] = time() - started
    return timing


def removed_financial_buys(run: Path) -> dict:
    names = {"600901.SH": "江苏金租", "000728.SZ": "国元证券", "600109.SH": "国金证券"}
    results = {}
    for capital in CAPITALS:
        path = run / "accounts" / f"original_{capital}_buy_qualification.parquet"
        frame = pd.read_parquet(path)
        financial = frame.loc[frame["finance_state"].eq("financial")].copy()
        first = financial.loc[financial["date"].eq(financial["date"].min())].assign(
            name=lambda part: part["ts_code"].map(names)
        )
        results[str(capital)] = {
            "count": len(financial),
            "amount": float(financial["amount"].sum()),
            "first": records(first[["ts_code", "name", "trade_date", "original_rank", "amount"]]),
        }
    return results


def render(run: Path, result: dict) -> str:
    code = result["code"]
    timing = result["timing"]
    fence = chr(96) * 3
    lines = [
        "# P7 A 袖第 0 步修正基准",
        "",
        f"运行编号 {run.name}，父运行 {result['parent_run']}。"
        "复用 14 个历史组和 1 个尾段组的 45 个已注册种子权重，新增拟合 0 次、资料采购费 0 元。"
        "证据等级 H，交付评审。 "
        f"[实物清单]({report_relative(run, 'delivery_receipt.json')})",
        "",
    ]
    lines.extend(render_tables(result))
    lines.extend(render_trades(result))
    lines.extend(render_account_details(result))
    lines.extend(render_coverage(result, run))
    lines.extend(render_reset(result))
    lines += [
        "",
        "## 重现与验收",
        "",
        "各连续账户从 2019-03-29 全现金起步，2019-04-01 至 2026-10-29 以相同 Top20、"
        "两批建仓、半凯利、费税、成交限制与公司行为独立运行。每本 1,839 个权益点、"
        "1,838 个收益区间，逐日核对现金、市值、应收和权益。R1 历史折内 23.01398%／29.20071% 继续封存。",
        "",
        f"全窗评分 {timing['scores']/60:.2f} 分钟，账户引擎净运行 {timing['accounts']/60:.2f} 分钟，"
        f"自修正身份落盘至汇总经过 {timing['elapsed_seconds']/60:.2f} 分钟。"
        f"软件版本 {code['package_version']}，Git 基点 {code['git_commit']}，"
        f"工作区{'有改动' if code['git_dirty'] else '干净'}，代码态摘要 {code['source_digest']}。",
        "",
    ]
    for name, row in result["verification"].items():
        lines.append(f"- {name} · {row['terminal']}")
    lines += [
        "",
        f"{fence}powershell",
        f"python -X utf8 -m scripts.v2_p7.a_v2_baseline {run.name} "
        f"--phase repair-all --parent-run {result['parent_run']}",
        fence,
        "",
        "请按实物评审修正双账及日期型公告版本处理。1A 盈利兑现与 1B 年报类长期固定值特征"
        "分别在修正基准评审后检验。",
    ]
    return "\n".join(lines) + "\n"


def publish(run: Path, parent: Path) -> None:
    result_path = run / "repair_result.json"
    output = ROOT / "docs/reports" / f"{run.name}.md"
    identity = read_json(run / "repair_identity.json")
    rankings, score_receipts = load_repair_rankings(run, parent, ALL_SEGMENTS)
    data, missing = input_audit(run)
    accounts = account_evidence(run, parent, rankings, missing)
    comparison = comparison_evidence(run, accounts, rankings)
    result = {
        **identity,
        "qualification_and_age": data,
        "qualification_only_scores": qualification_only_scores(run, parent),
        "accounts": accounts,
        "comparisons": comparison,
        "buy_audit": read_json(run / "accounts/buy_audit.json"),
        "r1_financial_buys": removed_financial_buys(run),
        "pilot": read_json(run / "pilot_scores.json"),
        "timing": measure(run),
        "code": capture_code(run),
        "verification": checks(),
    }
    write_json(result_path, result)
    output.write_text(render(run, result), encoding="utf-8")
    artifacts = {
        path.relative_to(run).as_posix(): file_sha(path)
        for path in sorted(run.rglob("*"))
        if path.is_file() and path.name not in {"phase.pid", "delivery_receipt.json"}
    }
    write_json(
        run / "delivery_receipt.json",
        {
            **identity,
            "report": {"path": output.relative_to(ROOT).as_posix(), "sha256": file_sha(output)},
            "machine_result": {"path": result_path.name, "sha256": file_sha(result_path)},
            "score_receipts": score_receipts,
            "parent_report": read_json(parent / "delivery_receipt.json")["report_path"],
            "code": result["code"],
            "verification": result["verification"],
            "timing": result["timing"],
            "files": artifacts,
        },
    )
    logger.info("{} 修正基准报告和实物清单落盘，{} 项", run.name, len(artifacts))
