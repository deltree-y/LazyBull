"""第三轮交付报告、原暴露订单和机器可读结果。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_repair_accounts import CAPITALS
from scripts.v2_p7.a_v2_baseline_repair_attribution import transaction_frame
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS
from scripts.v2_p7.a_v2_step0_r3_accounts import PAIRS, account_path, compare_pair, load_rankings
from scripts.v2_p7.a_v2_step0_r3_audit import audit_group
from scripts.v2_p7.a_v2_step0_r3_fit import GROUPS, preserve_oos_matrix
from scripts.v2_p7.a_v2_step0_r3_inputs import R1, R2, RUN_ID, frame_path, parquet_atomic
from scripts.v2_p7.a_v2_step0_r3_score import ARMS

TITLES = {
    "r2": "① R2 实物",
    "events": "② 补事件内容",
    "input": "③ 完整修正输入",
    "refit": "④ 修正输入并按折重训",
}
EVENTS = ["forecast_freshness_days", "express_freshness_days", "consensus_freshness_days"]
REPORT_AGES = ["fundamental_freshness_days", "cashflow_freshness_days"]


def prior_buys(run: Path) -> dict:
    old_ages, new_values = {}, {}
    raw_columns = [
        "ts_code",
        *REPORT_AGES,
        "cash__release",
        "cash__first",
        "fina_profit_dedt_release",
        "fina_profit_dedt_first",
        "profit_dedt",
        "zscore_profit_dedt",
    ]
    ranks = {arm: load_rankings(run, arm)[0] for arm in ARMS}
    result = {}
    for capital in CAPITALS:
        parent = transaction_frame(account_path(run, "r2", capital))
        all_buys = parent.loc[parent["action"].eq("buy")]
        original = []
        for day, trades in all_buys.groupby("signal_date"):
            if day not in old_ages:
                source = R1 / "inference" / f"{day}.parquet"
                if file_sha(source) != read_json(source.with_suffix(".json"))["sha256"]:
                    raise ValueError(f"{day} R1 母表散列变动")
                old_ages[day] = pd.read_parquet(
                    source, columns=["ts_code", *REPORT_AGES]
                ).set_index("ts_code")
            scores = old_ages[day].reindex(trades["stock"])
            mask = scores.eq(0).any(axis=1).to_numpy()
            if mask.any():
                scores.index = trades.index
                displayed = trades.loc[mask].join(scores.loc[mask])
                original.append(displayed.assign(ts_code=displayed["stock"]))
        affected = pd.concat(original, ignore_index=True)
        if len(affected) != 18 or affected["signal_date"].nunique() != 10:
            raise ValueError(f"{capital} R2 同日财报真实买单未复现为 18 笔和 10 个排名日")
        for day in affected["signal_date"].unique():
            if day not in new_values:
                new_values[day] = pd.read_parquet(frame_path(run, day), columns=raw_columns).assign(
                    signal_date=day
                )
        repaired = pd.concat(
            [new_values[day] for day in affected["signal_date"].unique()], ignore_index=True
        )
        affected = affected.merge(
            repaired,
            on=["ts_code", "signal_date"],
            suffixes=("_old", "_new"),
            validate="many_to_one",
        )
        keys = ["date", "signal_date", "stock"]
        for arm in ARMS:
            trades = transaction_frame(account_path(run, arm, capital))
            buys = trades.loc[trades["action"].eq("buy")].groupby(keys)[["amount", "shares"]].sum()
            affected = affected.merge(
                buys.add_prefix(f"{arm}_"), on=keys, how="left", validate="many_to_one"
            )
            affected[f"{arm}_status"] = (
                affected[f"{arm}_amount"].fillna(0).gt(0).map({True: "仍买入", False: "原日未买入"})
            )
            affected[f"{arm}_rank"] = [
                next((i for i, (code, _) in enumerate(ranks[arm][day], 1) if code == stock), None)
                for day, stock in zip(affected["signal_date"], affected["stock"])
            ]
        parquet_atomic(affected, run / "analysis" / f"original_report_trades_{capital}.parquet")
        result[str(capital)] = {
            "rows": len(affected),
            "days": affected["signal_date"].nunique(),
            "original_yuan": float(affected["amount"].sum()),
            "still_executed": {
                arm: int(affected[f"{arm}_amount"].fillna(0).gt(0).sum()) for arm in ARMS
            },
            "changed_original_amount": {
                arm: int(
                    (
                        affected[f"{arm}_amount"].notna()
                        & affected[f"{arm}_amount"].ne(affected["amount"])
                    ).sum()
                )
                for arm in ARMS
            },
        }
    return result


def event_readout(run: Path) -> dict:
    exposure = pd.concat(
        [pd.read_parquet(run / "folds" / name / "event_recovery.parquet") for name in ALL_SEGMENTS],
        ignore_index=True,
    )
    cover = pd.concat(
        [
            pd.read_parquet(run / "folds" / name / "coverage.parquet").assign(segment=name)
            for name in ALL_SEGMENTS
        ],
        ignore_index=True,
    )
    parquet_atomic(cover, run / "analysis" / "input_coverage.parquet")
    flags = exposure.pivot_table(
        index=["trade_date", "ts_code"],
        columns="classification",
        values="legacy_missing",
        aggfunc="any",
        fill_value=False,
    )
    if len(flags) != 73169:
        raise ValueError(f"R2 漏值股票日分母变化 {len(flags)}")
    recoverable = flags.get("recoverable", pd.Series(False, index=flags.index))
    unproven = flags.get("unproven", pd.Series(False, index=flags.index)) & ~recoverable
    truly_missing = ~recoverable & ~unproven
    out = flags.reset_index()[["trade_date", "ts_code"]].assign(
        recovered=recoverable.to_numpy(),
        unproven=unproven.to_numpy(),
        source_missing=truly_missing.to_numpy(),
    )
    impact = {}
    cohort = pd.MultiIndex.from_frame(out[["trade_date", "ts_code"]])
    for arm in ARMS:
        ranking, _ = load_rankings(run, arm)
        top = {(day, code) for day, ranked in ranking.items() for code, _ in ranked[:20]}
        out[f"{arm}_top20"] = cohort.isin(top)
        changed = set()
        if arm != "r2":
            for segment in ALL_SEGMENTS:
                difference = run / "analysis" / f"{arm}_minus_r2" / f"{segment}_score_diff.parquet"
                keys = pd.read_parquet(difference, columns=["trade_date", "ts_code"])
                changed.update(cohort.intersection(pd.MultiIndex.from_frame(keys)))
        out[f"{arm}_score_changed"] = cohort.isin(changed)
        impact[arm] = {
            "top20": int(out[f"{arm}_top20"].sum()),
            "score_changed": len(changed),
            "buys": {},
        }
        for capital in CAPITALS:
            trades = transaction_frame(account_path(run, arm, capital))
            bought = trades.loc[trades["action"].eq("buy")]
            selected = bought.merge(
                out[["trade_date", "ts_code"]],
                left_on=["signal_date", "stock"],
                right_on=["trade_date", "ts_code"],
                validate="many_to_one",
            )
            impact[arm]["buys"][str(capital)] = {
                "rows": len(selected),
                "amount": float(selected["amount"].sum()),
            }
    parquet_atomic(out, run / "analysis" / "legacy_missing_event_stock_days.parquet")
    metrics = cover.groupby("family").sum(numeric_only=True).astype(int).to_dict("index")
    return {
        "rows": len(flags),
        "recoverable": int(recoverable.sum()),
        "source_missing": int(truly_missing.sum()),
        "unproven": int(unproven.sum()),
        "family_coverage": metrics,
        "impact": impact,
    }


def fit_probe(run: Path) -> dict:
    fields = ["trade_date", "ts_code", "cons_analyst_count_30d", "cons_eps_yield_fy0"]
    filters = [("trade_date", "==", "20190401"), ("ts_code", "==", "000012.SZ")]
    evidence = {}
    for group in GROUPS:
        out = run / "groups" / group
        evidence[group] = {}
        for purpose in ("fit", "early_stop", "calibration"):
            for source in ("r1", "corrected"):
                path = out / f"{source}_{purpose}.parquet"
                rows = pd.read_parquet(path, columns=fields, filters=filters)
                evidence[group][f"{source}_{purpose}"] = rows.to_dict("records")
    write_json(run / "analysis" / "20190401_000012_actual_matrices.json", evidence)
    return evidence


def summary_tables(result: dict) -> list[str]:
    lines = [
        "| 口径 | 本金 | 期末权益（元） | 净赚（元） | 扣费净年化 | 最大回撤 | 峰值日 | 谷底日 | 跌去（元） |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for arm in ARMS:
        for capital, a in result["accounts"][arm].items():
            peak = datetime.strptime(a["peak"], "%Y%m%d").date().isoformat()
            bottom = datetime.strptime(a["bottom"], "%Y%m%d").date().isoformat()
            lines.append(
                f"| {TITLES[arm]} | {int(capital)//10000} 万 | {a['final_equity']:,.2f} | {a['net_profit']:,.2f} | {a['cagr']:.5%} | {a['mdd']:.5%} | {peak} | {bottom} | {a['drawdown_yuan']:,.2f} |"
            )
    lines += [
        "",
        "| 差额（后减前） | 本金 | 净赚差（元） | 年化差（百分点） | 回撤差（百分点） | 跌去金额差（元） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, comparison in result["comparisons"].items():
        right, left = name.split("_minus_")
        for capital, a in comparison["accounts"].items():
            lines.append(
                f"| {TITLES[right][0]}−{TITLES[left][0]} | {int(capital)//10000} 万 | {a['delta_equity']:+,.2f} | {a['delta_cagr_pp']:+.5f} | {a['delta_mdd_pp']:+.5f} | {a['delta_drawdown_yuan']:+,.2f} |"
            )
    return lines


def report_text(run: Path, result: dict) -> str:
    root = "../../" + run.relative_to(ROOT).as_posix()
    event = result["event_recovery"]
    train = result["groups"]
    case = result["training_known_case"]
    case_folds = "、".join(group for group, actual in case.items() if actual["r1_fit"])
    lines = [
        "# v2 A 袖第 0 步第三轮实测报告",
        "",
        f"运行 `{RUN_ID}`，完成于 {result['completed_at']}。2019-03-29 以现金起步，2019-04-01 至 2026-10-29 连续执行。",
        "",
        *summary_tables(result),
        "",
        "## 输入、拟合和目标",
        "",
        f"1. 输入范围涵盖 2012-11-23 至 2026-10-29。日期型公告下一交易日生效。已按本地可核原件重建财报、现金流、预告、快报和研报。R2 的 {event['rows']:,} 个漏值股票日中，{event['recoverable']:,} 个至少有一项可补，{event['source_missing']:,} 个有版本但所需内容缺失，{event['unproven']:,} 个缺版本证明。",
        f"2. {sum(v['route']=='refit' for v in train.values())} 组真实重训，{sum(v['route']=='reuse' for v in train.values())} 组复用，共实际拟合 {result['new_fits']} 个种子。第 14 组覆盖 2026-01-06 至 02-02；尾段组从 02-03 使用。",
        "3. 每本账户均有 1,839 个净值点、1,838 个区间，逐日权益守恒，已知金融股资格、排名和买单均为零。",
    ]
    for capital, a in result["accounts"]["refit"].items():
        goal = a["conditions"]
        lines.append(
            f"   - {int(capital)//10000} 万档净年化 ≥26% {'达到' if goal['cagr_at_least_26'] else '未达'}，净年化 >25% 且最大回撤 <20% {'达到' if goal['cagr_over_25_and_mdd_under_20'] else '未达'}。"
        )
    lines += [
        "",
        "历史 23.01398% 年化为封存 14 折各自现金重置的折内读数。基准采纳由用户裁决，1A 与 1B 待基准评审。",
        "",
        "## 输入差例及逐折核验",
        "",
        "在本地可核原件范围内，逐日评分和实际矩阵核到的无依据提前取用、有值缺年龄、有据可补却漏填均为零。原件缺项和缺证字段按用途与数据家族登记。",
        "按本地原件的公告日和报告期解析版本。财报状态保留可核有效值，现金流沿用三段 TTM、稀疏利润比及原市值口径。行业与市值标准分从完整日行情母截面重算。预告、快报和研报的年龄自公告日起算，入模只衰减一次。档案只提供日期的记录按下一个交易日可用，版本缺证的字段保留缺失。",
        "②与③使用同一套重建事件值及年龄。③和④直接读取同一个落盘评分矩阵；两个口径的模型和逐日绑定分别登记。",
        "4 月 30 日排名的 000797.SZ、600658.SH 分别回到 4 月 20 日、4 月 27 日公告的上一份年报。两股 4 月 30 日公告的一季报均从 5 月 6 日收盘评分开始可用。5 月 6 日执行的旧委托对应 4 月 30 日排名。",
        "沿用原权重时，4 月 30 日两股排名分别由第 5 降至第 19、由第 9 降至第 38，两档在 5 月 6 日均未执行原来的两笔买入。",
        f"4 月 1 日限定补值重现 102 只改分，前二十成员相同。002168.SZ 的变动中点为 −79.825%，限定评分 {result['cases']['event']['002168.SZ']['limited']['score']:.6f}、第 1191 名，完整输入原权重评分 {result['cases']['event']['002168.SZ']['complete']['score']:.6f}、第 {result['cases']['event']['002168.SZ']['complete']['rank']} 名。",
        f"000012.SZ 在 {case_folds} 的 4 月 1 日实际拟合矩阵中有记录。该行原研报年龄为 0 天，30 日覆盖数为 2；修正后使用 28 天前的可见版本，原值为 1，按 120 天半衰期得到入模值 0.850667。",
        f"[原件与差例]({root}/inputs/known_cases.json) · [000012.SZ 实际拟合与早停]({root}/analysis/20190401_000012_actual_matrices.json) · [按日按族分母]({root}/analysis/input_coverage.parquet)",
        f"[拟合、早停、校准与折外的矩阵分母和空缺]({root}/analysis/matrix_input_coverage.parquet) · [训练及评分代码身份]({root}/code/identity.json)",
        "",
        "| 组 | 派发 | 拟合行 | 早停行 | 早停／校准标签最晚成熟 | 首次可评分 | 有效树（42／61／82） |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for name, group in train.items():
        c = group["comparison"]["actual"]
        labels = (
            c["early_stop"]["label_maturity"] + "／" + c["calibration"]["matrix"]["label_maturity"]
        )
        trees = "／".join(str(seed["best_iteration"] + 1) for seed in group["seed_receipts"])
        lines.append(
            f"| [{name}]({root}/groups/{name}/completed.json) | {'真训' if group['route']=='refit' else '可证复用'} | {c['fit']['rows']:,} | {c['early_stop']['rows']:,} | {labels} | {group['boundary']['first_oos']} | {trees} |"
        )
    lines += [
        "",
        "## 持续账户分段",
        "",
        "| 口径 | 本金 | 历史段累计收益／年化 | 接缝累计收益 | 尾段累计收益 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for capital, a in result["accounts"][arm].items():
            s = a["segments"]
            lines.append(
                f"| {TITLES[arm]} | {int(capital)//10000} 万 | {s['pre_seam']['total_return']:.5%}／{s['pre_seam']['cagr_descriptive']:.5%} | {s['seam']['total_return']:.5%} | {s['tail']['total_return']:.5%} |"
            )
    lines += [
        "",
        "分段继承权益和持仓。历史到 2026-01-05，接缝 20 个区间，尾段 176 个区间。",
        "",
        "## 首次差异及原财报暴露",
        "",
    ]
    for name, pairing in result["comparisons"].items():
        right, left = name.split("_minus_")
        scores = pairing["scores"]["first_score_change"][1]
        score_day = scores[0]["trade_date"] if scores else "无"
        rank_day = pairing["first_account_top20_member_change"].get("day", "无")
        changed = pairing["scores"]["changed"]
        swap_days = pairing["affected_top20_member_days"]
        lines.append(
            f"- {TITLES[right][0]}−{TITLES[left][0]} 全窗 {changed:,} 个股票日改分，{swap_days:,} 日前二十成员变化。连续账户窗首个改分日 {score_day}，首个前二十换入换出日 {rank_day}。"
        )
        for capital, a in pairing["accounts"].items():
            nav = a["first_nav_change"]
            day = nav[0]["trade_date"] if nav else "无"
            amount = nav[0]["equity_delta_yuan"] if nav else 0
            buy_delta = sum(
                trade["delta_amount"] for trade in a["first_trades"] if trade["action"] == "buy"
            )
            lines.append(
                f"  - {int(capital)//10000} 万首笔订单差异日 {a['first_trade_date'] or '无'}，当日买入额差 {buy_delta:+,.2f} 元。首个权益差异日 {day}，差 {amount:+,.2f} 元。[逐股订单、前二十、分数与权益差额]({root}/analysis/{name}/comparison.json)"
            )
    for capital, a in result["report_trades"].items():
        lines.append(
            f"- {int(capital)//10000} 万原 18 笔在 10 个排名日共买入 {a['original_yuan']:,.2f} 元。③仍成交 {a['still_executed']['input']} 笔，其中改变金额 {a['changed_original_amount']['input']} 笔。④仍成交 {a['still_executed']['refit']} 笔，其中改变金额 {a['changed_original_amount']['refit']} 笔。[逐笔对照]({root}/analysis/original_report_trades_{capital}.parquet)"
        )
    lines += [
        "",
        "## 复跑与交付",
        "",
        f"新增采购费 0 元。资料重建 {result['input_seconds']/60:.2f} 分钟，逐组合计 {sum(g['seconds'] for g in train.values())/3600:.2f} 小时。"
        f"实训种子累计 {result['timings']['seed_fit_seconds']/60:.2f} 分钟，冻结权重评分累计 {result['timings']['frozen_scoring_seconds']/60:.2f} 分钟，"
        f"按组重训及复用权重评分累计 {result['timings']['refit_scoring_seconds']/60:.2f} 分钟，六本新账户回放累计 {sum(result['timings']['account_seconds'].values())/60:.2f} 分钟。各阶段有重叠运行。",
        "",
        "```powershell",
        "python -m scripts.v2_p7.a_v2_step0_r3 all",
        "```",
        "",
        "同一命令校验已完成分区和种子后从断点继续。也可按 `inputs`、`fit`、`scores`、`accounts`、`report` 逐段执行。",
        "",
        f"[机器汇总]({root}/result.json) · [交付收据]({root}/delivery_receipt.json) · [六本新增连续账]({root}/accounts) · [逐日评分与资格]({root}/folds)",
        f"[交付代码身份]({root}/code/final_identity.json) · [逐组运行日志](../../logs/p7_a_step0_r3_all.stderr.log) · [定向回归](../../logs/p7_a_step0_r3_target.log)",
    ]
    return "\n".join(lines) + "\n"


def update_plan(result: dict) -> None:
    path = ROOT / "docs/plans/v2/p7_a_v2_incremental_optimization_20261206.md"
    original = path.read_text(encoding="utf-8")
    key = "**R3 是第 0 步第三轮**"
    lines = original.splitlines()
    position = next(i for i, line in enumerate(lines) if line.startswith(key))
    results = result["accounts"]["refit"]
    metrics = "、".join(f"{a['cagr']:.5%}／{a['mdd']:.5%}" for a in results.values())
    lines[position] = (
        f"{key}，编号 `{RUN_ID}`。已完成三类事件补值、财报可用时点修正和逐组矩阵核对。"
        f"实际拟合 {result['new_fits']} 个种子，两档新模型净年化／回撤为 {metrics}。"
        f"基准采纳待评审，1A、1B 待基准评审后独立检验。"
        f"[正式报告](../../reports/{RUN_ID}.md)"
    )
    for i, line in enumerate(lines):
        if line.startswith("| 0　修正并评审比较基准"):
            lines[i] = (
                "| 0　修正并评审比较基准 | **R3 全窗完成，基准待评审与裁决** | "
                "两档各自复算完整修正输入的冻结权重和重新学习账户，核对逐日权益守恒 | "
                f"重新学习净年化／回撤 {metrics}（100 万、200 万） |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def execution_timings(run: Path, groups: dict) -> dict:
    return {
        "seed_fit_seconds": sum(seed["wall_seconds"] for group in groups.values()
                                if group["route"] == "refit" for seed in group["seed_receipts"]),
        "frozen_scoring_seconds": sum(read_json(run / "folds" / name / "frozen_scores.json")["seconds"]
                                      for name in ALL_SEGMENTS),
        "refit_scoring_seconds": sum(read_json(run / "folds" / name / "refit_scores.json")["seconds"]
                                     for name in ALL_SEGMENTS),
        "account_seconds": {f"{arm}_{capital}": read_json(run / "accounts" / arm / f"cash_{capital}.json")["seconds"]
                            for arm in ARMS[1:] for capital in CAPITALS},
    }


def publish(run: Path) -> None:
    readings = {
        arm: {str(c): read_json(run / "analysis" / arm / str(c) / "account.json") for c in CAPITALS}
        for arm in ARMS
    }
    groups = {}
    for name in GROUPS:
        folder = run / "groups" / name
        group = read_json(folder / "completed.json")
        oos = preserve_oos_matrix(run, name)
        audit = run / "analysis" / "matrix_coverage_parts" / f"{name}.parquet"
        if not audit.is_file():
            audit_group(run, name, oos, target=audit)
        source = folder if group["route"] == "refit" else R1 / "folds" / name
        group["seed_receipts"] = [read_json(source / f"seed{seed}.json") for seed in group["seeds"]]
        group["comparison"] = read_json(folder / "comparison.json")
        groups[name] = group
    usage = pd.concat(
        [
            pd.read_parquet(run / "analysis" / "matrix_coverage_parts" / f"{name}.parquet")
            for name in GROUPS
        ],
        ignore_index=True,
    )
    parquet_atomic(usage, run / "analysis" / "matrix_input_coverage.parquet")
    comparisons = {
        f"{right}_minus_{left}": compare_pair(run, left, right, readings) for left, right in PAIRS
    }
    training_case = fit_probe(run)
    result = {
        "run_id": RUN_ID,
        "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "accounts": readings,
        "groups": groups,
        "comparisons": comparisons,
        "new_fits": sum(g["new_fits"] for g in groups.values()),
        "data_cost_yuan": 0,
        "cases": read_json(run / "inputs/known_cases.json"),
        "training_known_case": training_case,
        "event_recovery": event_readout(run),
        "report_trades": prior_buys(run),
        "input_seconds": read_json(run / "inputs/complete.json")["seconds"],
        "timings": execution_timings(run, groups),
    }
    write_json(run / "result.json", result)
    sources = Path(__file__).parent
    destination = run / "code" / "final"
    destination.mkdir(parents=True, exist_ok=True)
    final_code = {}
    for source in sorted(sources.glob("a_v2_step0_r3*.py")):
        target = destination / source.name
        target.write_bytes(source.read_bytes())
        final_code[target.relative_to(run).as_posix()] = file_sha(target)
    write_json(run / "code" / "final_identity.json", final_code)
    path = ROOT / "docs/reports" / f"{RUN_ID}.md"
    path.write_text(report_text(run, result), encoding="utf-8")
    files = {
        "report": file_sha(path),
        "result": file_sha(run / "result.json"),
        "input_identity": file_sha(run / "inputs/identity.json"),
        "final_code_identity": file_sha(run / "code/final_identity.json"),
        "r1_receipt": file_sha(R1 / "delivery_receipt.json"),
        "r2_receipt": file_sha(R2 / "delivery_receipt.json"),
        "groups": {name: file_sha(run / "groups" / name / "completed.json") for name in GROUPS},
        "scoring": {
            name: {
                phase: file_sha(run / "folds" / name / f"{phase}_scores.json")
                for phase in ("frozen", "refit")
            }
            for name in ALL_SEGMENTS
        },
        "account_receipts": {
            arm: {
                str(c): file_sha(
                    (R2 / "accounts/finance_age" if arm == "r2" else run / "accounts" / arm)
                    / f"cash_{c}.json"
                )
                for c in CAPITALS
            }
            for arm in ARMS
        },
    }
    write_json(
        run / "delivery_receipt.json",
        {"run_id": RUN_ID, "data_cost_yuan": 0, "fits": result["new_fits"], "sha256": files},
    )
    update_plan(result)
