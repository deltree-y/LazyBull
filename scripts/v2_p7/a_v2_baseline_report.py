"""将第 0 步拟合、排名、订单与两档资金守恒证据汇成结论。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, REFERENCE, ROOT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import END, GAP, START, TAIL
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS, HISTORICAL_FOLDS
from scripts.v2_p7.a_v2_baseline_scores import SCORE_FIELDS
from scripts.v2_p7.cashflow_sleeve_split.metrics import (
    account_metrics,
    chain_frame,
    segment_metrics,
)
from src.lazybull.v2.common.chain_metrics import calculate_chain_metrics
from src.lazybull.v2.hosts.backtest.runs_writer import _build_chain_nav

TABLES = ("daily", "trades", "holdings_snapshot", "attribution")
REPRO = DATA / "reports/p7_v2a_repro_20261206"


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def one_batch(path: Path) -> Path:
    batches = list((path / "runs").glob("wf_*"))
    if len(batches) != 1:
        raise ValueError(f"未找到唯一冻结批：{path}")
    return batches[0]


def latest_batch(run: Path, mode: str) -> Path:
    stage = run / "replays" / mode
    return stage / "runs" / read_json(stage / "receipt.json")["wf_run_id"]


def fold_path(batch: Path, name: str) -> Path:
    return batch / "folds" / name


def read_table(folder: Path, key: str) -> pd.DataFrame:
    return (
        pd.read_parquet(folder / f"{key}.parquet")
        .drop(columns=["run_id", "wf_run_id", "model_version"], errors="ignore")
        .reset_index(drop=True)
    )


def dates_of_drawdown(nav: pd.Series, dates: pd.Series) -> dict[str, Any]:
    drawdowns = nav.div(nav.cummax()).sub(1)
    bottom = int(drawdowns.idxmin())
    peak = int(nav.iloc[: bottom + 1].idxmax())
    return {"peak": str(dates.iloc[peak]), "bottom": str(dates.iloc[bottom])}


def chain_read(folders: list[Path]) -> dict[str, Any]:
    tables = [read_table(folder, "daily") for folder in folders]
    frame = _build_chain_nav(
        [{"split_index": i, "nav_curve": daily} for i, daily in enumerate(tables)]
    )
    clock = pd.concat([daily["trade_date"] for daily in tables], ignore_index=True)
    metrics = calculate_chain_metrics(frame)
    return {
        **metrics,
        **dates_of_drawdown(frame["nav"], clock),
        "nav_points": len(frame),
        "first_day": str(clock.iloc[0]),
        "last_day": str(clock.iloc[-1]),
        "chain_equivalent_100w": float(frame["nav"].iloc[-1]) * 1e6,
    }


def table_differences(left: Path, right: Path) -> dict[str, Any]:
    facts = {}
    for name in TABLES:
        baseline, candidate = read_table(left, name), read_table(right, name)
        exact = baseline.equals(candidate)
        key = {
            "daily": "trade_date",
            "trades": "trade_date",
            "holdings_snapshot": "trade_date",
            "attribution": "execution_date",
        }[name]
        mismatch = []
        if not exact and key in baseline and key in candidate:
            pairs = [dict(tuple(frame.groupby(key, sort=False))) for frame in (baseline, candidate)]
            mismatch = [
                str(day)
                for day in sorted(set(pairs[0]) | set(pairs[1]))
                if day not in pairs[0]
                or day not in pairs[1]
                or not pairs[0][day]
                .reset_index(drop=True)
                .equals(pairs[1][day].reset_index(drop=True))
            ]
        facts[name] = {
            "exact": exact,
            "rows_left": len(baseline),
            "rows_right": len(candidate),
            "different_dates": mismatch,
            "first_different_date": next(iter(mismatch), None),
        }
    return facts


def selected_order_delta(run: Path, left: Path, right: Path, fold: Path) -> dict[str, Any]:
    columns = [
        "signal_date",
        "ranking_date",
        "execution_date",
        "execution_stage",
        "actual_ts_code",
    ]
    parts = []
    value_columns = ["actual_rank", "pred_score", "target_weight"]
    for prefix, path in (("dated_st", left), ("point_in_time", right)):
        rows = read_table(path, "attribution")
        rows = rows.loc[rows["status"].eq("filled")].copy()
        rows["occurrence"] = rows.groupby(columns, dropna=False).cumcount()
        keep = [*columns, "occurrence", *value_columns]
        parts.append(rows[keep].rename(columns={key: f"{prefix}_{key}" for key in value_columns}))
    paired = parts[0].merge(
        parts[1], on=[*columns, "occurrence"], how="outer", indicator=True, validate="one_to_one"
    )
    changed = paired.loc[paired["_merge"].ne("both")].copy()
    state = ["basic_eligible", "pass_amount", "pass_value", "pass_industry", "in_original"]
    for field in state:
        changed[field] = pd.Series(pd.NA, index=changed.index, dtype="boolean")
    ranking_days = changed["ranking_date"].fillna(changed["signal_date"])
    for day, group in changed.groupby(ranking_days, sort=False):
        source = run / "inference" / f"{day}.parquet"
        if source.exists():
            evidence = pd.read_parquet(source, columns=["ts_code", *state]).set_index("ts_code")
            changed.loc[group.index, state] = evidence.reindex(group["actual_ts_code"]).to_numpy()
    path = fold / "buy_order_qualification_differences.parquet"
    changed.to_parquet(path, index=False)
    removals = changed.loc[changed["_merge"].eq("left_only")]
    return {
        "rows": len(changed),
        "path": relative(path),
        "sha256": file_sha(path),
        "first_signal": None if changed.empty else str(changed["signal_date"].min()),
        "old_orders_failing_each_new_rule": {
            rule: int(removals[rule].eq(False).sum()) if rule in removals else 0 for rule in state
        },
    }


def training_comparison(folder: Path) -> dict[str, Any]:
    fit = read_json(folder / "fit_replay.json")
    path = folder / "panel_seed_comparison.parquet"
    df = pd.read_parquet(path)
    test = {}
    for field in SCORE_FIELDS:
        left, right = df[f"frozen_{field}"], df[f"retrained_{field}"]
        diff = left.sub(right).abs()
        test[field] = {
            "max_absolute_difference": float(diff.max()),
            "mean_absolute_difference": float(diff.mean()),
            "different": int(left.ne(right).sum()),
        }
    a, b = df["frozen_rank"], df["retrained_rank"]
    different = ~((a.isna() & b.isna()) | a.eq(b))
    rank_gap = df.loc[different, ["trade_date", "ts_code", "frozen_rank", "retrained_rank"]]
    rank_gap.to_parquet(folder / "top20_differences.parquet", index=False)
    return {
        "fit": fit,
        "original_model_file_equal": fit["model_sha256"]
        == file_sha(
            REFERENCE
            / "root/models/stock_selection"
            / f"v{int(folder.name.removeprefix('split')) + 1}_model.joblib"
        ),
        "prediction_rows": len(df),
        "difference": test,
        "days_with_top20_change": int(rank_gap["trade_date"].nunique()),
        "first_top20_change": None if rank_gap.empty else str(rank_gap["trade_date"].min()),
    }


def history_report(run: Path) -> dict[str, Any]:
    original = one_batch(REFERENCE)
    frozen_now = one_batch(REPRO / "current_models_r1")
    verified_dated = one_batch(REPRO / "dated_st_r2")
    dated = latest_batch(run, "dated_st")
    timed = latest_batch(run, "point_in_time")
    sources = {
        "original": [],
        "frozen_now": [],
        "dated_st_reference": [],
        "retrained": [],
        "retrained_dated_st": [],
        "point_in_time": [],
    }
    differences = {}
    for name in HISTORICAL_FOLDS:
        fold = run / "folds" / name
        retrained = run / "runs" / read_json(fold / "fit_replay.json")["wf_run_id"]
        rows = [
            fold_path(p, name)
            for p in (original, frozen_now, verified_dated, retrained, dated, timed)
        ]
        for key, path in zip(sources, rows):
            sources[key].append(path)
        differences[name] = {
            "predictions": training_comparison(fold),
            "same_input_same_execution": table_differences(rows[1], rows[3]),
            "same_model_dated_st": table_differences(rows[3], rows[4]),
            "same_model_full_qualification": table_differences(rows[4], rows[5]),
            "filled_buy_changes_by_qualification": selected_order_delta(
                run, rows[4], rows[5], fold
            ),
        }
    return {
        "chains": {name: chain_read(folds) for name, folds in sources.items()},
        "folds": differences,
        "fold_business_tables": {
            key: [relative(folder) for folder in folders] for key, folders in sources.items()
        },
    }


def check_pilot(run: Path) -> None:
    """核对首折真实训练、重载预测与账本，收益差额不作停训闸门。"""
    name = HISTORICAL_FOLDS[0]
    fold = run / "folds" / name
    frozen_now = fold_path(one_batch(REPRO / "current_models_r1"), name)
    actual = fold_path(run / "runs" / read_json(fold / "fit_replay.json")["wf_run_id"], name)
    checks = {
        "training_and_scores": training_comparison(fold),
        "ledger": table_differences(frozen_now, actual),
        "frozen_chain": chain_read([frozen_now]),
        "retrained_chain": chain_read([actual]),
    }
    if checks["training_and_scores"]["prediction_rows"] < 1:
        raise ValueError("首折重载未生成样本外分数")
    write_json(fold / "pilot_validation.json", checks)


def account_report(run: Path, capital: int) -> dict[str, Any]:
    receipt = read_json(run / "accounts" / f"cash_{capital}.json")
    folder = run / "accounts" / receipt["directory"]
    for name, expected in receipt["files"].items():
        if file_sha(folder / name) != expected:
            raise ValueError(f"连续账户证据漂移：{folder / name}")
    daily = read_json(folder / "daily.json")
    corporate = read_json(folder / "corporate.json")
    frame = chain_frame(daily, str(capital))
    allocations = pd.DataFrame(daily)
    costs = float(allocations["fees"].sum())
    dividends = float(sum(corporate["cash_paid_by_day"].values()) + daily[-1]["receivable"])
    fees_on_nav = costs / allocations["total_value"].mean()
    return {
        **account_metrics(daily, str(capital)),
        **dates_of_drawdown(frame["nav"], frame["trade_date"]),
        "pre_seam": segment_metrics(frame, START, "20260105"),
        "seam": segment_metrics(frame, GAP, "20260202"),
        "tail": segment_metrics(frame, TAIL, END),
        "price_and_share_pnl_yuan": float(daily[-1]["total_value"] - capital - dividends + costs),
        "dividend_cash_plus_ending_receivable_yuan": dividends,
        "fees_yuan": costs,
        "fees_over_mean_equity": float(fees_on_nav),
        "mean_stock_exposure": float(
            allocations.iloc[1:]["market_value"].div(allocations.iloc[1:]["total_value"]).mean()
        ),
        "trades": len(read_json(folder / "trades.json")),
        "validation": read_json(folder / "validation.json"),
        "directory": relative(folder),
    }


def qualification_report(run: Path) -> dict[str, Any]:
    daily = [
        row for name in ALL_SEGMENTS for row in read_json(run / "folds" / name / "coverage.json")
    ]
    receipts = [read_json(run / "inference" / f"{row['day']}.json") for row in daily]
    return {
        "dates": len(daily),
        "mother_rows": sum(row["mother"] for row in daily),
        "eligible": sum(row["eligible"] for row in daily),
        "model_scored": sum(row["predicted"] for row in daily),
        "eligible_missing_panel": sum(row["eligible_missing_panel"] for row in daily),
        "unknown_industry_pass_other_rules": sum(
            row["unknown_industry_pass_other_rules"] for row in daily
        ),
        "quality_refused_days": [row["day"] for row in daily if row["quality_refused"]],
        "top20_changed_days": sum(
            bool(row["added_top20"] or row["removed_top20"]) for row in daily
        ),
        "listing_full_page_days": sum(row["listing_sha256"] is not None for row in receipts),
        "restore_route_days": pd.Series([row["route"] for row in receipts])
        .value_counts()
        .to_dict(),
    }


def reproduction_summary(history: dict[str, Any]) -> str:
    folds = history["folds"].values()
    models = sum(fold["predictions"]["original_model_file_equal"] for fold in folds)
    scores = sum(fold["predictions"]["prediction_rows"] for fold in folds)
    deviations = sum(fold["predictions"]["difference"]["score"]["different"] for fold in folds)
    ledgers = sum(
        all(table["exact"] for table in fold["same_input_same_execution"].values())
        for fold in folds
    )
    return (
        f"{models} 折注册模型文件与归档逐字节相同。"
        f"在相同当前输入上比较了 {scores:,} 个股票日，集成分数有 {deviations:,} 个不同。"
        f"当前原入口的四张业务表在 {ledgers} 折逐字段相同。"
    )


def render_measurements(results: dict[str, Any]) -> list[str]:
    lines = [
        "| 回放口径 | 净 CAGR | 最大回撤幅度 | 回撤峰值日 | 谷值日 | 期末权益 |",
        "| --- | ---: | ---: | --- | --- | ---: |",
    ]
    labels = {
        "original": "10 月封存权重及原折内账本",
        "frozen_now": "封存权重及当前原入口",
        "dated_st_reference": "封存权重及当日 ST",
        "retrained": "重训权重及当前原入口",
        "retrained_dated_st": "重训权重及当日 ST",
        "point_in_time": "重训权重及当日完整买入规则",
    }
    for key, values in results["history"]["chains"].items():
        lines.append(
            f"| {labels[key]} | {values['cagr']:.5%} | {-values['max_drawdown']:.5%} | "
            f"{values['peak']} | {values['bottom']} | {values['chain_equivalent_100w']:,.2f}（链式等值） |"
        )
    for key, values in results["accounts"].items():
        lines.append(
            f"| {int(key) // 10000} 万连续现金账户 | {values['chain']['cagr']:.5%} | "
            f"{-values['chain']['max_drawdown']:.5%} | {values['peak']} | {values['bottom']} | "
            f"{values['ending_value']:,.2f} |"
        )
    chains = results["history"]["chains"]
    lines.extend(
        [
            "",
            "折内链式净值按归档定义在每折重置本金，连续账户从 2019-03-29 起结转实际现金、"
            "持仓和应收。折内与连续表项各自使用实测日历。",
            "",
            "| 同一折内日历的变化 | 净 CAGR 变化（百分点） | 回撤幅度变化（百分点） |",
            "| --- | ---: | ---: |",
        ]
    )
    for label, before, after in (
        ("当前输入下重训权重", "frozen_now", "retrained"),
        ("重训权重下启用当日 ST", "retrained", "retrained_dated_st"),
        ("当日 ST 后加入实际买入规则和无标签母表", "retrained_dated_st", "point_in_time"),
    ):
        cagr_delta = (chains[after]["cagr"] - chains[before]["cagr"]) * 100
        mdd_delta = (chains[before]["max_drawdown"] - chains[after]["max_drawdown"]) * 100
        lines.append(f"| {label} | {cagr_delta:+.4f} | {mdd_delta:+.4f} |")
    return lines


def render(run: Path, results: dict[str, Any]) -> str:
    doc_path = root_report(run)
    machine = "../../" + relative(run / "step0_result.json")
    lines = [
        "# P7 A 袖第 0 步 v2 基线",
        "",
        f"运行编号 `{run.name}`。结果为等级 H 的历史证据，金额为人民币。 [运行实物]({machine})",
        "",
        *render_measurements(results),
        "",
        "## 实际拟合与历史资格",
        "",
    ]
    q = results["qualification"]
    budget = results["budget"]
    lines.extend([reproduction_summary(results["history"]), ""])
    lines.append(
        f"历史 14 折与尾段各拟合 3 个 CUDA 子模型。"
        f"历史拟合及折内核验用时 {budget['historical_fit_pipeline_seconds'] / 3600:.2f} 小时，"
        f"尾段拟合用时 {budget['tail_fit_pipeline_seconds'] / 60:.1f} 分钟，资料采购费 0 元。"
        f"无标签母表登记 {q['mother_rows']:,} 个股票日，合格 {q['eligible']:,}，"
        f"实际评分 {q['model_scored']:,}。合格但原 panel 缺席 {q['eligible_missing_panel']:,} 个，"
        f"影响 {q['top20_changed_days']} 个信号日的前二十。"
        f"行业未证且其余规则通过 {q['unknown_industry_pass_other_rules']:,} 个。"
    )
    tail = results["tail_training"]["boundary"]
    lines.extend(
        [
            "",
            f"接缝沿用第 14 折至 2026-02-02。尾段首信号日为 {tail['first_oos']}。"
            f"截至 {tail['asof']} 收盘，T+21 已成熟的最晚信号日为 {tail['latest_mature_signal']}。"
            "尾段沿用原回归和早停规则，以该交易日作为外层训练上界。",
            "",
            f"有 {q['listing_full_page_days']} 日可回读完整历史挂牌名单。其余日使用当日行情"
            "及风险警示原表内可查的简称。资料无法覆盖的退市整理状态记为缺口。"
            "行业按有效区间和可核实的已披露发行人类别判断，行业历史版本来自回采资料。",
            "",
            "补回原表缺席股日时保留可核实的当时输入，其余单元保持缺失。"
            "早停曲线记录原训练器的验证逐日 RankIC，拟合样本整体指标保留在种子模型包。",
        ]
    )
    lines.extend(["", "## 两档资金的损益", ""])
    for key, values in results["accounts"].items():
        cagr = values["chain"]["cagr"]
        dd = -values["chain"]["max_drawdown"]
        pass_r = "达到" if cagr >= 0.26 else "未达到"
        pass_both = "达到" if cagr > 0.25 and dd < 0.20 else "未达到"
        lines.append(
            f"- {int(key) // 10000} 万账户股票价格及股份损益 "
            f"{values['price_and_share_pnl_yuan']:,.2f} 元，分红与期末应收 "
            f"{values['dividend_cash_plus_ending_receivable_yuan']:,.2f} 元，"
            f"交易费用 {values['fees_yuan']:,.2f} 元，平均股票仓位 {values['mean_stock_exposure']:.2%}。"
            f"接缝前净 CAGR {values['pre_seam']['cagr_descriptive']:.2%}，"
            f"接缝累计收益 {values['seam']['total_return']:.2%}，尾段累计收益 "
            f"{values['tail']['total_return']:.2%}。{pass_r}净 CAGR ≥26%，"
            f"{pass_both}净 CAGR >25% 且回撤 <20%。"
            f"净 CAGR 相对 26% 为 {(cagr - 0.26) * 100:+.2f} 个百分点，"
            f"回撤幅度相对 20% 为 {(dd - 0.20) * 100:+.2f} 个百分点。"
        )
    lines.extend(
        [
            "",
            "## 复跑",
            "",
            "从仓库根执行。已有种子、折、评分与账户按各自收据回读校验。",
            "",
            "```powershell",
            f"python -X utf8 -m scripts.v2_p7.a_v2_baseline {run.name}",
            "```",
            "",
            f"报告路径 `{relative(doc_path)}`。",
        ]
    )
    return "\n".join(lines) + "\n"


def root_report(run: Path) -> Path:
    return ROOT / "docs/reports" / f"{run.name}.md"


def publish_report(run: Path) -> None:
    results = {
        "history": history_report(run),
        "qualification": qualification_report(run),
        "accounts": {str(capital): account_report(run, capital) for capital in (1000000, 2000000)},
        "tail_training": read_json(run / "folds/tail/fit_replay.json"),
    }
    fitted = [
        read_json(path)
        for name in ALL_SEGMENTS
        for path in sorted((run / "folds" / name).glob("seed*.json"))
    ]
    if len(fitted) != 45 or any(not row["device"].startswith("cuda") for row in fitted):
        raise ValueError("训练交付必须含 45 份真实 CUDA 种子回执")
    results["budget"] = {
        "historical_fit_pipeline_seconds": sum(
            fold["predictions"]["fit"]["wall_seconds"]
            for fold in results["history"]["folds"].values()
        ),
        "tail_fit_pipeline_seconds": results["tail_training"]["wall_seconds"],
        "seed_fit_seconds": sum(row["wall_seconds"] for row in fitted),
        "input_purchase_yuan": 0,
    }
    write_json(run / "step0_result.json", results)
    root_report(run).write_text(render(run, results), encoding="utf-8")
