"""A2.0-Q（E2）后半季 RankIC/Top-20 修复评估、连续与 2026 账本配对指标及预登记裁决。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a20q_accounts import EIGHT_WF_2026, YEAREND_FIXED_2026
from scripts.v2_p7.a20q_common import (
    BASE,
    BLOCK_DAYS,
    BOOTSTRAP_REPEATS,
    BOOTSTRAP_SEED,
    OUT,
    freeze,
    read_json,
    save_json,
    sha,
)
from scripts.v2_p7.a24_metrics import metrics, natural
from scripts.v2_p7.a26_readout import paired_block_bootstrap
from scripts.v2_p7.diag_d1_head_and_decay import (
    build_price_grid,
    circular_block_bootstrap_ci,
    compute_day_returns_and_state,
)


def _annualized_two_way_turnover(folder: Path, left: str, right: str) -> float:
    """计算指定时间窗内的年化双边换手率（买入+卖出成交额 / 平均资产净值 / 年数）。"""
    nav = pd.read_parquet(folder / "daily_nav.parquet")
    sub = nav.loc[nav["trade_date"].between(left, right)]
    trades = read_json(folder / "trades.json")
    traded_amt = 0.0
    for tr in trades:
        d = str(tr["date"]).replace("-", "")[:8]
        if left <= d <= right and tr.get("action") in ("buy", "sell"):
            traded_amt += abs(float(tr.get("amount", 0.0)))
    mean_eq = float(sub["total_value"].mean())
    years = (pd.Timestamp(right) - pd.Timestamp(left)).days / 365.25
    if mean_eq <= 0 or years <= 0:
        return 0.0
    return float(traded_amt / mean_eq / years)


def _compute_daily_ic_and_top20(
    board: pd.DataFrame, grid: object, dates: list[str]
) -> pd.DataFrame:
    """计算指定日榜在每日上的横截面 Spearman RankIC 与 Top-20 等权 20d 费后收益。"""
    grouped = dict(tuple(board.groupby("trade_date", sort=False)))
    rows = []
    for day in dates:
        if day not in grouped or day not in grid.date_to_idx:
            continue
        t_idx = grid.date_to_idx[day]
        if t_idx + 21 >= len(grid.dates):
            continue
        sub = grouped[day]
        codes = sub["ts_code"].to_numpy(dtype=str)
        scores = sub["score"].to_numpy(dtype=float)
        res, _ = compute_day_returns_and_state(grid, t_idx, codes)
        r_net = res["r_net_20"]
        valid = np.isfinite(scores) & np.isfinite(r_net)
        ic = (
            float(pd.Series(scores[valid]).corr(pd.Series(r_net[valid]), method="spearman"))
            if valid.sum() >= 5
            else np.nan
        )
        order = np.argsort(-scores)
        top20_ret = float(np.nanmean(r_net[order[:20]])) if len(order) >= 20 else np.nan
        rows.append(
            {
                "trade_date": day,
                "rank_ic": ic,
                "top20_net_20d": top20_ret,
                "n_stocks": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_q2_uplift() -> tuple[pd.DataFrame, dict]:
    """在 split00..split13 的 14 个后半季子窗口上直接对比 mid{k} 与原 split{k}。"""
    schedule = read_json(OUT / "quarterly_schedule.json")
    q2_segs = [
        s for s in schedule["segments"]
        if s["half"] == "q2" and s["base_segment"].startswith("split")
    ]
    assert len(q2_segs) == 14
    grid = build_price_grid("20181101", "20261030")

    fold_rows = []
    all_ic_diffs = []
    all_top20_diffs = []
    for seg in q2_segs:
        seg_name = seg["segment"]
        base_seg = seg["base_segment"]
        dates = seg["dates"]
        old_pq = BASE / "scores/maintenance/rolling" / base_seg / "full.parquet"
        new_pq = OUT / "scores" / seg_name / "full.parquet"
        old_df = pd.read_parquet(old_pq, columns=["trade_date", "ts_code", "score"])
        new_df = pd.read_parquet(new_pq, columns=["trade_date", "ts_code", "score"])
        old_m = _compute_daily_ic_and_top20(old_df, grid, dates)
        new_m = _compute_daily_ic_and_top20(new_df, grid, dates)
        merged = old_m.merge(new_m, on="trade_date", suffixes=("_old", "_new"))
        ic_diff = merged["rank_ic_new"] - merged["rank_ic_old"]
        t20_diff = merged["top20_net_20d_new"] - merged["top20_net_20d_old"]
        all_ic_diffs.append(ic_diff.to_numpy(dtype=float))
        all_top20_diffs.append(t20_diff.to_numpy(dtype=float))
        fold_rows.append(
            {
                "segment": seg_name,
                "base_group": base_seg,
                "mid_group": seg["model_group"],
                "asof_mid": seg["asof"],
                "first_day": dates[0],
                "last_day": dates[-1],
                "n_days": len(merged),
                "old_rank_ic": float(merged["rank_ic_old"].mean()),
                "new_rank_ic": float(merged["rank_ic_new"].mean()),
                "delta_rank_ic": float(ic_diff.mean()),
                "old_top20_net_20d": float(merged["top20_net_20d_old"].mean()),
                "new_top20_net_20d": float(merged["top20_net_20d_new"].mean()),
                "delta_top20_net_20d": float(t20_diff.mean()),
            }
        )
    uplift_df = pd.DataFrame(fold_rows)
    uplift_df.to_csv(OUT / "q2_ic_and_top20_uplift.csv", index=False, encoding="utf-8-sig")
    ic_ci = circular_block_bootstrap_ci(
        np.concatenate(all_ic_diffs),
        block_size=BLOCK_DAYS,
        n_boot=BOOTSTRAP_REPEATS,
        seed=BOOTSTRAP_SEED,
    )
    top20_ci = circular_block_bootstrap_ci(
        np.concatenate(all_top20_diffs),
        block_size=BLOCK_DAYS,
        n_boot=BOOTSTRAP_REPEATS,
        seed=BOOTSTRAP_SEED,
    )
    summary = {
        "n_folds": len(uplift_df),
        "ic_win_folds": int((uplift_df["delta_rank_ic"] > 0).sum()),
        "top20_win_folds": int((uplift_df["delta_top20_net_20d"] > 0).sum()),
        "mean_old_rank_ic": float(uplift_df["old_rank_ic"].mean()),
        "mean_new_rank_ic": float(uplift_df["new_rank_ic"].mean()),
        "mean_delta_rank_ic": float(uplift_df["delta_rank_ic"].mean()),
        "mean_old_top20_net_20d": float(uplift_df["old_top20_net_20d"].mean()),
        "mean_new_top20_net_20d": float(uplift_df["new_top20_net_20d"].mean()),
        "mean_delta_top20_net_20d": float(uplift_df["delta_top20_net_20d"].mean()),
        "rank_ic_diff_bootstrap_ci": ic_ci,
        "top20_diff_bootstrap_ci": top20_ci,
    }
    return uplift_df, summary


def _slice_metrics(
    nav: pd.DataFrame, folder: Path, window: str, arm: str, left: str, right: str
) -> dict:
    sub = nav.loc[nav["trade_date"].between(left, right)].copy()
    m = metrics(sub)
    m["turnover_2way_annual"] = _annualized_two_way_turnover(folder, left, right)
    return {"window": window, "arm": arm, "start": left, "end": right, **m}


def _calendar_year_slices(
    nav_a: pd.DataFrame, nav_q: pd.DataFrame, dir_a: Path, dir_q: Path
) -> list[dict]:
    rows = []
    for year in range(2019, 2027):
        y_str = str(year)
        sub_dates = nav_a.loc[nav_a["trade_date"].str.startswith(y_str), "trade_date"].tolist()
        if not sub_dates:
            continue
        prev_candidates = nav_a.loc[nav_a["trade_date"] < sub_dates[0], "trade_date"].tolist()
        left = prev_candidates[-1] if prev_candidates else sub_dates[0]
        right = sub_dates[-1]
        rows.append(_slice_metrics(nav_a, dir_a, f"cal_{y_str}", "A2.0", left, right))
        rows.append(_slice_metrics(nav_q, dir_q, f"cal_{y_str}", "A2.0-Q", left, right))
    return rows


def decide_e2(
    main_a: dict,
    main_q: dict,
    ext_a: dict,
    ext_q: dict,
    q2_summary: dict,
) -> dict:
    """严格按 E2 协议第 4.1 节冻结判据裁决 A2.0-Q。"""
    def _window_pass(a: dict, q: dict) -> dict:
        d_cagr = float(q["natural_cagr"] - a["natural_cagr"])
        mdd_narrow = float(a["mdd"] - q["mdd"])
        branch_ret = d_cagr >= 0.0075 and mdd_narrow >= -0.005
        branch_mdd = mdd_narrow >= 0.015 and d_cagr >= -0.003
        return {
            "delta_natural_cagr": d_cagr,
            "mdd_narrow": mdd_narrow,
            "return_branch": bool(branch_ret),
            "mdd_branch": bool(branch_mdd),
            "passed": bool(branch_ret or branch_mdd),
        }

    main_check = _window_pass(main_a, main_q)
    ext_check = _window_pass(ext_a, ext_q)
    gate1 = bool(main_check["passed"] or ext_check["passed"])

    ic_p5 = q2_summary["rank_ic_diff_bootstrap_ci"]["p5"]
    t20_p5 = q2_summary["top20_diff_bootstrap_ci"]["p5"]
    gate2 = bool(ic_p5 > 0.0 and t20_p5 > 0.0)

    d_turn_main = float(main_q["turnover_2way_annual"] - main_a["turnover_2way_annual"])
    d_turn_ext = float(ext_q["turnover_2way_annual"] - ext_a["turnover_2way_annual"])
    gate3 = bool(d_turn_main <= 1.0 and d_turn_ext <= 1.0)

    gates = {
        "gate1_return_or_mdd": gate1,
        "gate2_q2_decay_repair_significant": gate2,
        "gate3_turnover_increase_le_1x": gate3,
    }
    adopted = all(gates.values())
    return {
        "gates": gates,
        "main_detail": main_check,
        "extended_detail": ext_check,
        "turnover_delta": {"main": d_turn_main, "extended": d_turn_ext},
        "adopted": adopted,
        "decision": "ADOPT_A20_Q" if adopted else "KEEP_A20",
    }


def run() -> dict:
    """计算全部评估产物、20 日块自举区间、预登记裁决与 verification.json。"""
    freeze()
    _, q2_summary = compute_q2_uplift()

    dir_a = original.baseline("rolling")
    dir_q = OUT / "accounts/rolling_q"
    nav_a = pd.read_parquet(dir_a / "daily_nav.parquet")
    nav_q = pd.read_parquet(dir_q / "daily_nav.parquet")
    np.testing.assert_array_equal(nav_a["trade_date"], nav_q["trade_date"])

    left_all = str(nav_a["trade_date"].iat[0])
    right_ext = str(nav_a["trade_date"].iat[-1])
    right_main = "20251212"

    rows = [
        _slice_metrics(nav_a, dir_a, "main", "A2.0", left_all, right_main),
        _slice_metrics(nav_q, dir_q, "main", "A2.0-Q", left_all, right_main),
        _slice_metrics(nav_a, dir_a, "extended", "A2.0", left_all, right_ext),
        _slice_metrics(nav_q, dir_q, "extended", "A2.0-Q", left_all, right_ext),
    ]
    rows.extend(_calendar_year_slices(nav_a, nav_q, dir_a, dir_q))

    # 2026 年度专项三账
    for arm_label, folder in (
        ("2026_yearend_fixed", YEAREND_FIXED_2026),
        ("2026_original_wf", EIGHT_WF_2026),
        ("2026_quarterly_q", OUT / "accounts/year2026_q"),
    ):
        nav_26 = pd.read_parquet(folder / "daily_nav.parquet")
        rows.append(
            _slice_metrics(
                nav_26, folder, "year2026_special", arm_label, "20251231", "20261029"
            )
        )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT / "window_metrics.csv", index=False, encoding="utf-8-sig")

    ci_main = paired_block_bootstrap(
        nav_a.loc[nav_a["trade_date"].between(left_all, right_main)],
        nav_q.loc[nav_q["trade_date"].between(left_all, right_main)],
        block_days=BLOCK_DAYS,
        repeats=BOOTSTRAP_REPEATS,
        seed=BOOTSTRAP_SEED,
    )
    ci_ext = paired_block_bootstrap(
        nav_a, nav_q, block_days=BLOCK_DAYS, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED
    )
    boot_obj = {
        "block_days": BLOCK_DAYS,
        "repeats": BOOTSTRAP_REPEATS,
        "seed": BOOTSTRAP_SEED,
        "main": ci_main,
        "extended": ci_ext,
        "q2_uplift": q2_summary,
    }
    save_json(OUT / "paired_bootstrap_ci.json", boot_obj)

    by_key = {(r["window"], r["arm"]): r for r in rows}
    ruling = decide_e2(
        by_key[("main", "A2.0")],
        by_key[("main", "A2.0-Q")],
        by_key[("extended", "A2.0")],
        by_key[("extended", "A2.0-Q")],
        q2_summary,
    )
    verdict = {
        "freeze_sha256": sha(OUT / "freeze.json"),
        "schedule_sha256": sha(OUT / "quarterly_schedule.json"),
        "q2_uplift_summary": q2_summary,
        "bootstrap": {"main": ci_main, "extended": ci_ext},
        "natural_helper_check": float(natural(1.0, 2.0, "20200101", "20210101")),
        **ruling,
    }
    save_json(OUT / "verdict.json", verdict)

    acc_info = read_json(OUT / "accounts.json")
    verification = {
        "freeze_sha256": sha(OUT / "freeze.json"),
        "schedule_sha256": sha(OUT / "quarterly_schedule.json"),
        "matrix_equiv_sha256": sha(OUT / "matrix_equivalence_check.json"),
        "training_sha256": sha(OUT / "training.json"),
        "scores_sha256": sha(OUT / "scores.json"),
        "accounts_sha256": sha(OUT / "accounts.json"),
        "window_metrics_sha256": sha(OUT / "window_metrics.csv"),
        "q2_uplift_sha256": sha(OUT / "q2_ic_and_top20_uplift.csv"),
        "paired_bootstrap_ci_sha256": sha(OUT / "paired_bootstrap_ci.json"),
        "verdict_sha256": sha(OUT / "verdict.json"),
        "rolling_q_accounting_valid": bool(acc_info["rolling_q"]["accounting_valid"]),
        "year2026_q_accounting_valid": bool(acc_info["year2026_q"]["accounting_valid"]),
        "decision": verdict["decision"],
    }
    save_json(OUT / "verification.json", verification)
    print(f"E2 评估与裁决封存完成：{verdict['decision']}（gates={verdict['gates']}）", flush=True)
    return verdict


if __name__ == "__main__":
    run()
