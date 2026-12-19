"""A2.0 头部排序损耗、三种子分歧与换模老化离线诊断工具（D1，证据等级 H）。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BUY_COST = 0.0001954 + 0.0005
SELL_COST = 0.0001954 + 0.0005 + 0.0005
COST_FACTOR = (1.0 - SELL_COST) / (1.0 + BUY_COST)
MAX_EXIT_DELAY = 5
BOOTSTRAP_B = 2000
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_SEED = 42

ROOT = Path(__file__).resolve().parents[2]
CLOCK_DIR = ROOT / "data/reports/v2_a_industry_macd_clock_20261207"
ACTUAL_BUYS_PATH = ROOT / "data/reports/v2_a25_confirmed_finance_20261208/actual_buys.parquet"
DAILY_DIR = ROOT / "data/clean/daily"
CAL_PATH = ROOT / "data/clean/trade_cal.parquet"
OUT_DIR = ROOT / "data/reports/v2_a20_diag_d1_20261217"


@dataclass
class PriceGrid:
    """按交易日与股票编码对齐的紧凑价格与可交易状态矩阵。"""

    dates: list[str]
    date_to_idx: dict[str, int]
    code_to_idx: dict[str, int]
    open_adj: np.ndarray
    close_adj: np.ndarray
    suspended: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_seed_dispersion(df: pd.DataFrame) -> pd.Series:
    """计算当日合格池内三种子居中百分位秩的样本标准差（ddof=1）。"""
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index)
    pcts = [
        (df[col].rank(method="average").to_numpy(dtype=float) - 0.5) / n
        for col in ("seed_42", "seed_61", "seed_82")
    ]
    arr = np.vstack(pcts)
    return pd.Series(np.std(arr, axis=0, ddof=1), index=df.index)


def circular_block_bootstrap_ci(
    diffs: np.ndarray,
    block_size: int = BOOTSTRAP_BLOCK,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """20 交易日循环分块自举，返回均值与中央 90% 区间 [p5, p95]。"""
    vals = np.asarray(diffs, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": np.nan, "p5": np.nan, "p50": np.nan, "p95": np.nan}
    rng = np.random.default_rng(seed)
    b = max(1, min(block_size, n))
    n_blocks = int(np.ceil(n / b))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    means = vals[idx].mean(axis=1)
    p5, p50, p95 = np.percentile(means, [5, 50, 95])
    return {
        "n": int(n),
        "mean": float(vals.mean()),
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
    }


def resolve_exit_prices(
    grid: PriceGrid, base_idx: int, stock_idx: np.ndarray
) -> tuple[np.ndarray, int]:
    """从 base_idx 起最多顺延 MAX_EXIT_DELAY 日寻首个可卖开盘价，否则回退最近有效收盘价。"""
    n_days = len(grid.dates)
    out = np.full(len(stock_idx), np.nan, dtype=float)
    unresolved = np.ones(len(stock_idx), dtype=bool)
    for d in range(MAX_EXIT_DELAY + 1):
        t = base_idx + d
        if t >= n_days:
            break
        px = grid.open_adj[t, stock_idx]
        ok = (
            unresolved
            & np.isfinite(px)
            & (px > 0)
            & (grid.suspended[t, stock_idx] == 0)
            & (grid.limit_down[t, stock_idx] == 0)
        )
        out[ok] = px[ok]
        unresolved[ok] = False
        if not unresolved.any():
            return out, 0
    fallback_count = 0
    end_t = min(base_idx + MAX_EXIT_DELAY, n_days - 1)
    for pos in np.where(unresolved)[0]:
        s_i = stock_idx[pos]
        col = grid.close_adj[: end_t + 1, s_i]
        valid = np.where(np.isfinite(col) & (col > 0))[0]
        if len(valid) > 0:
            out[pos] = col[valid[-1]]
            fallback_count += 1
    return out, fallback_count


def compute_day_returns_and_state(
    grid: PriceGrid, t_idx: int, codes: np.ndarray
) -> tuple[dict[str, np.ndarray], int]:
    """计算单个信号日 T 的入场受阻、三段收益、20 日净收益及无前视短期状态变量。"""
    s_idx = np.array([grid.code_to_idx.get(c, -1) for c in codes], dtype=int)
    valid_s = s_idx >= 0
    safe_s = np.where(valid_s, s_idx, 0)
    b_idx = t_idx + 1
    buy_px = np.where(valid_s, grid.close_adj[b_idx, safe_s], np.nan)
    blocked = (
        (~valid_s)
        | (~np.isfinite(buy_px))
        | (buy_px <= 0)
        | (grid.suspended[b_idx, safe_s] != 0)
        | (grid.limit_up[b_idx, safe_s] != 0)
    )
    p6, _ = resolve_exit_prices(grid, b_idx + 5, safe_s)
    p11, _ = resolve_exit_prices(grid, b_idx + 10, safe_s)
    p21, fb20 = resolve_exit_prices(grid, b_idx + 20, safe_s)
    r_1_6 = np.where(blocked, 0.0, p6 / buy_px - 1.0)
    r_6_11 = np.where(blocked, 0.0, p11 / p6 - 1.0)
    r_11_21 = np.where(blocked, 0.0, p21 / p11 - 1.0)
    r_gross_20 = np.where(blocked, 0.0, p21 / buy_px - 1.0)
    r_net_20 = np.where(blocked, 0.0, COST_FACTOR * (1.0 + r_gross_20) - 1.0)

    c_t = np.where(valid_s, grid.close_adj[t_idx, safe_s], np.nan)
    c_t5 = np.where(valid_s & (t_idx >= 5), grid.close_adj[max(0, t_idx - 5), safe_s], np.nan)
    past_ret_5 = np.where(c_t5 > 0, c_t / c_t5 - 1.0, np.nan)
    if t_idx >= 19:
        win = grid.close_adj[t_idx - 19:t_idx + 1, safe_s]
        ma20 = np.where(np.all(np.isfinite(win) & (win > 0), axis=0), win.mean(axis=0), np.nan)
        ma20_dev = np.where(valid_s & (ma20 > 0), c_t / ma20 - 1.0, np.nan)
    else:
        ma20_dev = np.full(len(codes), np.nan, dtype=float)
    res = {
        "entry_blocked": blocked,
        "r_1_6": r_1_6,
        "r_6_11": r_6_11,
        "r_11_21": r_11_21,
        "r_gross_20": r_gross_20,
        "r_net_20": r_net_20,
        "past_ret_5": past_ret_5,
        "ma20_dev": ma20_dev,
    }
    return res, fb20


def load_verified_rolling_scores() -> tuple[pd.DataFrame, dict[str, Any]]:
    """加载并逐段核验 16 段 rolling full.parquet 的 SHA-256。"""
    inv_path = CLOCK_DIR / "input_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    frames = []
    manifest_segs = {}
    for seg_info in inv["segments"]:
        seg = seg_info["segment"]
        seg_dir = CLOCK_DIR / "scores/maintenance/rolling" / seg
        rec_path = seg_dir / "receipt.json"
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        full_path = seg_dir / "full.parquet"
        expected_sha = rec["files"]["full.parquet"]
        actual_sha = sha256_file(full_path)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 校验失败: {seg} expected={expected_sha} actual={actual_sha}")
        df = pd.read_parquet(full_path)
        df["segment"] = seg
        frames.append(df)
        manifest_segs[seg] = {
            "receipt_sha256": sha256_file(rec_path),
            "full_parquet_sha256": actual_sha,
            "unscorable_full_days": list(rec.get("unscorable_days", {}).get("full", {}).keys()),
            "rows": int(len(df)),
        }
    all_scores = pd.concat(frames, ignore_index=True)
    manifest = {
        "input_inventory_sha256": sha256_file(inv_path),
        "segments": manifest_segs,
    }
    return all_scores, manifest


def build_price_grid(min_date: str, max_date: str) -> PriceGrid:
    """按交易日历范围加载 clean/daily 必需列并构建紧凑矩阵。"""
    cal = pd.read_parquet(CAL_PATH)
    open_dates = sorted(cal.loc[cal["is_open"] == 1, "cal_date"].astype(str).unique().tolist())
    avail = {p.stem.replace("-", "") for p in DAILY_DIR.glob("*.parquet")}
    open_dates = [d for d in open_dates if d in avail]
    start_pos = max(0, open_dates.index(min_date) - 25)
    end_pos = open_dates.index(max_date)
    dates = open_dates[start_pos:end_pos + 1]
    cols = [
        "ts_code",
        "open_adj",
        "close_adj",
        "is_suspended",
        "is_limit_up",
        "is_limit_down",
    ]
    dfs = []
    for d in dates:
        p = DAILY_DIR / f"{d[:4]}-{d[4:6]}-{d[6:8]}.parquet"
        part = pd.read_parquet(p, columns=cols)
        part["trade_date"] = d
        dfs.append(part)
    panel = pd.concat(dfs, ignore_index=True)
    codes = sorted(panel["ts_code"].unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(dates)}
    code_to_idx = {c: i for i, c in enumerate(codes)}
    shape = (len(dates), len(codes))
    open_adj = np.full(shape, np.nan, dtype=float)
    close_adj = np.full(shape, np.nan, dtype=float)
    suspended = np.ones(shape, dtype=np.int8)
    limit_up = np.zeros(shape, dtype=np.int8)
    limit_down = np.zeros(shape, dtype=np.int8)
    r_idx = panel["trade_date"].map(date_to_idx).to_numpy(dtype=int)
    c_idx = panel["ts_code"].map(code_to_idx).to_numpy(dtype=int)
    open_adj[r_idx, c_idx] = panel["open_adj"].to_numpy(dtype=float)
    close_adj[r_idx, c_idx] = panel["close_adj"].to_numpy(dtype=float)
    suspended[r_idx, c_idx] = panel["is_suspended"].fillna(1).to_numpy(dtype=np.int8)
    limit_up[r_idx, c_idx] = panel["is_limit_up"].fillna(0).to_numpy(dtype=np.int8)
    limit_down[r_idx, c_idx] = panel["is_limit_down"].fillna(0).to_numpy(dtype=np.int8)
    return PriceGrid(
        dates,
        date_to_idx,
        code_to_idx,
        open_adj,
        close_adj,
        suspended,
        limit_up,
        limit_down,
    )


def analyze_d1a(df: pd.DataFrame, subset_name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """子项 D1-A：三种子预测分歧度检验与 Top-30 剔高分歧 10 只替换配对。"""
    rows = []
    tiers = [("Top 1..20", 1, 20), ("Rank 21..40", 21, 40), ("Top 1..60", 1, 60)]
    for tier_name, lo, hi in tiers:
        sub = df[(df["rank"] >= lo) & (df["rank"] <= hi)].copy()
        med = sub.groupby("trade_date")["seed_std"].transform("median")
        sub["grp"] = np.where(sub["seed_std"] <= med, "low_disp", "high_disp")
        daily = (
            sub.groupby(["trade_date", "grp"])
            .agg(
                r20=("r_net_20", "mean"),
                left_tail=("r_net_20", lambda s: float((s < -0.10).mean())),
                right_tail=("r_net_20", lambda s: float((s > 0.15).mean())),
                blocked=("entry_blocked", "mean"),
            )
            .unstack("grp")
        )
        diff_r20 = daily["r20"]["low_disp"] - daily["r20"]["high_disp"]
        ci = circular_block_bootstrap_ci(diff_r20.to_numpy())
        rows.append(
            {
                "subset": subset_name,
                "tier": tier_name,
                "n_days": ci["n"],
                "low_disp_r20": float(daily["r20"]["low_disp"].mean()),
                "high_disp_r20": float(daily["r20"]["high_disp"].mean()),
                "delta_r20_low_minus_high": ci["mean"],
                "ci_p5": ci["p5"],
                "ci_p95": ci["p95"],
                "low_left_tail_lt_m10": float(daily["left_tail"]["low_disp"].mean()),
                "high_left_tail_lt_m10": float(daily["left_tail"]["high_disp"].mean()),
                "low_right_tail_gt_p15": float(daily["right_tail"]["low_disp"].mean()),
                "high_right_tail_gt_p15": float(daily["right_tail"]["high_disp"].mean()),
                "entry_blocked_rate": float(sub["entry_blocked"].mean()),
            }
        )
    top30 = df[df["rank"] <= 30]
    pair_diffs = []
    for _, g in top30.groupby("trade_date", sort=True):
        base = g[g["rank"] <= 20]["r_net_20"].mean()
        keep_n = max(1, len(g) - 10)
        filt = g.nsmallest(keep_n, "seed_std")["r_net_20"].mean()
        pair_diffs.append(filt - base)
    return rows, circular_block_bootstrap_ci(np.array(pair_diffs, dtype=float))


def analyze_d1b(df: pd.DataFrame, subset_name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """子项 D1-B：三段无缝衔接收益拆解、短期状态分组与急跌过滤配对。"""
    rows = []
    buckets = [
        ("Top 1..20", df["rank"] <= 20),
        ("Rank 21..40", (df["rank"] >= 21) & (df["rank"] <= 40)),
        ("All Pool", np.ones(len(df), dtype=bool)),
    ]
    for label, mask in buckets:
        sub = df[mask]
        cols_b = ["r_1_6", "r_6_11", "r_11_21", "r_net_20", "entry_blocked"]
        d_agg = sub.groupby("trade_date")[cols_b].mean()
        rows.append(
            {
                "subset": subset_name,
                "group": label,
                "n_days": int(len(d_agg)),
                "r_1_6": float(d_agg["r_1_6"].mean()),
                "r_6_11": float(d_agg["r_6_11"].mean()),
                "r_11_21": float(d_agg["r_11_21"].mean()),
                "r_net_20": float(d_agg["r_net_20"].mean()),
                "entry_blocked_rate": float(d_agg["entry_blocked"].mean()),
            }
        )
    q30 = df.groupby("trade_date")["past_ret_5"].transform(lambda s: s.quantile(0.30))
    q70 = df.groupby("trade_date")["past_ret_5"].transform(lambda s: s.quantile(0.70))
    q20 = df.groupby("trade_date")["past_ret_5"].transform(lambda s: s.quantile(0.20))
    top20 = df[df["rank"] <= 20].copy()
    top20["ret5_bin"] = np.where(
        top20["past_ret_5"] <= q30.loc[top20.index],
        "Top20_ret5_bot30",
        np.where(
            top20["past_ret_5"] > q70.loc[top20.index],
            "Top20_ret5_top30",
            "Top20_ret5_mid40",
        ),
    )
    top20["ma20_bin"] = np.where(top20["ma20_dev"] < -0.05, "Top20_ma20_lt_m5", "Top20_ma20_ge_m5")
    for col in ("ret5_bin", "ma20_bin"):
        for g_name, g_df in top20.groupby(col):
            cols_b = ["r_1_6", "r_6_11", "r_11_21", "r_net_20", "entry_blocked"]
            d_agg = g_df.groupby("trade_date")[cols_b].mean()
            rows.append(
                {
                    "subset": subset_name,
                    "group": str(g_name),
                    "n_days": int(len(d_agg)),
                    "r_1_6": float(d_agg["r_1_6"].mean()),
                    "r_6_11": float(d_agg["r_6_11"].mean()),
                    "r_11_21": float(d_agg["r_11_21"].mean()),
                    "r_net_20": float(d_agg["r_net_20"].mean()),
                    "entry_blocked_rate": float(d_agg["entry_blocked"].mean()),
                }
            )
    top30 = df[df["rank"] <= 30].copy()
    top30["is_crash20"] = top30["past_ret_5"] <= q20.loc[top30.index]
    pair_diffs = []
    for _, g in top30.groupby("trade_date", sort=True):
        base = g[g["rank"] <= 20]["r_net_20"].mean()
        kept = g[~g["is_crash20"]].sort_values("rank").head(20)
        filt = kept["r_net_20"].mean() if len(kept) > 0 else base
        pair_diffs.append(filt - base)
    return rows, circular_block_bootstrap_ci(np.array(pair_diffs, dtype=float))


def analyze_d1c(df: pd.DataFrame) -> pd.DataFrame:
    """子项 D1-C：split00..split13 折内前半段 vs 后半段老化衰减及奇偶折控制。"""
    records = []
    for i in range(14):
        seg = f"split{i:02d}"
        sub = df[df["segment"] == seg]
        dates = sorted(sub["trade_date"].unique().tolist())
        if len(dates) < 2:
            continue
        half = len(dates) // 2
        halves = [("first_half", set(dates[:half])), ("second_half", set(dates[half:]))]
        row: dict[str, Any] = {
            "segment": seg,
            "parity": "odd" if i % 2 == 1 else "even",
            "n_days": len(dates),
        }
        for h_name, h_dates in halves:
            h_df = sub[sub["trade_date"].isin(h_dates)]
            ics, ex_pool, ex_21_40 = [], [], []
            for _, g in h_df.groupby("trade_date"):
                ics.append(g["score"].corr(g["r_net_20"], method="spearman"))
                t20 = g[g["rank"] <= 20]["r_net_20"].mean()
                r21_40 = g[(g["rank"] >= 21) & (g["rank"] <= 40)]["r_net_20"].mean()
                ex_pool.append(t20 - g["r_net_20"].mean())
                ex_21_40.append(t20 - r21_40)
            row[f"{h_name}_rank_ic"] = float(np.nanmean(ics))
            row[f"{h_name}_top20_minus_pool"] = float(np.nanmean(ex_pool))
            row[f"{h_name}_top20_minus_r21_40"] = float(np.nanmean(ex_21_40))
        row["delta_rank_ic"] = row["second_half_rank_ic"] - row["first_half_rank_ic"]
        row["delta_top20_minus_pool"] = (
            row["second_half_top20_minus_pool"] - row["first_half_top20_minus_pool"]
        )
        row["delta_top20_minus_r21_40"] = (
            row["second_half_top20_minus_r21_40"] - row["first_half_top20_minus_r21_40"]
        )
        records.append(row)
    return pd.DataFrame(records)


def run_diag_d1() -> None:
    """执行 Task 1 全流程并输出 5 个数据产物。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores, manifest = load_verified_rolling_scores()
    all_dates = sorted(scores["trade_date"].unique().tolist())
    max_avail = sorted(p.stem.replace("-", "") for p in DAILY_DIR.glob("*.parquet"))[-1]
    grid = build_price_grid(all_dates[0], max_avail)

    complete_frames = []
    right_censored_days = []
    total_exit_fallbacks = 0
    for d, g in scores.groupby("trade_date", sort=True):
        t_idx = grid.date_to_idx[d]
        if t_idx + 21 >= len(grid.dates):
            right_censored_days.append(d)
            continue
        g = g.copy()
        g["seed_std"] = compute_seed_dispersion(g)
        metrics, fb = compute_day_returns_and_state(grid, t_idx, g["ts_code"].to_numpy())
        total_exit_fallbacks += fb
        for k, v in metrics.items():
            g[k] = v
        complete_frames.append(g)
    panel = pd.concat(complete_frames, ignore_index=True)
    comp_dates = sorted(panel["trade_date"].unique().tolist())
    every10_dates = set(comp_dates[::10])
    ab = pd.read_parquet(ACTUAL_BUYS_PATH)
    mask_a20 = (ab["scope"] == "rolling") & (ab["arm"] == "A2.0")
    actual_sig_dates = set(ab.loc[mask_a20, "signal_date"].astype(str).unique())
    rebal_dates = sorted(actual_sig_dates.intersection(comp_dates))

    d1a_rows, d1b_rows = [], []
    boot_ci: dict[str, Any] = {}
    for s_name, s_df in [
        ("all_scored_days", panel),
        ("rebalance_actual_a20", panel[panel["trade_date"].isin(rebal_dates)]),
    ]:
        r_a, ci_a = analyze_d1a(s_df, s_name)
        r_b, ci_b = analyze_d1b(s_df, s_name)
        d1a_rows.extend(r_a)
        d1b_rows.extend(r_b)
        boot_ci[f"d1a_top30_drop10_disp_vs_top20__{s_name}"] = ci_a
        boot_ci[f"d1b_top30_drop_crash20_vs_top20__{s_name}"] = ci_b

    d1c_df = analyze_d1c(panel)
    pd.DataFrame(d1a_rows).to_csv(OUT_DIR / "d1a_dispersion_summary.csv", index=False)
    pd.DataFrame(d1b_rows).to_csv(OUT_DIR / "d1b_horizon_knife_summary.csv", index=False)
    d1c_df.to_csv(OUT_DIR / "d1c_staleness_by_split.csv", index=False)
    (OUT_DIR / "paired_bootstrap_ci.json").write_text(
        json.dumps(boot_ci, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest.update(
        {
            "total_scored_days": len(all_dates),
            "complete_20d_days": len(comp_dates),
            "right_censored_days": right_censored_days,
            "actual_a20_rebalance_days_in_complete": len(rebal_dates),
            "every_10_days_overlap_with_actual": len(every10_dates.intersection(rebal_dates)),
            "exit_20d_fallback_count": int(total_exit_fallbacks),
            "entry_blocked_rate_all": float(panel["entry_blocked"].mean()),
        }
    )
    (OUT_DIR / "verification_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Task 1 (D1) 诊断完成，产物已写入 {OUT_DIR}")


if __name__ == "__main__":
    run_diag_d1()
