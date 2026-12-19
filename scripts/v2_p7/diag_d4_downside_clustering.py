"""下行共振动态风险聚类与纯结构化分组替代可行性离线诊断工具（D4，证据等级 H）。"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

BUY_COST = 0.0001954 + 0.0005
SELL_COST = 0.0001954 + 0.0005 + 0.0005
COST_FACTOR = (1.0 - SELL_COST) / (1.0 + BUY_COST)
MAX_EXIT_DELAY = 5

WINDOW_DAYS = 120
MIN_DOWN_DAYS = 20
FALLBACK_DOWN_DAYS = 30
MIN_VALID_DAYS = 15
CLUSTER_K = 15
CLUSTER_K_ALT = 30
TOP_N = 20
CANDIDATE_N = 50
MAX_PER_CLUSTER = 3
TOP_K_LABEL = 120
GRID_STEP = 10

SPARSE_CLUSTER = "CLUSTER_SPARSE"
UNKNOWN_SW = "UNKNOWN"

BOOTSTRAP_B = 2000
BOOTSTRAP_BLOCK_DAILY = 20
BOOTSTRAP_BLOCK_GRID = 2
BOOTSTRAP_SEED = 42

ROOT = Path(__file__).resolve().parents[2]
CLOCK_DIR = ROOT / "data/reports/v2_a_industry_macd_clock_20261207"
ACTUAL_BUYS_PATH = ROOT / "data/reports/v2_a25_confirmed_finance_20261208/actual_buys.parquet"
SW_PIT_PATH = ROOT / "data/clean/sw_industry_pit.parquet"
DAILY_DIR = ROOT / "data/clean/daily"
CAL_PATH = ROOT / "data/clean/trade_cal.parquet"
OUT_DIR = ROOT / "data/reports/v2_a20_diag_d4_20261217"

KEY_CRASH_202401 = ("20240103", "20240117", "20240131")
KEY_LATE_2026_FIXED = ("20260930", "20261021")
KEY_LATE_2026_ROLLING = ("20260909", "20260923", "20261015")
DRAWDOWN_START = "20230501"
DRAWDOWN_END = "20240229"
STRONG_YEARS = ("2019", "2020", "2021", "2025")


@dataclass
class PriceGrid:
    """按交易日与股票编码对齐的紧凑价格、状态与日收益矩阵。"""

    dates: list[str]
    date_to_idx: dict[str, int]
    code_to_idx: dict[str, int]
    open_adj: np.ndarray
    close_adj: np.ndarray
    suspended: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    daily_ret: np.ndarray


@dataclass
class DayClusterResult:
    """单日事前下行共振聚类结果。"""

    down_labels_k15: dict[str, str]
    res_labels_k15: dict[str, str]
    res_labels_k30: dict[str, str]
    valid_code_to_pos: dict[str, int]
    corr_down: np.ndarray
    corr_res: np.ndarray
    n_down_days: int
    used_fallback_down_days: bool
    n_valid_stocks: int
    n_sparse_stocks: int


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_daily_returns(close_adj: np.ndarray, suspended: np.ndarray) -> np.ndarray:
    """相邻开市日均非停牌且收盘价有效时计算日收益，否则为 NaN。"""
    ret = np.full_like(close_adj, np.nan, dtype=np.float64)
    if close_adj.shape[0] <= 1:
        return ret
    prev_c = close_adj[:-1]
    curr_c = close_adj[1:]
    valid = (
        (suspended[:-1] == 0)
        & (suspended[1:] == 0)
        & np.isfinite(prev_c)
        & np.isfinite(curr_c)
        & (prev_c > 0.0)
        & (curr_c > 0.0)
    )
    safe_prev = np.where(valid, prev_c, 1.0)
    ret[1:] = np.where(valid, curr_c / safe_prev - 1.0, np.nan)
    return ret


def select_downside_days(
    ret_window: np.ndarray,
    min_down_days: int = MIN_DOWN_DAYS,
    fallback_days: int = FALLBACK_DOWN_DAYS,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """筛选历史窗内合格池等权平均收益 m_s < 0 的市场下跌日，不足时回退取最低日。"""
    finite_cnt = np.sum(np.isfinite(ret_window), axis=1)
    safe_sum = np.nansum(ret_window, axis=1)
    m_s = np.where(finite_cnt > 0, safe_sum / np.maximum(finite_cnt, 1), np.nan)
    down_mask = np.isfinite(m_s) & (m_s < 0.0)
    if int(down_mask.sum()) >= min_down_days:
        return down_mask, m_s, False
    valid_idx = np.where(np.isfinite(m_s))[0]
    order = valid_idx[np.argsort(m_s[valid_idx])]
    pick = order[: min(fallback_days, len(order))]
    fb_mask = np.zeros(len(m_s), dtype=bool)
    fb_mask[pick] = True
    return fb_mask, m_s, True


def compute_pairwise_corr(mat: np.ndarray, min_periods: int = MIN_VALID_DAYS) -> np.ndarray:
    """矩阵化计算成对 Pearson 相关矩阵，不足 min_periods 回退 0.0。"""
    n_cols = mat.shape[1]
    if n_cols == 0:
        return np.empty((0, 0), dtype=np.float64)
    if n_cols == 1:
        return np.ones((1, 1), dtype=np.float64)
    mask = np.isfinite(mat)
    col_cnt = np.maximum(mask.sum(axis=0, keepdims=True), 1)
    col_mean = np.where(mask, mat, 0.0).sum(axis=0, keepdims=True) / col_cnt
    centered = np.where(mask, mat - col_mean, 0.0)
    m_f = mask.astype(np.float64)
    cnt = m_f.T @ m_f
    sx = centered.T @ m_f
    sx2 = (centered * centered).T @ m_f
    sxy = centered.T @ centered
    num = cnt * sxy - sx * sx.T
    vx = cnt * sx2 - sx * sx
    denom = np.sqrt(np.maximum(vx * vx.T, 0.0))
    ok = (cnt >= min_periods) & (denom > 1e-12)
    safe_denom = np.where(ok, denom, 1.0)
    corr = np.where(ok, num / safe_denom, 0.0)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def compute_market_residual_returns(mat: np.ndarray, market_ret: np.ndarray) -> np.ndarray:
    """在下跌日上按各股票自身有效日对市场等权均值 m_s 做一元 OLS 残差剥离。"""
    m_col = market_ret[:, None]
    mask = np.isfinite(mat) & np.isfinite(m_col)
    cnt = mask.sum(axis=0)
    safe_cnt = np.maximum(cnt, 1).astype(np.float64)
    x_val = np.where(mask, m_col, 0.0)
    y_val = np.where(mask, mat, 0.0)
    x_bar = x_val.sum(axis=0) / safe_cnt
    y_bar = y_val.sum(axis=0) / safe_cnt
    dx = np.where(mask, m_col - x_bar[None, :], 0.0)
    dy = np.where(mask, mat - y_bar[None, :], 0.0)
    var_x = (dx * dx).sum(axis=0)
    cov_xy = (dx * dy).sum(axis=0)
    beta = np.where((cnt >= 2) & (var_x > 1e-12), cov_xy / np.where(var_x > 1e-12, var_x, 1.0), 0.0)
    alpha = y_bar - beta * x_bar
    res = mat - (alpha[None, :] + beta[None, :] * m_col)
    return np.where(mask, res, np.nan)


def hierarchical_cluster_from_corr(
    corr: np.ndarray, k_list: tuple[int, ...]
) -> dict[int, np.ndarray]:
    """基于相关矩阵执行平均连接层次聚类并切分为指定 K 组。"""
    n = corr.shape[0]
    if n == 0:
        return {k: np.empty(0, dtype=int) for k in k_list}
    if n == 1:
        return {k: np.ones(1, dtype=int) for k in k_list}
    dist = np.sqrt(np.maximum(0.0, (1.0 - corr) * 0.5))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    z_mat = linkage(condensed, method="average")
    return {k: fcluster(z_mat, t=min(k, n), criterion="maxclust") for k in k_list}


def cluster_universe_on_day(
    daily_ret: np.ndarray,
    t_idx: int,
    pool_stock_idx: np.ndarray,
    pool_codes: list[str],
    window_days: int = WINDOW_DAYS,
    min_valid_days: int = MIN_VALID_DAYS,
) -> DayClusterResult:
    """严格基于截至 T 收盘的过去 W 个交易日执行原始与残差下行共振聚类。"""
    start_idx = max(0, t_idx - window_days + 1)
    valid_mask_idx = pool_stock_idx >= 0
    safe_idx = np.where(valid_mask_idx, pool_stock_idx, 0)
    ret_win = daily_ret[start_idx: t_idx + 1, safe_idx].copy()
    if not valid_mask_idx.all():
        ret_win[:, ~valid_mask_idx] = np.nan

    down_mask, m_s, used_fb = select_downside_days(ret_win)
    down_ret = ret_win[down_mask, :]
    down_m = m_s[down_mask]

    valid_days_cnt = np.sum(np.isfinite(down_ret), axis=0)
    eligible = valid_days_cnt >= min_valid_days
    elig_pos = np.where(eligible)[0]
    elig_codes = [pool_codes[p] for p in elig_pos]

    down_k15 = {c: SPARSE_CLUSTER for c in pool_codes}
    res_k15 = {c: SPARSE_CLUSTER for c in pool_codes}
    res_k30 = {c: SPARSE_CLUSTER for c in pool_codes}

    if len(elig_pos) > 0:
        sub_ret = down_ret[:, elig_pos]
        corr_down = compute_pairwise_corr(sub_ret, min_periods=min_valid_days)
        res_ret = compute_market_residual_returns(sub_ret, down_m)
        corr_res = compute_pairwise_corr(res_ret, min_periods=min_valid_days)
        lbl_down = hierarchical_cluster_from_corr(corr_down, (CLUSTER_K,))[CLUSTER_K]
        lbl_res = hierarchical_cluster_from_corr(corr_res, (CLUSTER_K, CLUSTER_K_ALT))
        for i, code in enumerate(elig_codes):
            down_k15[code] = f"D{int(lbl_down[i]):02d}"
            res_k15[code] = f"R{int(lbl_res[CLUSTER_K][i]):02d}"
            res_k30[code] = f"R{int(lbl_res[CLUSTER_K_ALT][i]):02d}"
    else:
        corr_down = np.empty((0, 0), dtype=np.float64)
        corr_res = np.empty((0, 0), dtype=np.float64)

    return DayClusterResult(
        down_labels_k15=down_k15,
        res_labels_k15=res_k15,
        res_labels_k30=res_k30,
        valid_code_to_pos={c: i for i, c in enumerate(elig_codes)},
        corr_down=corr_down,
        corr_res=corr_res,
        n_down_days=int(down_mask.sum()),
        used_fallback_down_days=used_fb,
        n_valid_stocks=len(elig_pos),
        n_sparse_stocks=len(pool_codes) - len(elig_pos),
    )


def compute_enb_metrics(
    weights_by_code: dict[str, float],
    group_by_code: dict[str, str],
    default_group: str = SPARSE_CLUSTER,
) -> dict[str, Any]:
    """计算有效独立组数 ENB = 1 / sum(w_g^2)、最大单组权重与覆盖组数。"""
    total_w = sum(w for w in weights_by_code.values() if np.isfinite(w) and w > 0.0)
    if total_w <= 0.0:
        return {"enb": np.nan, "max_weight": np.nan, "n_groups": 0, "top_group": ""}
    grp_w: dict[str, float] = {}
    for code, w in weights_by_code.items():
        if not np.isfinite(w) or w <= 0.0:
            continue
        g = group_by_code.get(code, default_group)
        grp_w[g] = grp_w.get(g, 0.0) + w / total_w
    hhi = sum(w * w for w in grp_w.values())
    top_group, max_w = max(grp_w.items(), key=lambda kv: kv[1])
    return {
        "enb": float(1.0 / hhi) if hhi > 0.0 else np.nan,
        "max_weight": float(max_w),
        "n_groups": len(grp_w),
        "top_group": str(top_group),
    }


def compute_mean_pairwise_corr(
    codes: list[str],
    cluster_res: DayClusterResult,
    use_residual: bool = False,
) -> tuple[float, int]:
    """计算给定股票列表内部所有有效配对的事前下行平均相关系数。"""
    positions = [
        cluster_res.valid_code_to_pos[c]
        for c in codes
        if c in cluster_res.valid_code_to_pos
    ]
    m = len(positions)
    if m < 2:
        return np.nan, 0
    mat = cluster_res.corr_res if use_residual else cluster_res.corr_down
    sub = mat[np.ix_(positions, positions)]
    triu_i, triu_j = np.triu_indices(m, k=1)
    vals = sub[triu_i, triu_j]
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return np.nan, 0
    return float(finite.mean()), int(len(finite))


def select_cluster_capped_basket(
    ranked_codes: list[str],
    cluster_map: dict[str, str],
    top_n: int = TOP_N,
    candidate_n: int = CANDIDATE_N,
    max_per_cluster: int = MAX_PER_CLUSTER,
) -> tuple[list[str], int, float]:
    """在 Top-candidate_n 内按 rank 顺延选股，单动态簇限额 max_per_cluster，不足留现金。"""
    selected: list[str] = []
    counts: dict[str, int] = {}
    skipped = 0
    for code in ranked_codes[:candidate_n]:
        grp = cluster_map.get(code, SPARSE_CLUSTER)
        if counts.get(grp, 0) >= max_per_cluster:
            skipped += 1
            continue
        selected.append(code)
        counts[grp] = counts.get(grp, 0) + 1
        if len(selected) >= top_n:
            break
    cash_ratio = max(0.0, float(top_n - len(selected)) / float(top_n))
    return selected, skipped, cash_ratio


def resolve_exit_prices(
    grid: PriceGrid, base_idx: int, stock_idx: np.ndarray
) -> tuple[np.ndarray, int]:
    """从 base_idx 起最多顺延 MAX_EXIT_DELAY 日寻首个可卖开盘价，否则回退最近有效收盘价。"""
    n_days = len(grid.dates)
    out = np.full(len(stock_idx), np.nan, dtype=np.float64)
    unresolved = np.ones(len(stock_idx), dtype=bool)
    for delay in range(MAX_EXIT_DELAY + 1):
        t = base_idx + delay
        if t >= n_days:
            break
        px = grid.open_adj[t, stock_idx]
        ok = (
            unresolved
            & np.isfinite(px)
            & (px > 0.0)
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
        valid = np.where(np.isfinite(col) & (col > 0.0))[0]
        if len(valid) > 0:
            out[pos] = col[valid[-1]]
            fallback_count += 1
    return out, fallback_count


def evaluate_stocks_net_return_20d(
    grid: PriceGrid, t_idx: int, codes: list[str]
) -> tuple[dict[str, float], dict[str, bool], int]:
    """计算信号日 T 给定股票的 20 日费后净收益（T+1 收盘买，T+21 开盘卖，受阻留现 0.0）。"""
    if not codes:
        return {}, {}, 0
    s_idx = np.array([grid.code_to_idx.get(c, -1) for c in codes], dtype=int)
    valid_s = s_idx >= 0
    safe_s = np.where(valid_s, s_idx, 0)
    b_idx = t_idx + 1
    buy_px = np.where(valid_s, grid.close_adj[b_idx, safe_s], np.nan)
    blocked = (
        (~valid_s)
        | (~np.isfinite(buy_px))
        | (buy_px <= 0.0)
        | (grid.suspended[b_idx, safe_s] != 0)
        | (grid.limit_up[b_idx, safe_s] != 0)
    )
    sell_px, fb_cnt = resolve_exit_prices(grid, b_idx + 20, safe_s)
    no_sell = (~np.isfinite(sell_px)) | (sell_px <= 0.0)
    safe_buy = np.where(blocked | no_sell, 1.0, buy_px)
    gross = np.where(blocked | no_sell, 0.0, sell_px / safe_buy - 1.0)
    net = np.where(blocked | no_sell, 0.0, COST_FACTOR * (1.0 + gross) - 1.0)
    ret_map = {c: float(net[i]) for i, c in enumerate(codes)}
    blk_map = {c: bool(blocked[i]) for i, c in enumerate(codes)}
    return ret_map, blk_map, fb_cnt


def compute_basket_attribution(
    base_codes: list[str],
    cap_codes: list[str],
    ret_map: dict[str, float],
    top_n: int = TOP_N,
) -> dict[str, float]:
    """计算限额篮子相对基线的总收益差，并拆分为纯选股替换效应与未选满留现效应。"""
    r_base = sum(ret_map.get(c, 0.0) for c in base_codes) / float(top_n)
    m = len(cap_codes)
    r_cap = sum(ret_map.get(c, 0.0) for c in cap_codes) / float(top_n)
    r_cap_full = sum(ret_map.get(c, 0.0) for c in cap_codes) / float(m) if m > 0 else 0.0
    return {
        "r_base": float(r_base),
        "r_cap": float(r_cap),
        "r_cap_full": float(r_cap_full),
        "diff_total": float(r_cap - r_base),
        "diff_selection": float(r_cap_full - r_base),
        "diff_cash_drag": float(r_cap - r_cap_full),
    }


def compute_label_neutralization_metrics(
    raw_ret: pd.Series,
    sw_groups: pd.Series,
    clust_groups: pd.Series,
    top_k: int = TOP_K_LABEL,
) -> dict[str, float]:
    """评估申万一级行业去均值标签与动态簇去均值标签的截面等价性。"""
    df = pd.DataFrame({"ret": raw_ret, "sw": sw_groups, "cl": clust_groups}).dropna(subset=["ret"])
    n = len(df)
    if n < 10:
        return {
            "n_valid": n,
            "spearman_r": np.nan,
            "sign_agree": np.nan,
            "top120_overlap": np.nan,
        }
    y_sw = df["ret"] - df.groupby("sw")["ret"].transform("mean")
    y_cl = df["ret"] - df.groupby("cl")["ret"].transform("mean")
    rho = float(spearmanr(y_sw.to_numpy(), y_cl.to_numpy()).statistic)
    sign_agree = float(np.mean(np.sign(y_sw.to_numpy()) == np.sign(y_cl.to_numpy())))
    k = min(top_k, n)
    top_sw = set(y_sw.nlargest(k).index)
    top_cl = set(y_cl.nlargest(k).index)
    overlap = float(len(top_sw & top_cl)) / float(k)
    return {
        "n_valid": int(n),
        "spearman_r": rho,
        "sign_agree": sign_agree,
        "top120_overlap": overlap,
    }


def circular_block_bootstrap_ci(
    diffs: np.ndarray,
    block_size: int = BOOTSTRAP_BLOCK_DAILY,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """循环分块自举，返回样本均值与中央 90% 区间 [p5, p95]。"""
    vals = np.asarray(diffs, dtype=np.float64)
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
            raise ValueError(
                f"SHA-256 校验失败: {seg} expected={expected_sha} actual={actual_sha}"
            )
        df = pd.read_parquet(full_path, columns=["trade_date", "ts_code", "score", "rank"])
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


def build_price_grid(min_eval_date: str, max_eval_date: str) -> PriceGrid:
    """按交易日历加载含 120+ 日预热窗与完整尾部的 clean/daily 矩阵。"""
    cal = pd.read_parquet(CAL_PATH)
    open_dates = sorted(cal.loc[cal["is_open"] == 1, "cal_date"].astype(str).unique().tolist())
    avail = {p.stem.replace("-", "") for p in DAILY_DIR.glob("*.parquet")}
    open_dates = [d for d in open_dates if d in avail]
    start_pos = max(0, open_dates.index(min_eval_date) - (WINDOW_DAYS + 5))
    end_pos = len(open_dates) - 1
    if max_eval_date in open_dates:
        end_pos = max(open_dates.index(max_eval_date), end_pos)
    dates = open_dates[start_pos: end_pos + 1]
    cols = ["ts_code", "open_adj", "close_adj", "is_suspended", "is_limit_up", "is_limit_down"]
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
    open_adj = np.full(shape, np.nan, dtype=np.float64)
    close_adj = np.full(shape, np.nan, dtype=np.float64)
    suspended = np.ones(shape, dtype=np.int8)
    limit_up = np.zeros(shape, dtype=np.int8)
    limit_down = np.zeros(shape, dtype=np.int8)
    r_idx = panel["trade_date"].map(date_to_idx).to_numpy(dtype=int)
    c_idx = panel["ts_code"].map(code_to_idx).to_numpy(dtype=int)
    open_adj[r_idx, c_idx] = panel["open_adj"].to_numpy(dtype=np.float64)
    close_adj[r_idx, c_idx] = panel["close_adj"].to_numpy(dtype=np.float64)
    suspended[r_idx, c_idx] = panel["is_suspended"].fillna(1).to_numpy(dtype=np.int8)
    limit_up[r_idx, c_idx] = panel["is_limit_up"].fillna(0).to_numpy(dtype=np.int8)
    limit_down[r_idx, c_idx] = panel["is_limit_down"].fillna(0).to_numpy(dtype=np.int8)
    daily_ret = compute_daily_returns(close_adj, suspended)
    return PriceGrid(
        dates=dates,
        date_to_idx=date_to_idx,
        code_to_idx=code_to_idx,
        open_adj=open_adj,
        close_adj=close_adj,
        suspended=suspended,
        limit_up=limit_up,
        limit_down=limit_down,
        daily_ret=daily_ret,
    )


def load_sw_pit_table() -> pd.DataFrame:
    """加载只读申万 PIT 区间表并标准化日期字符串。"""
    sw = pd.read_parquet(SW_PIT_PATH, columns=["ts_code", "in_date", "out_date", "l1_code"])
    sw = sw.copy()
    sw["in_date"] = sw["in_date"].astype(str)
    sw["out_date_fill"] = sw["out_date"].fillna("99991231").astype(str)
    sw["l1_code"] = sw["l1_code"].fillna(UNKNOWN_SW).astype(str)
    return sw.sort_values(["ts_code", "in_date"]).reset_index(drop=True)


def get_sw_l1_on_date(sw_df: pd.DataFrame, trade_date: str) -> dict[str, str]:
    """按 in_date <= trade_date < out_date 匹配当日申万一级行业编码。"""
    active = sw_df[(sw_df["in_date"] <= trade_date) & (trade_date < sw_df["out_date_fill"])]
    if active.empty:
        return {}
    dedup = active.drop_duplicates(subset=["ts_code"], keep="last")
    return dict(zip(dedup["ts_code"], dedup["l1_code"]))


def build_enb_record(
    trade_date: str,
    book_type: str,
    scope: str,
    weights_by_code: dict[str, float],
    sw_map: dict[str, str],
    cluster_res: DayClusterResult,
    pool_set: set[str],
) -> dict[str, Any]:
    """构建单日单账本的三种分组 ENB 与平均成对下行相关记录。"""
    codes = list(weights_by_code.keys())
    sw_m = compute_enb_metrics(weights_by_code, sw_map, default_group=UNKNOWN_SW)
    dn_m = compute_enb_metrics(weights_by_code, cluster_res.down_labels_k15)
    rs_m = compute_enb_metrics(weights_by_code, cluster_res.res_labels_k15)
    rho_dn, pairs_dn = compute_mean_pairwise_corr(codes, cluster_res, use_residual=False)
    rho_rs, _ = compute_mean_pairwise_corr(codes, cluster_res, use_residual=True)
    out_of_pool = sum(1 for c in codes if c not in pool_set)
    return {
        "trade_date": trade_date,
        "year": trade_date[:4],
        "book_type": book_type,
        "scope": scope,
        "n_stocks": len(codes),
        "out_of_pool_count": out_of_pool,
        "n_down_days": cluster_res.n_down_days,
        "used_fallback_down_days": cluster_res.used_fallback_down_days,
        "sw_enb": sw_m["enb"],
        "sw_max_weight": sw_m["max_weight"],
        "sw_n_groups": sw_m["n_groups"],
        "down_enb": dn_m["enb"],
        "down_max_weight": dn_m["max_weight"],
        "down_n_groups": dn_m["n_groups"],
        "res_enb": rs_m["enb"],
        "res_max_weight": rs_m["max_weight"],
        "res_n_groups": rs_m["n_groups"],
        "mean_pairwise_corr_down": rho_dn,
        "mean_pairwise_corr_res": rho_rs,
        "valid_corr_pairs": pairs_dn,
    }


def summarize_crowding_periods(enb_df: pd.DataFrame) -> pd.DataFrame:
    """汇总 2024.01 崩盘、2026 年末、回撤窗、强势牛市年与全期常态的拥挤度指标。"""
    roll_ew = enb_df[enb_df["book_type"] == "rolling_top20_ew"]
    roll_act = enb_df[enb_df["book_type"] == "rolling_actual_amt"]
    fix_act = enb_df[enb_df["book_type"] == "fixed_actual_amt"]
    slices: list[tuple[str, pd.DataFrame]] = [
        ("all_sampled_top20_ew", roll_ew),
        ("all_rolling_actual_amt", roll_act),
        ("crash_202401_top20_ew", roll_ew[roll_ew["trade_date"].isin(KEY_CRASH_202401)]),
        ("crash_202401_actual_amt", roll_act[roll_act["trade_date"].isin(KEY_CRASH_202401)]),
        ("late_2026_fixed_actual_amt", fix_act[fix_act["trade_date"].isin(KEY_LATE_2026_FIXED)]),
        ("late_2026_fixed_top20_ew", roll_ew[roll_ew["trade_date"].isin(KEY_LATE_2026_FIXED)]),
        (
            "late_2026_rolling_actual_amt",
            roll_act[roll_act["trade_date"].isin(KEY_LATE_2026_ROLLING)],
        ),
        (
            "drawdown_202305_202402_top20_ew",
            roll_ew[
                (roll_ew["trade_date"] >= DRAWDOWN_START)
                & (roll_ew["trade_date"] <= DRAWDOWN_END)
            ],
        ),
        (
            "drawdown_202305_202402_actual_amt",
            roll_act[
                (roll_act["trade_date"] >= DRAWDOWN_START)
                & (roll_act["trade_date"] <= DRAWDOWN_END)
            ],
        ),
        ("strong_years_all_top20_ew", roll_ew[roll_ew["year"].isin(STRONG_YEARS)]),
        ("strong_years_all_actual_amt", roll_act[roll_act["year"].isin(STRONG_YEARS)]),
    ]
    for yr in STRONG_YEARS:
        slices.append((f"year_{yr}_top20_ew", roll_ew[roll_ew["year"] == yr]))
        slices.append((f"year_{yr}_actual_amt", roll_act[roll_act["year"] == yr]))

    rows = []
    metric_cols = [
        "sw_enb",
        "sw_max_weight",
        "down_enb",
        "down_max_weight",
        "res_enb",
        "res_max_weight",
        "mean_pairwise_corr_down",
        "mean_pairwise_corr_res",
    ]
    for label, sub in slices:
        rec: dict[str, Any] = {"period": label, "n_signals": int(len(sub))}
        for col in metric_cols:
            rec[f"{col}_mean"] = float(sub[col].mean()) if len(sub) > 0 else np.nan
            rec[f"{col}_median"] = float(sub[col].median()) if len(sub) > 0 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_paired_bootstrap(paired_df: pd.DataFrame) -> dict[str, Any]:
    """汇总诊断二的全期、回撤窗与强势年配对收益差、归因及块自举 90% 区间。"""
    mature = paired_df[~paired_df["right_censored"]].copy()
    grid_m = mature[mature["is_grid_day"]].copy()

    def _agg_slice(sub: pd.DataFrame, prefix: str, block_size: int) -> dict[str, Any]:
        if sub.empty:
            return {"n_days": 0}
        diff_tot = sub[f"{prefix}_diff_total"].to_numpy(dtype=np.float64)
        diff_sel = sub[f"{prefix}_diff_selection"].to_numpy(dtype=np.float64)
        diff_cash = sub[f"{prefix}_diff_cash_drag"].to_numpy(dtype=np.float64)
        r_base = sub["r_base"].to_numpy(dtype=np.float64)
        r_cap = sub[f"{prefix}_r_cap"].to_numpy(dtype=np.float64)
        return {
            "n_days": int(len(sub)),
            "mean_r_base": float(r_base.mean()),
            "mean_r_cap": float(r_cap.mean()),
            "mean_diff_total": float(diff_tot.mean()),
            "mean_diff_selection": float(diff_sel.mean()),
            "mean_diff_cash_drag": float(diff_cash.mean()),
            "sum_diff_total": float(diff_tot.sum()),
            "cum_r_base": float(np.prod(1.0 + r_base) - 1.0),
            "cum_r_cap": float(np.prod(1.0 + r_cap) - 1.0),
            "mean_cash_ratio": float(sub[f"{prefix}_cash_ratio"].mean()),
            "pct_days_with_cash": float((sub[f"{prefix}_cash_ratio"] > 0.0).mean()),
            "mean_skipped": float(sub[f"{prefix}_skipped"].mean()),
            "bootstrap_90ci": circular_block_bootstrap_ci(
                diff_tot, block_size=block_size, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED
            ),
            "selection_bootstrap_90ci": circular_block_bootstrap_ci(
                diff_sel, block_size=block_size, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED
            ),
        }

    out: dict[str, Any] = {}
    for variant in ("down_cap3", "res_cap3"):
        dd_grid = grid_m[
            (grid_m["trade_date"] >= DRAWDOWN_START) & (grid_m["trade_date"] <= DRAWDOWN_END)
        ]
        dd_all = mature[
            (mature["trade_date"] >= DRAWDOWN_START) & (mature["trade_date"] <= DRAWDOWN_END)
        ]
        st_grid = grid_m[grid_m["year"].isin(STRONG_YEARS)]
        st_all = mature[mature["year"].isin(STRONG_YEARS)]
        by_strong_year_grid = {
            yr: _agg_slice(grid_m[grid_m["year"] == yr], variant, BOOTSTRAP_BLOCK_GRID)
            for yr in STRONG_YEARS
        }
        by_strong_year_all = {
            yr: _agg_slice(mature[mature["year"] == yr], variant, BOOTSTRAP_BLOCK_DAILY)
            for yr in STRONG_YEARS
        }
        out[variant] = {
            "grid_all": _agg_slice(grid_m, variant, BOOTSTRAP_BLOCK_GRID),
            "daily_all": _agg_slice(mature, variant, BOOTSTRAP_BLOCK_DAILY),
            "grid_drawdown_202305_202402": _agg_slice(dd_grid, variant, BOOTSTRAP_BLOCK_GRID),
            "daily_drawdown_202305_202402": _agg_slice(dd_all, variant, BOOTSTRAP_BLOCK_DAILY),
            "grid_strong_years_combined": _agg_slice(st_grid, variant, BOOTSTRAP_BLOCK_GRID),
            "daily_strong_years_combined": _agg_slice(st_all, variant, BOOTSTRAP_BLOCK_DAILY),
            "grid_strong_years_by_year": by_strong_year_grid,
            "daily_strong_years_by_year": by_strong_year_all,
        }
    return out


def prepare_actual_buys_index() -> tuple[dict[tuple[str, str], dict[str, float]], set[str]]:
    """从 actual_buys.parquet 提取 A2.0 连续主账与固定账的每日买入金额字典。"""
    ab = pd.read_parquet(ACTUAL_BUYS_PATH)
    a20 = ab[ab["arm"] == "A2.0"].copy()
    a20["signal_date"] = a20["signal_date"].astype(str)
    a20["scope"] = a20["scope"].astype(str)
    grouped = a20.groupby(["scope", "signal_date", "stock"], as_index=False)["amount"].sum()
    buy_map: dict[tuple[str, str], dict[str, float]] = {}
    sig_dates: set[str] = set()
    for (scope, sd), sub in grouped.groupby(["scope", "signal_date"]):
        buy_map[(str(scope), str(sd))] = dict(zip(sub["stock"], sub["amount"].astype(float)))
        sig_dates.add(str(sd))
    return buy_map, sig_dates


def compute_grid_label_row(
    trade_date: str,
    grid: PriceGrid,
    t_idx: int,
    pool_codes: list[str],
    sw_map: dict[str, str],
    cluster_res: DayClusterResult,
) -> dict[str, Any]:
    """计算单个成熟网格日的未来 20 日收益及申万 vs 残差动态簇去均值标签等价性。"""
    b_idx = t_idx + 1
    e_idx = t_idx + 21
    s_idx = np.array([grid.code_to_idx.get(c, -1) for c in pool_codes], dtype=int)
    valid_s = s_idx >= 0
    safe_s = np.where(valid_s, s_idx, 0)
    buy_px = np.where(valid_s, grid.close_adj[b_idx, safe_s], np.nan)
    sell_px = np.where(valid_s, grid.open_adj[e_idx, safe_s], np.nan)
    ok = valid_s & np.isfinite(buy_px) & (buy_px > 0.0) & np.isfinite(sell_px) & (sell_px > 0.0)
    raw_ret = pd.Series(
        np.where(ok, sell_px / np.where(ok, buy_px, 1.0) - 1.0, np.nan),
        index=pool_codes,
    )
    sw_s = pd.Series([sw_map.get(c, UNKNOWN_SW) for c in pool_codes], index=pool_codes)
    r15_s = pd.Series([cluster_res.res_labels_k15[c] for c in pool_codes], index=pool_codes)
    r30_s = pd.Series([cluster_res.res_labels_k30[c] for c in pool_codes], index=pool_codes)
    d15_s = pd.Series([cluster_res.down_labels_k15[c] for c in pool_codes], index=pool_codes)
    m_r15 = compute_label_neutralization_metrics(raw_ret, sw_s, r15_s, top_k=TOP_K_LABEL)
    m_r30 = compute_label_neutralization_metrics(raw_ret, sw_s, r30_s, top_k=TOP_K_LABEL)
    m_d15 = compute_label_neutralization_metrics(raw_ret, sw_s, d15_s, top_k=TOP_K_LABEL)
    return {
        "trade_date": trade_date,
        "year": trade_date[:4],
        "n_pool": len(pool_codes),
        "n_valid_ret": m_r15["n_valid"],
        "sw_n_groups": int(sw_s.nunique()),
        "sw_unknown_ratio": float((sw_s == UNKNOWN_SW).mean()),
        "cluster_sparse_ratio": float(cluster_res.n_sparse_stocks / max(len(pool_codes), 1)),
        "res_k15_spearman": m_r15["spearman_r"],
        "res_k15_sign_agree": m_r15["sign_agree"],
        "res_k15_top120_overlap": m_r15["top120_overlap"],
        "res_k30_spearman": m_r30["spearman_r"],
        "res_k30_sign_agree": m_r30["sign_agree"],
        "res_k30_top120_overlap": m_r30["top120_overlap"],
        "down_k15_spearman": m_d15["spearman_r"],
        "down_k15_sign_agree": m_d15["sign_agree"],
        "down_k15_top120_overlap": m_d15["top120_overlap"],
    }


def evaluate_day_paired_caps(
    trade_date: str,
    is_grid_day: bool,
    grid: PriceGrid,
    t_idx: int,
    ranked_codes: list[str],
    cluster_res: DayClusterResult,
) -> tuple[dict[str, Any], int]:
    """对单日计算基线 Top-20 与两套 max_per_cluster=3 篮子的配对费后收益与归因。"""
    n_days = len(grid.dates)
    right_censored = (t_idx + 21) >= n_days
    base_codes = ranked_codes[:TOP_N]
    dn_codes, dn_skip, dn_cash = select_cluster_capped_basket(
        ranked_codes, cluster_res.down_labels_k15
    )
    rs_codes, rs_skip, rs_cash = select_cluster_capped_basket(
        ranked_codes, cluster_res.res_labels_k15
    )
    row: dict[str, Any] = {
        "trade_date": trade_date,
        "year": trade_date[:4],
        "is_grid_day": bool(is_grid_day),
        "right_censored": bool(right_censored),
        "n_down_days": cluster_res.n_down_days,
        "used_fallback_down_days": cluster_res.used_fallback_down_days,
        "down_cap3_n_selected": len(dn_codes),
        "down_cap3_skipped": dn_skip,
        "down_cap3_cash_ratio": dn_cash,
        "res_cap3_n_selected": len(rs_codes),
        "res_cap3_skipped": rs_skip,
        "res_cap3_cash_ratio": rs_cash,
    }
    if right_censored:
        for col in (
            "r_base",
            "base_blocked_cnt",
            "down_cap3_r_cap",
            "down_cap3_r_cap_full",
            "down_cap3_diff_total",
            "down_cap3_diff_selection",
            "down_cap3_diff_cash_drag",
            "res_cap3_r_cap",
            "res_cap3_r_cap_full",
            "res_cap3_diff_total",
            "res_cap3_diff_selection",
            "res_cap3_diff_cash_drag",
        ):
            row[col] = np.nan
        return row, 0

    union_codes = list(dict.fromkeys(base_codes + dn_codes + rs_codes))
    ret_map, blk_map, fb_cnt = evaluate_stocks_net_return_20d(grid, t_idx, union_codes)
    dn_attr = compute_basket_attribution(base_codes, dn_codes, ret_map)
    rs_attr = compute_basket_attribution(base_codes, rs_codes, ret_map)
    row["r_base"] = dn_attr["r_base"]
    row["base_blocked_cnt"] = int(sum(1 for c in base_codes if blk_map.get(c, False)))
    for prefix, attr in (("down_cap3", dn_attr), ("res_cap3", rs_attr)):
        row[f"{prefix}_r_cap"] = attr["r_cap"]
        row[f"{prefix}_r_cap_full"] = attr["r_cap_full"]
        row[f"{prefix}_diff_total"] = attr["diff_total"]
        row[f"{prefix}_diff_selection"] = attr["diff_selection"]
        row[f"{prefix}_diff_cash_drag"] = attr["diff_cash_drag"]
    return row, fb_cnt


def _collect_day_enb_rows(
    trade_date: str,
    pool_codes: list[str],
    sw_map: dict[str, str],
    cluster_res: DayClusterResult,
    rolling_buys_by_date: dict[str, dict[str, float]],
    fixed_buys_by_date: dict[str, list[tuple[str, dict[str, float]]]],
) -> list[dict[str, Any]]:
    """收集单日等权 Top-20、连续主账实买与固定账实买的 ENB 记录。"""
    pool_set = set(pool_codes)
    top20 = pool_codes[:TOP_N]
    top20_w = {c: 1.0 / float(len(top20)) for c in top20}
    rows = [
        build_enb_record(
            trade_date, "rolling_top20_ew", "rolling", top20_w, sw_map, cluster_res, pool_set
        )
    ]
    if trade_date in rolling_buys_by_date:
        rows.append(
            build_enb_record(
                trade_date,
                "rolling_actual_amt",
                "rolling",
                rolling_buys_by_date[trade_date],
                sw_map,
                cluster_res,
                pool_set,
            )
        )
    for scope, amt_map in fixed_buys_by_date.get(trade_date, []):
        rows.append(
            build_enb_record(
                trade_date, "fixed_actual_amt", scope, amt_map, sw_map, cluster_res, pool_set
            )
        )
    return rows


def _write_d4_outputs(
    enb_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    score_manifest: dict[str, Any],
    stats: dict[str, int],
    elapsed_total: float,
) -> dict[str, Any]:
    """汇总并落盘 D4 全部 6 个正式数据产物与校验清单。"""
    enb_df = pd.DataFrame(enb_rows).sort_values(["trade_date", "book_type", "scope"])
    crowding_df = summarize_crowding_periods(enb_df)
    paired_df = pd.DataFrame(paired_rows).sort_values("trade_date")
    label_df = pd.DataFrame(label_rows).sort_values("trade_date")
    bootstrap_summary = summarize_paired_bootstrap(paired_df)

    enb_df.to_csv(OUT_DIR / "enb_concentration_by_signal.csv", index=False)
    crowding_df.to_csv(OUT_DIR / "weak_vs_strong_period_crowding.csv", index=False)
    paired_df.to_csv(OUT_DIR / "cluster_cap_paired_returns.csv", index=False)
    label_df.to_csv(OUT_DIR / "label_neutralization_equivalence.csv", index=False)
    (OUT_DIR / "paired_bootstrap_ci.json").write_text(
        json.dumps(bootstrap_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manifest = {
        "protocol": "docs/experiments/v2_a20_diag_d4_downside_clustering_protocol_20261217.md",
        "evidence_level": "H",
        "elapsed_seconds": round(elapsed_total, 2),
        "params": {
            "window_days": WINDOW_DAYS,
            "min_down_days": MIN_DOWN_DAYS,
            "fallback_down_days": FALLBACK_DOWN_DAYS,
            "min_valid_days": MIN_VALID_DAYS,
            "cluster_k": CLUSTER_K,
            "cluster_k_alt": CLUSTER_K_ALT,
            "top_n": TOP_N,
            "candidate_n": CANDIDATE_N,
            "max_per_cluster": MAX_PER_CLUSTER,
            "grid_step": GRID_STEP,
            "buy_cost": BUY_COST,
            "sell_cost": SELL_COST,
            "bootstrap_b": BOOTSTRAP_B,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "counts": {
            "total_score_days": stats["total_score_days"],
            "grid_days_in_score": int(paired_df["is_grid_day"].sum()),
            "mature_score_days": int((~paired_df["right_censored"]).sum()),
            "right_censored_days": int(paired_df["right_censored"].sum()),
            "sampled_enb_rows": int(len(enb_df)),
            "label_equiv_grid_days": int(len(label_df)),
            "fallback_down_days_count": stats["fallback_down_days_count"],
            "exit_fallback_stock_events": stats["exit_fallback_total"],
        },
        "inputs": {
            "scores": score_manifest,
            "actual_buys_sha256": sha256_file(ACTUAL_BUYS_PATH),
            "sw_industry_pit_sha256": sha256_file(SW_PIT_PATH),
            "trade_cal_sha256": sha256_file(CAL_PATH),
        },
        "outputs_sha256": {
            name: sha256_file(OUT_DIR / name)
            for name in (
                "enb_concentration_by_signal.csv",
                "weak_vs_strong_period_crowding.csv",
                "cluster_cap_paired_returns.csv",
                "label_neutralization_equivalence.csv",
                "paired_bootstrap_ci.json",
            )
        },
    }
    (OUT_DIR / "verification_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def run_diag_d4() -> dict[str, Any]:
    """执行 D4 全部三项离线诊断并写出所有冻结产物。"""
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    scores_df, score_manifest = load_verified_rolling_scores()
    all_score_dates = sorted(scores_df["trade_date"].astype(str).unique().tolist())
    grid = build_price_grid(all_score_dates[0], all_score_dates[-1])
    sw_df = load_sw_pit_table()
    actual_buys_map, actual_sig_dates = prepare_actual_buys_index()

    rolling_buys: dict[str, dict[str, float]] = {}
    fixed_buys: dict[str, list[tuple[str, dict[str, float]]]] = {}
    for (scope, sd), amt_map in actual_buys_map.items():
        if scope == "rolling":
            rolling_buys[sd] = amt_map
        else:
            fixed_buys.setdefault(sd, []).append((scope, amt_map))

    eval_cal_dates = [d for d in grid.dates if all_score_dates[0] <= d <= all_score_dates[-1]]
    grid_dates = set(eval_cal_dates[::GRID_STEP])
    sampled_dates = grid_dates | actual_sig_dates
    scores_by_date = {
        str(d): grp.sort_values("rank", ascending=True)
        for d, grp in scores_df.groupby("trade_date", sort=True)
    }

    enb_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    fallback_down_days_count = 0
    exit_fallback_total = 0

    for idx_i, d in enumerate(all_score_dates):
        if d not in grid.date_to_idx:
            continue
        t_idx = grid.date_to_idx[d]
        pool_codes = scores_by_date[d]["ts_code"].astype(str).tolist()
        pool_s_idx = np.array([grid.code_to_idx.get(c, -1) for c in pool_codes], dtype=int)
        cluster_res = cluster_universe_on_day(grid.daily_ret, t_idx, pool_s_idx, pool_codes)
        if cluster_res.used_fallback_down_days:
            fallback_down_days_count += 1

        is_grid = d in grid_dates
        paired_row, fb_cnt = evaluate_day_paired_caps(
            d, is_grid, grid, t_idx, pool_codes, cluster_res
        )
        paired_rows.append(paired_row)
        exit_fallback_total += fb_cnt

        if d in sampled_dates:
            sw_map = get_sw_l1_on_date(sw_df, d)
            enb_rows.extend(
                _collect_day_enb_rows(d, pool_codes, sw_map, cluster_res, rolling_buys, fixed_buys)
            )
            if is_grid and (t_idx + 21) < len(grid.dates):
                label_rows.append(
                    compute_grid_label_row(d, grid, t_idx, pool_codes, sw_map, cluster_res)
                )

        if (idx_i + 1) % 300 == 0:
            elapsed = time.perf_counter() - t0
            print(f"[D4] 已处理 {idx_i + 1}/{len(all_score_dates)} 日 ({elapsed:.1f}s)", flush=True)

    elapsed_total = time.perf_counter() - t0
    stats = {
        "total_score_days": len(all_score_dates),
        "fallback_down_days_count": fallback_down_days_count,
        "exit_fallback_total": exit_fallback_total,
    }
    manifest = _write_d4_outputs(
        enb_rows, paired_rows, label_rows, score_manifest, stats, elapsed_total
    )
    print(f"[D4] 完成！总耗时 {elapsed_total:.1f}s，产物落盘至 {OUT_DIR}", flush=True)
    return manifest


if __name__ == "__main__":
    run_diag_d4()
