"""A 股隔夜与日内收益微观结构分解增量初筛工具（D2，证据等级 H）。"""

from __future__ import annotations

import hashlib
import json
import math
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
MIN_CS_SAMPLES = 100
TRAIN_END_DATE = "20211231"
OOS_START_DATE = "20220104"
PREWARM_START = "20181001"
DATA_END = "20261030"

FEATURES = (
    "ov_ret_20",
    "intra_ret_20",
    "intra_minus_ov_20",
    "ov_ret_10",
    "intra_ret_10",
    "intraday_support_20",
)
HORIZONS = (5, 10, 20)
CTRL_C1 = ("ctrl_ret_20", "ctrl_vol_20", "ctrl_log_mv", "ctrl_turn_20")
CTRL_C2 = (*CTRL_C1, "ctrl_a20_score")
ANNUAL_YEARS = tuple(range(2019, 2027))

ROOT = Path(__file__).resolve().parents[2]
CLOCK_DIR = ROOT / "data/reports/v2_a_industry_macd_clock_20261207"
DAILY_DIR = ROOT / "data/clean/daily"
BASIC_DIR = ROOT / "data/clean/daily_basic"
CAL_PATH = ROOT / "data/clean/trade_cal.parquet"
OUT_DIR = ROOT / "data/reports/v2_a20_diag_d2_20261217"


@dataclass
class MarketGrid:
    """按交易日与股票编码对齐的紧凑行情与基本面矩阵。"""

    dates: list[str]
    date_to_idx: dict[str, int]
    codes: list[str]
    code_to_idx: dict[str, int]
    open_adj: np.ndarray
    close_adj: np.ndarray
    amount: np.ndarray
    suspended: np.ndarray
    limit_up: np.ndarray
    limit_down: np.ndarray
    total_mv: np.ndarray
    turn_eff: np.ndarray


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_open_dates(cal_path: Path, start: str, end: str) -> list[str]:
    """从交易日历读取指定区间内的升序开市交易日。"""
    cal = pd.read_parquet(cal_path, columns=["cal_date", "is_open"])
    dates = sorted(
        cal.loc[cal["is_open"] == 1, "cal_date"].astype(str).unique().tolist()
    )
    return [d for d in dates if start <= d <= end]


def load_verified_rolling_scores(
    clock_dir: Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """按 input_inventory 读取全部 rolling 段得分并校验 receipt SHA-256。"""
    inv_path = clock_dir / "input_inventory.json"
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    segments = [item["segment"] for item in inv["segments"]]
    frames: list[pd.DataFrame] = []
    hashes: dict[str, str] = {}
    for seg in segments:
        seg_dir = clock_dir / "scores/maintenance/rolling" / seg
        receipt = json.loads((seg_dir / "receipt.json").read_text(encoding="utf-8"))
        full_path = seg_dir / "full.parquet"
        expected = receipt["files"]["full.parquet"]
        if isinstance(expected, dict):
            expected = expected["sha256"]
        actual = sha256_file(full_path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {full_path}: {actual} != {expected}")
        hashes[seg] = actual
        df = pd.read_parquet(full_path, columns=["trade_date", "ts_code", "score", "rank"])
        df["trade_date"] = df["trade_date"].astype(str)
        frames.append(df)
    all_scores = pd.concat(frames, ignore_index=True)
    if all_scores.duplicated(subset=["trade_date", "ts_code"]).any():
        raise ValueError("Duplicate (trade_date, ts_code) found in rolling scores.")
    return all_scores, hashes


def _fill_day_daily(
    day_idx: int,
    daily_path: Path,
    grid: MarketGrid,
) -> None:
    """将单日 clean/daily 分区写入行情矩阵。"""
    if not daily_path.exists():
        return
    cols = [
        "ts_code",
        "open_adj",
        "close_adj",
        "amount",
        "is_suspended",
        "is_limit_up",
        "is_limit_down",
    ]
    df = pd.read_parquet(daily_path, columns=cols)
    idx = df["ts_code"].map(grid.code_to_idx)
    mask = idx.notna().to_numpy()
    if not mask.any():
        return
    cidx = idx[mask].to_numpy(dtype=np.int64)
    sub = df.loc[mask]
    grid.open_adj[day_idx, cidx] = sub["open_adj"].to_numpy(dtype=float)
    grid.close_adj[day_idx, cidx] = sub["close_adj"].to_numpy(dtype=float)
    grid.amount[day_idx, cidx] = sub["amount"].to_numpy(dtype=float)
    grid.suspended[day_idx, cidx] = sub["is_suspended"].fillna(0).to_numpy(dtype=np.int8)
    grid.limit_up[day_idx, cidx] = sub["is_limit_up"].fillna(0).to_numpy(dtype=np.int8)
    grid.limit_down[day_idx, cidx] = sub["is_limit_down"].fillna(0).to_numpy(dtype=np.int8)


def _fill_day_basic(
    day_idx: int,
    basic_path: Path,
    grid: MarketGrid,
) -> None:
    """将单日 clean/daily_basic 分区写入基本面矩阵。"""
    if not basic_path.exists():
        return
    cols = ["ts_code", "total_mv", "turnover_rate", "turnover_rate_f"]
    df = pd.read_parquet(basic_path, columns=cols)
    idx = df["ts_code"].map(grid.code_to_idx)
    mask = idx.notna().to_numpy()
    if not mask.any():
        return
    cidx = idx[mask].to_numpy(dtype=np.int64)
    sub = df.loc[mask]
    grid.total_mv[day_idx, cidx] = sub["total_mv"].to_numpy(dtype=float)
    tf = sub["turnover_rate_f"].to_numpy(dtype=float)
    tr = sub["turnover_rate"].to_numpy(dtype=float)
    grid.turn_eff[day_idx, cidx] = np.where(np.isfinite(tf), tf, tr)


def build_market_grid(
    dates: list[str],
    codes: list[str],
    daily_dir: Path,
    basic_dir: Path,
) -> MarketGrid:
    """按需读取区间内日线与基本面分区，构建紧凑矩阵。"""
    n_d, n_c = len(dates), len(codes)
    grid = MarketGrid(
        dates=dates,
        date_to_idx={d: i for i, d in enumerate(dates)},
        codes=codes,
        code_to_idx={c: i for i, c in enumerate(codes)},
        open_adj=np.full((n_d, n_c), np.nan, dtype=np.float64),
        close_adj=np.full((n_d, n_c), np.nan, dtype=np.float64),
        amount=np.full((n_d, n_c), np.nan, dtype=np.float64),
        suspended=np.zeros((n_d, n_c), dtype=np.int8),
        limit_up=np.zeros((n_d, n_c), dtype=np.int8),
        limit_down=np.zeros((n_d, n_c), dtype=np.int8),
        total_mv=np.full((n_d, n_c), np.nan, dtype=np.float64),
        turn_eff=np.full((n_d, n_c), np.nan, dtype=np.float64),
    )
    for i, d in enumerate(dates):
        fname = f"{d[:4]}-{d[4:6]}-{d[6:8]}.parquet"
        _fill_day_daily(i, daily_dir / fname, grid)
        _fill_day_basic(i, basic_dir / fname, grid)
    return grid


def decompose_daily_returns(
    grid: MarketGrid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """按 §2.1 分解单日隔夜、日内与收盘到收盘复权收益，并执行恒等式硬断言。"""
    n_d, n_c = grid.open_adj.shape
    r_ov = np.full((n_d, n_c), np.nan, dtype=np.float64)
    r_intra = np.full((n_d, n_c), np.nan, dtype=np.float64)
    r_cc = np.full((n_d, n_c), np.nan, dtype=np.float64)
    if n_d <= 1:
        return r_ov, r_intra, r_cc, 0.0

    open_t = grid.open_adj[1:]
    close_t = grid.close_adj[1:]
    close_prev = grid.close_adj[:-1]
    susp_t = grid.suspended[1:]

    valid = (
        np.isfinite(open_t)
        & (open_t > 0)
        & np.isfinite(close_t)
        & (close_t > 0)
        & np.isfinite(close_prev)
        & (close_prev > 0)
        & (susp_t == 0)
    )
    ov_val = np.where(valid, open_t / close_prev - 1.0, np.nan)
    intra_val = np.where(valid, close_t / open_t - 1.0, np.nan)
    cc_val = np.where(valid, close_t / close_prev - 1.0, np.nan)

    r_ov[1:] = ov_val
    r_intra[1:] = intra_val
    r_cc[1:] = cc_val

    if valid.any():
        diff = np.abs((1.0 + ov_val[valid]) * (1.0 + intra_val[valid]) - (1.0 + cc_val[valid]))
        max_err = float(np.max(diff))
    else:
        max_err = 0.0
    if max_err >= 1e-9:
        raise AssertionError(f"Decomposition identity violated: max_err={max_err:.3e}")
    return r_ov, r_intra, r_cc, max_err


def _rolling_compound(arr: np.ndarray, window: int) -> np.ndarray:
    """在固定交易日槽位窗口内对有效观测连乘 (prod(1+r)-1)，有效数不足 ceil(0.8*W) 置 NaN。"""
    min_obs = int(math.ceil(0.8 * window))
    valid = np.isfinite(arr) & (arr > -1.0)
    log_v = np.where(valid, np.log1p(np.where(valid, arr, 0.0)), 0.0)
    cnt = valid.astype(np.int32)

    cs_log = np.cumsum(log_v, axis=0)
    cs_cnt = np.cumsum(cnt, axis=0)

    out = np.full_like(arr, np.nan, dtype=np.float64)
    n_d = arr.shape[0]
    if n_d < window:
        return out
    w_start = window - 1
    win_log = cs_log[w_start:].copy()
    win_cnt = cs_cnt[w_start:].copy()
    win_log[1:] -= cs_log[:-window]
    win_cnt[1:] -= cs_cnt[:-window]

    ok = win_cnt >= min_obs
    out[w_start:] = np.where(ok, np.expm1(win_log), np.nan)
    return out


def _rolling_support_20(
    r_ov: np.ndarray,
    r_intra: np.ndarray,
    amount: np.ndarray,
) -> np.ndarray:
    """计算 20 日内低开高走成交额占比（intraday_support_20）。"""
    window = 20
    min_obs = int(math.ceil(0.8 * window))
    valid = np.isfinite(r_ov) & np.isfinite(r_intra) & np.isfinite(amount) & (amount >= 0)
    amt_valid = np.where(valid, amount, 0.0)
    hit = valid & (r_ov < 0.0) & (r_intra > 0.0)
    amt_hit = np.where(hit, amount, 0.0)
    cnt = valid.astype(np.int32)

    cs_tot = np.cumsum(amt_valid, axis=0)
    cs_hit = np.cumsum(amt_hit, axis=0)
    cs_cnt = np.cumsum(cnt, axis=0)

    out = np.full_like(r_ov, np.nan, dtype=np.float64)
    if r_ov.shape[0] < window:
        return out
    w_start = window - 1
    w_tot = cs_tot[w_start:].copy()
    w_hit = cs_hit[w_start:].copy()
    w_cnt = cs_cnt[w_start:].copy()
    w_tot[1:] -= cs_tot[:-window]
    w_hit[1:] -= cs_hit[:-window]
    w_cnt[1:] -= cs_cnt[:-window]

    ok = (w_cnt >= min_obs) & (w_tot > 0.0)
    ratio = np.divide(w_hit, w_tot, out=np.zeros_like(w_hit), where=ok)
    out[w_start:] = np.where(ok, ratio, np.nan)
    return out


def _rolling_std_ddof1(arr: np.ndarray, window: int, min_obs: int = 16) -> np.ndarray:
    """计算固定窗口内有效值的样本标准差（ddof=1）。"""
    valid = np.isfinite(arr)
    v = np.where(valid, arr, 0.0)
    c = valid.astype(np.int32)
    cs_1 = np.cumsum(v, axis=0)
    cs_2 = np.cumsum(v * v, axis=0)
    cs_c = np.cumsum(c, axis=0)

    out = np.full_like(arr, np.nan, dtype=np.float64)
    if arr.shape[0] < window:
        return out
    w_start = window - 1
    s1 = cs_1[w_start:].copy()
    s2 = cs_2[w_start:].copy()
    sc = cs_c[w_start:].copy()
    s1[1:] -= cs_1[:-window]
    s2[1:] -= cs_2[:-window]
    sc[1:] -= cs_c[:-window]

    ok = sc >= max(2, min_obs)
    var = np.full_like(s1, np.nan, dtype=np.float64)
    num = np.maximum(0.0, s2[ok] - (s1[ok] * s1[ok]) / sc[ok])
    var[ok] = num / (sc[ok] - 1.0)
    out[w_start:] = np.sqrt(var)
    return out


def _rolling_mean(arr: np.ndarray, window: int, min_obs: int = 16) -> np.ndarray:
    """计算固定窗口内有效值的均值。"""
    valid = np.isfinite(arr)
    v = np.where(valid, arr, 0.0)
    c = valid.astype(np.int32)
    cs_1 = np.cumsum(v, axis=0)
    cs_c = np.cumsum(c, axis=0)

    out = np.full_like(arr, np.nan, dtype=np.float64)
    if arr.shape[0] < window:
        return out
    w_start = window - 1
    s1 = cs_1[w_start:].copy()
    sc = cs_c[w_start:].copy()
    s1[1:] -= cs_1[:-window]
    sc[1:] -= cs_c[:-window]
    ok = sc >= min_obs
    out[w_start:] = np.where(ok, np.divide(s1, sc, out=np.zeros_like(s1), where=ok), np.nan)
    return out


def compute_feature_and_control_matrices(
    grid: MarketGrid,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """计算冻结的 6 个微观结构特征矩阵与 4 个量价市值控制变量矩阵。"""
    r_ov, r_intra, r_cc, max_err = decompose_daily_returns(grid)

    ov_20 = _rolling_compound(r_ov, 20)
    intra_20 = _rolling_compound(r_intra, 20)
    feats = {
        "ov_ret_20": ov_20,
        "intra_ret_20": intra_20,
        "intra_minus_ov_20": intra_20 - ov_20,
        "ov_ret_10": _rolling_compound(r_ov, 10),
        "intra_ret_10": _rolling_compound(r_intra, 10),
        "intraday_support_20": _rolling_support_20(r_ov, r_intra, grid.amount),
    }

    ret_20 = np.full_like(grid.close_adj, np.nan, dtype=np.float64)
    if grid.close_adj.shape[0] > 20:
        c_now = grid.close_adj[20:]
        c_old = grid.close_adj[:-20]
        ok = np.isfinite(c_now) & (c_now > 0) & np.isfinite(c_old) & (c_old > 0)
        ret_20[20:] = np.where(ok, c_now / c_old - 1.0, np.nan)

    log_mv = np.where(
        np.isfinite(grid.total_mv) & (grid.total_mv > 0),
        np.log(np.where(grid.total_mv > 0, grid.total_mv, 1.0)),
        np.nan,
    )
    ctrls = {
        "ctrl_ret_20": ret_20,
        "ctrl_vol_20": _rolling_std_ddof1(r_cc, 20, min_obs=16),
        "ctrl_log_mv": log_mv,
        "ctrl_turn_20": _rolling_mean(grid.turn_eff, 20, min_obs=16),
    }
    return feats, ctrls, max_err


def resolve_exit_prices(
    grid: MarketGrid,
    base_idx: int,
    stock_idx: np.ndarray,
) -> tuple[np.ndarray, int]:
    """从 base_idx 起最多顺延 MAX_EXIT_DELAY 日寻首个可卖开盘价，否则回退最近有效收盘价。"""
    n_days = len(grid.dates)
    out = np.full(len(stock_idx), np.nan, dtype=np.float64)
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
        s = stock_idx[pos]
        for t in range(end_t, max(-1, base_idx - 1), -1):
            cpx = grid.close_adj[t, s]
            if np.isfinite(cpx) and cpx > 0:
                out[pos] = cpx
                fallback_count += 1
                break
    return out, fallback_count


def compute_forward_returns_for_day(
    grid: MarketGrid,
    t_idx: int,
    stock_idx: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算信号日 t_idx 股票集合的 T+1 收盘买、T+1+h 开盘卖毛收益、费后收益与可买掩码。"""
    n_days = len(grid.dates)
    b_idx = t_idx + 1
    e_idx = t_idx + 1 + horizon
    n = len(stock_idx)
    if b_idx >= n_days or e_idx >= n_days:
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        return nan_arr, nan_arr, np.zeros(n, dtype=bool)

    entry_px = grid.close_adj[b_idx, stock_idx]
    buyable = (
        np.isfinite(entry_px)
        & (entry_px > 0)
        & (grid.suspended[b_idx, stock_idx] == 0)
        & (grid.limit_up[b_idx, stock_idx] == 0)
    )
    exit_px, _ = resolve_exit_prices(grid, e_idx, stock_idx)
    valid_ret = buyable & np.isfinite(exit_px) & (exit_px > 0)
    gross = np.full(n, np.nan, dtype=np.float64)
    gross[valid_ret] = exit_px[valid_ret] / entry_px[valid_ret] - 1.0
    net = np.where(valid_ret, COST_FACTOR * (1.0 + gross) - 1.0, 0.0)
    # 若可买但退出价仍 NaN（极端退市无价），不按 0 留现金，保持 NaN
    net = np.where(buyable & ~valid_ret, np.nan, net)
    return gross, net, buyable


def pct_rank(x: np.ndarray) -> np.ndarray:
    """将一维有限数组转为居中百分位秩 (rank - 0.5) / n。"""
    s = pd.Series(x)
    r = s.rank(method="average").to_numpy(dtype=np.float64)
    return (r - 0.5) / len(x)


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """计算两个有限一维向量的 Spearman 秩相关系数。"""
    if len(x) < 3:
        return np.nan
    rx = pct_rank(x)
    ry = pct_rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-15:
        return np.nan
    return float(np.dot(rx, ry) / denom)


def ols_rank_residual(x: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """在当日有效交集上将特征与控制变量转百分位秩后做含截距 OLS 求残差。"""
    rx = pct_rank(x)
    n = len(rx)
    k = controls.shape[1]
    design = np.empty((n, k + 1), dtype=np.float64)
    design[:, 0] = 1.0
    for j in range(k):
        design[:, j + 1] = pct_rank(controls[:, j])
    beta, _, _, _ = np.linalg.lstsq(design, rx, rcond=None)
    return rx - design @ beta


def circular_block_bootstrap(
    vals: np.ndarray,
    block_size: int = BOOTSTRAP_BLOCK,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """20 交易日循环分块自举，返回均值、自举标准误、t 值以及 90% / 95% 区间。"""
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "boot_se": np.nan,
            "boot_t": np.nan,
            "p2_5": np.nan,
            "p5": np.nan,
            "p50": np.nan,
            "p95": np.nan,
            "p97_5": np.nan,
        }
    rng = np.random.default_rng(seed)
    b = max(1, min(block_size, n))
    n_blocks = int(math.ceil(n / b))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    means = arr[idx].mean(axis=1)
    p2_5, p5, p50, p95, p97_5 = np.percentile(means, [2.5, 5, 50, 95, 97.5])
    mean_v = float(arr.mean())
    boot_se = float(np.std(means, ddof=1)) if n_boot > 1 else np.nan
    boot_t = mean_v / boot_se if (np.isfinite(boot_se) and boot_se > 1e-15) else np.nan
    return {
        "n": int(n),
        "mean": mean_v,
        "boot_se": boot_se,
        "boot_t": float(boot_t),
        "p2_5": float(p2_5),
        "p5": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "p97_5": float(p97_5),
    }


def newey_west_tstat(vals: np.ndarray, max_lag: int = 20) -> float:
    """计算带 Bartlett 核的 Newey-West 均值 t 统计量。"""
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return np.nan
    mean_v = float(arr.mean())
    e = arr - mean_v
    gamma0 = float(np.dot(e, e) / n)
    lrv = gamma0
    lag_lim = min(max_lag, n - 1)
    for lag in range(1, lag_lim + 1):
        w = 1.0 - lag / (lag_lim + 1.0)
        gam = float(np.dot(e[lag:], e[:-lag]) / n)
        lrv += 2.0 * w * gam
    if lrv <= 1e-18:
        return np.nan
    se = math.sqrt(lrv / n)
    return float(mean_v / se)


def determine_train_sign(dates: list[str], ic_series: np.ndarray) -> tuple[int, float]:
    """仅使用前段（<= 20211231）确定单一符号方向，严禁使用后段信息。"""
    mask = np.array([d <= TRAIN_END_DATE for d in dates], dtype=bool)
    sub = ic_series[mask]
    sub = sub[np.isfinite(sub)]
    if len(sub) == 0:
        return 1, np.nan
    mean_v = float(sub.mean())
    return (1 if mean_v >= 0.0 else -1), mean_v


def summarize_ic_series(
    dates: list[str],
    vals: np.ndarray,
    horizon: int,
) -> dict[str, Any]:
    """汇总单条日频 IC 序列的全期与分年统计指标。"""
    finite = np.isfinite(vals)
    sub = vals[finite]
    n_valid = int(len(sub))
    n_skip = int(len(vals) - n_valid)
    mean_v = float(sub.mean()) if n_valid > 0 else np.nan
    std_v = float(sub.std(ddof=1)) if n_valid > 1 else np.nan
    raw_ir = mean_v / std_v if (np.isfinite(std_v) and std_v > 1e-15) else np.nan
    ann_ir = raw_ir * math.sqrt(252.0 / horizon) if np.isfinite(raw_ir) else np.nan
    boot = circular_block_bootstrap(sub)
    nw_t = newey_west_tstat(sub, max_lag=20)

    df_tmp = pd.DataFrame({"year": [int(d[:4]) for d in dates], "ic": vals})
    yr_means = df_tmp.groupby("year")["ic"].mean().to_dict()
    sign_ref = 1.0 if (np.isfinite(mean_v) and mean_v >= 0.0) else -1.0
    same_cnt = sum(
        1
        for y in ANNUAL_YEARS
        if y in yr_means and np.isfinite(yr_means[y]) and (yr_means[y] * sign_ref > 0.0)
    )
    return {
        "n_days": n_valid,
        "skipped_days": n_skip,
        "mean_ic": mean_v,
        "std_ic": std_v,
        "raw_icir": raw_ir,
        "ann_icir": ann_ir,
        "nw_t": nw_t,
        "boot_t": boot["boot_t"],
        "ci90_low": boot["p5"],
        "ci90_high": boot["p95"],
        "ci95_low": boot["p2_5"],
        "ci95_high": boot["p97_5"],
        "same_sign_years_2019_2026": int(same_cnt),
        "annual_means": yr_means,
    }


def _compute_day_ics(
    f_val: np.ndarray,
    y_val: np.ndarray,
    c1_mat: np.ndarray,
    c2_mat: np.ndarray,
) -> tuple[float, float, float]:
    """计算单日单特征的原始 RankIC、C1 偏 RankIC 与 C2 偏 RankIC。"""
    m_raw = np.isfinite(f_val) & np.isfinite(y_val)
    raw_ic = spearman_corr(f_val[m_raw], y_val[m_raw]) if m_raw.sum() >= MIN_CS_SAMPLES else np.nan

    m_c1 = m_raw & np.all(np.isfinite(c1_mat), axis=1)
    if m_c1.sum() >= MIN_CS_SAMPLES:
        e_c1 = ols_rank_residual(f_val[m_c1], c1_mat[m_c1])
        c1_ic = spearman_corr(e_c1, y_val[m_c1])
    else:
        c1_ic = np.nan

    m_c2 = m_c1 & np.all(np.isfinite(c2_mat), axis=1)
    if m_c2.sum() >= MIN_CS_SAMPLES:
        e_c2 = ols_rank_residual(f_val[m_c2], c2_mat[m_c2])
        c2_ic = spearman_corr(e_c2, y_val[m_c2])
    else:
        c2_ic = np.nan
    return raw_ic, c1_ic, c2_ic


def _eval_head30_day(
    f_signed: np.ndarray,
    net_20: np.ndarray,
    ranks: np.ndarray,
) -> tuple[float, float]:
    """单日用途 A：Top-30 剔除 sign*X 最差 10 只保留 20 只等权 vs 原 Top-20 等权。"""
    order = np.argsort(ranks)
    if len(order) < 30:
        return np.nan, np.nan
    top20 = order[:20]
    top30 = order[:30]
    base_ret = float(np.nanmean(net_20[top20]))

    f30 = f_signed[top30]
    # 缺失值视为最差（-inf），优先剔除
    key = np.where(np.isfinite(f30), f30, -np.inf)
    keep_local = np.argsort(key)[10:]
    filt_ret = float(np.nanmean(net_20[top30[keep_local]]))
    return base_ret, filt_ret


def _eval_decile_day(
    f_signed: np.ndarray,
    net_ret: np.ndarray,
    ranks: np.ndarray,
) -> tuple[float, float, float, float]:
    """单日用途 B：全池 10 分组 D10-D1、特征 Top-20 净收益与超额收益、A2.0 Top-20 超额收益。"""
    valid = np.isfinite(f_signed) & np.isfinite(net_ret)
    if valid.sum() < MIN_CS_SAMPLES:
        return np.nan, np.nan, np.nan, np.nan
    fv = f_signed[valid]
    rv = net_ret[valid]
    pool_eq = float(np.mean(rv))

    order = np.argsort(fv)
    n = len(order)
    d_sz = n // 10
    d1 = float(np.mean(rv[order[:d_sz]]))
    d10 = float(np.mean(rv[order[-d_sz:]]))
    top20_f = float(np.mean(rv[order[-20:]]))

    a20_ord = np.argsort(ranks)
    a20_top20 = float(np.nanmean(net_ret[a20_ord[:20]]))
    return d10 - d1, top20_f, top20_f - pool_eq, a20_top20 - pool_eq


def run_layer1_layer2(
    grid: MarketGrid,
    scores_by_date: dict[str, pd.DataFrame],
    feats: dict[str, np.ndarray],
    ctrls: dict[str, np.ndarray],
) -> tuple[list[str], dict[tuple[str, int], dict[str, np.ndarray]]]:
    """逐日执行第一层（原始 IC）与第二层（C1/C2 偏 IC）计算。"""
    sig_dates = sorted(scores_by_date.keys())
    n_d = len(sig_dates)
    store: dict[tuple[str, int], dict[str, np.ndarray]] = {
        (f, h): {
            "raw": np.full(n_d, np.nan, dtype=np.float64),
            "c1": np.full(n_d, np.nan, dtype=np.float64),
            "c2": np.full(n_d, np.nan, dtype=np.float64),
        }
        for f in FEATURES
        for h in HORIZONS
    }

    for i, d in enumerate(sig_dates):
        t_idx = grid.date_to_idx[d]
        df_d = scores_by_date[d]
        s_idx = df_d["ts_code"].map(grid.code_to_idx).to_numpy(dtype=np.int64)
        a20_score = df_d["score"].to_numpy(dtype=np.float64)

        c1_mat = np.column_stack([ctrls[c][t_idx, s_idx] for c in CTRL_C1])
        c2_mat = np.column_stack([c1_mat, a20_score])

        y_map = {
            h: compute_forward_returns_for_day(grid, t_idx, s_idx, h)[0]
            for h in HORIZONS
        }
        for f in FEATURES:
            f_val = feats[f][t_idx, s_idx]
            for h in HORIZONS:
                raw_ic, c1_ic, c2_ic = _compute_day_ics(f_val, y_map[h], c1_mat, c2_mat)
                store[(f, h)]["raw"][i] = raw_ic
                store[(f, h)]["c1"][i] = c1_ic
                store[(f, h)]["c2"][i] = c2_ic
    return sig_dates, store


def run_layer3(
    grid: MarketGrid,
    scores_by_date: dict[str, pd.DataFrame],
    feats: dict[str, np.ndarray],
    sig_dates: list[str],
    signs: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行第三层用途 A（头部排雷配对检验）与用途 B（全域 10 分组及超额相关性）。"""
    n_d = len(sig_dates)
    head_base = {f: np.full(n_d, np.nan, dtype=np.float64) for f in FEATURES}
    head_filt = {f: np.full(n_d, np.nan, dtype=np.float64) for f in FEATURES}
    dec_store = {
        (f, h): {
            "d10_d1": np.full(n_d, np.nan, dtype=np.float64),
            "top20": np.full(n_d, np.nan, dtype=np.float64),
            "f_ex": np.full(n_d, np.nan, dtype=np.float64),
            "a20_ex": np.full(n_d, np.nan, dtype=np.float64),
        }
        for f in FEATURES
        for h in (10, 20)
    }

    for i, d in enumerate(sig_dates):
        t_idx = grid.date_to_idx[d]
        df_d = scores_by_date[d]
        s_idx = df_d["ts_code"].map(grid.code_to_idx).to_numpy(dtype=np.int64)
        ranks = df_d["rank"].to_numpy(dtype=np.float64)
        _, net10, _ = compute_forward_returns_for_day(grid, t_idx, s_idx, 10)
        _, net20, _ = compute_forward_returns_for_day(grid, t_idx, s_idx, 20)

        for f in FEATURES:
            f_signed = signs[f] * feats[f][t_idx, s_idx]
            b_r, f_r = _eval_head30_day(f_signed, net20, ranks)
            head_base[f][i] = b_r
            head_filt[f][i] = f_r
            for h, net_h in ((10, net10), (20, net20)):
                sp, t20, fex, aex = _eval_decile_day(f_signed, net_h, ranks)
                dec_store[(f, h)]["d10_d1"][i] = sp
                dec_store[(f, h)]["top20"][i] = t20
                dec_store[(f, h)]["f_ex"][i] = fex
                dec_store[(f, h)]["a20_ex"][i] = aex

    oos_mask = np.array([d >= OOS_START_DATE for d in sig_dates], dtype=bool)
    head_rows: list[dict[str, Any]] = []
    for f in FEATURES:
        diff_all = head_filt[f] - head_base[f]
        for period, m in (("full", np.ones(n_d, dtype=bool)), ("oos_2022_2026", oos_mask)):
            b = circular_block_bootstrap(diff_all[m])
            head_rows.append(
                {
                    "feature": f,
                    "train_sign": signs[f],
                    "period": period,
                    "n_days": b["n"],
                    "base_top20_net": float(np.nanmean(head_base[f][m])),
                    "filt_top30_20_net": float(np.nanmean(head_filt[f][m])),
                    "diff_mean": b["mean"],
                    "ci90_low": b["p5"],
                    "ci90_high": b["p95"],
                    "boot_t": b["boot_t"],
                }
            )

    dec_rows: list[dict[str, Any]] = []
    for f in FEATURES:
        for h in (10, 20):
            s = dec_store[(f, h)]
            for period, m in (("full", np.ones(n_d, dtype=bool)), ("oos_2022_2026", oos_mask)):
                sp_b = circular_block_bootstrap(s["d10_d1"][m])
                t20_b = circular_block_bootstrap(s["top20"][m])
                valid_c = m & np.isfinite(s["f_ex"]) & np.isfinite(s["a20_ex"])
                corr = (
                    float(np.corrcoef(s["f_ex"][valid_c], s["a20_ex"][valid_c])[0, 1])
                    if valid_c.sum() >= 10
                    else np.nan
                )
                dec_rows.append(
                    {
                        "feature": f,
                        "train_sign": signs[f],
                        "horizon": h,
                        "period": period,
                        "n_days": sp_b["n"],
                        "d10_minus_d1_net": sp_b["mean"],
                        "d10_d1_ci90_low": sp_b["p5"],
                        "d10_d1_ci90_high": sp_b["p95"],
                        "top20_net": t20_b["mean"],
                        "top20_ci90_low": t20_b["p5"],
                        "top20_ci90_high": t20_b["p95"],
                        "excess_corr_with_a20": corr,
                    }
                )
    return pd.DataFrame(head_rows), pd.DataFrame(dec_rows)


def build_summary_tables(
    sig_dates: list[str],
    store: dict[tuple[str, int], dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """整理第一层与第二层汇总表、分年偏 IC 明细与前段定号结果。"""
    raw_rows: list[dict[str, Any]] = []
    part_rows: list[dict[str, Any]] = []
    ann_rows: list[dict[str, Any]] = []
    signs_20d: dict[str, int] = {}

    oos_mask = np.array([d >= OOS_START_DATE for d in sig_dates], dtype=bool)
    for f in FEATURES:
        sign_20, _ = determine_train_sign(sig_dates, store[(f, 20)]["c2"])
        signs_20d[f] = sign_20
        for h in HORIZONS:
            s_raw = summarize_ic_series(sig_dates, store[(f, h)]["raw"], h)
            raw_rows.append(
                {
                    "feature": f,
                    "horizon": h,
                    **{k: v for k, v in s_raw.items() if k != "annual_means"},
                }
            )
            for ctrl_name in ("c1", "c2"):
                arr = store[(f, h)][ctrl_name]
                s_p = summarize_ic_series(sig_dates, arr, h)
                tr_sign, tr_mean = determine_train_sign(sig_dates, arr)
                oos_sub = arr[oos_mask]
                oos_sub = oos_sub[np.isfinite(oos_sub)]
                oos_mean = float(oos_sub.mean()) if len(oos_sub) > 0 else np.nan
                oos_same = bool(np.isfinite(oos_mean) and (oos_mean * tr_sign > 0.0))
                ci95_no_zero = bool(
                    np.isfinite(s_p["ci95_low"])
                    and np.isfinite(s_p["ci95_high"])
                    and (s_p["ci95_low"] * s_p["ci95_high"] > 0.0)
                )
                pass_gate = bool(
                    ctrl_name == "c2"
                    and ci95_no_zero
                    and s_p["same_sign_years_2019_2026"] >= 6
                    and oos_same
                )
                part_rows.append(
                    {
                        "feature": f,
                        "horizon": h,
                        "control_group": ctrl_name.upper(),
                        **{k: v for k, v in s_p.items() if k != "annual_means"},
                        "train_sign": tr_sign,
                        "train_mean_ic": tr_mean,
                        "oos_mean_ic": oos_mean,
                        "oos_same_sign": oos_same,
                        "ci95_no_zero": ci95_no_zero,
                        "pass_gate": pass_gate,
                    }
                )
                for y, ym in sorted(s_p["annual_means"].items()):
                    ann_rows.append(
                        {
                            "feature": f,
                            "horizon": h,
                            "control_group": ctrl_name.upper(),
                            "year": int(y),
                            "mean_partial_ic": float(ym) if np.isfinite(ym) else np.nan,
                        }
                    )
    return (
        pd.DataFrame(raw_rows),
        pd.DataFrame(part_rows),
        pd.DataFrame(ann_rows),
        signs_20d,
    )


def decide_verdict(part_df: pd.DataFrame) -> dict[str, Any]:
    """按 §3.5 晋级与停止判据给出机器判定结论。"""
    c2 = part_df[part_df["control_group"] == "C2"]
    passed = c2[c2["pass_gate"]]
    c1 = part_df[part_df["control_group"] == "C1"]
    all_c1_collapsed = bool(
        ((c1["mean_ic"].abs() < 0.005) & (~c1["ci95_no_zero"])).all()
    )
    if len(passed) > 0:
        verdict = "promote"
    elif all_c1_collapsed:
        verdict = "stop"
    else:
        verdict = "stop_or_hold"
    return {
        "verdict": verdict,
        "passed_c2_count": int(len(passed)),
        "passed_c2_pairs": [
            {"feature": r["feature"], "horizon": int(r["horizon"]), "mean_ic": float(r["mean_ic"])}
            for _, r in passed.iterrows()
        ],
        "all_c1_collapsed_below_0005_and_ci95_cross_zero": all_c1_collapsed,
    }


def main() -> None:
    """运行 Task 3（D2）全期离线定量诊断并输出 6 个数据产物。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores_df, seg_hashes = load_verified_rolling_scores(CLOCK_DIR)
    open_dates = load_open_dates(CAL_PATH, PREWARM_START, DATA_END)
    codes = sorted(scores_df["ts_code"].unique().tolist())
    grid = build_market_grid(open_dates, codes, DAILY_DIR, BASIC_DIR)
    feats, ctrls, max_decomp_err = compute_feature_and_control_matrices(grid)

    scores_by_date = {
        str(d): grp.reset_index(drop=True)
        for d, grp in scores_df.groupby("trade_date", sort=True)
    }
    sig_dates, store = run_layer1_layer2(grid, scores_by_date, feats, ctrls)
    raw_df, part_df, ann_df, signs_20d = build_summary_tables(sig_dates, store)
    head_df, dec_df = run_layer3(grid, scores_by_date, feats, sig_dates, signs_20d)
    verdict_info = decide_verdict(part_df)

    raw_df.to_csv(OUT_DIR / "raw_ic_summary.csv", index=False)
    part_df.to_csv(OUT_DIR / "partial_ic_c1_c2.csv", index=False)
    ann_df.to_csv(OUT_DIR / "annual_partial_ic.csv", index=False)
    head_df.to_csv(OUT_DIR / "head30_filter_paired.csv", index=False)
    dec_df.to_csv(OUT_DIR / "decile_spread_and_corr.csv", index=False)

    manifest = {
        "protocol": "docs/experiments/v2_a20_diag_d2_overnight_intraday_protocol_20261217.md",
        "evidence_grade": "H",
        "signal_dates_count": len(sig_dates),
        "signal_date_first": sig_dates[0],
        "signal_date_last": sig_dates[-1],
        "unique_qualified_stocks": len(codes),
        "max_decomposition_identity_error": max_decomp_err,
        "train_end_date": TRAIN_END_DATE,
        "oos_start_date": OOS_START_DATE,
        "signs_from_train_c2_20d": signs_20d,
        "verdict": verdict_info,
        "rolling_segment_sha256": seg_hashes,
    }
    (OUT_DIR / "verification_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Done. Signal days={len(sig_dates)}, "
        f"max_err={max_decomp_err:.2e}, verdict={verdict_info['verdict']}"
    )


if __name__ == "__main__":
    main()
