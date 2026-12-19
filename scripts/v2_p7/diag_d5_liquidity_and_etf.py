# -*- coding: utf-8 -*-
"""D5 诊断：市场微观冲击新仓保护与场内跨资产现货 ETF 承接对照（Task 5）。

严格只读消费生产数据与既有权威产物，所有新产物隔离落盘至
``data/reports/v2_a20_diag_d5_20261217/``，不触碰任何生产目录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lazybull.paper.performance import calculate_annualized_return  # noqa: E402

# ---- 冻结常量 ----
INITIAL_CAPITAL = 1_000_000.0
START_DATE = "20181126"
ANCHOR_DATE = "20181123"
MAIN_END_DATE = "20251212"
EXT_END_DATE = "20261029"
ETF_FETCH_START = "20180101"
ETF_FETCH_END = "20261031"
WARMUP_START = "20171101"
MARKET_END = "20261030"

ETF_CODES = ("511010.SH", "511260.SH", "518880.SH")
ETF_NAMES = {
    "511010.SH": "国债ETF(5年)",
    "511260.SH": "十年国债ETF",
    "518880.SH": "黄金ETF",
}

COMMISSION_RATE = 0.0001954
MIN_COMMISSION = 5.0
SLIPPAGE_RATE = 0.0005
STOCK_STAMP_TAX = 0.0005
ETF_STAMP_TAX = 0.0
ETF_LOT_SIZE = 100

STRESS_THRESHOLD = 0.90
ROLLING_PCT_WINDOW = 252
BOOTSTRAP_BLOCK_LEN = 20
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42

DEFAULT_OUT_DIR = ROOT / "data/reports/v2_a20_diag_d5_20261217"
A20_ACCOUNT_DIR = (
    ROOT / "data/reports/v2_a_industry_macd_clock_20261207/accounts/rolling/full/cash_1000000"
)
ROLLING_RECEIPT_PATH = (
    ROOT / "data/reports/v2_a_industry_macd_clock_20261207/accounts/rolling_receipt.json"
)
SCORE_ROOT = ROOT / "data/reports/v2_a_industry_macd_clock_20261207/scores/maintenance/rolling"
ACTUAL_BUYS_PATH = ROOT / "data/reports/v2_a25_confirmed_finance_20261208/actual_buys.parquet"
LOT_PNL_PATH = ROOT / "data/reports/v2_a25_confirmed_finance_20261208/lot_pnl.parquet"
CLEAN_DAILY_DIR = ROOT / "data/clean/daily"
STK_LIMIT_DIR = ROOT / "data/raw/stk_limit"
DAILY_BASIC_DIR = ROOT / "data/clean/daily_basic"

CRISIS_WINDOWS = (
    ("mdd_peak_to_trough", "20230508", "20240205"),
    ("sharp_tail_drop", "20231229", "20240205"),
)

HISTORICAL_EPISODES = (
    ("2019_05_trade_war", "20190422", "20190606"),
    ("2020_02_03_covid", "20200203", "20200323"),
    ("2022_01_04_lockdown", "20220104", "20220426"),
    ("2024_01_02_micro_crash", "20240102", "20240205"),
    ("2024_05_06_pullback", "20240520", "20240625"),
    ("2024_09_pre_rally_bottom", "20240902", "20240923"),
    ("2026_09_10_tail", "20260901", "20261029"),
)


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256 十六进制摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_a20_inputs() -> Dict[str, Any]:
    """校验 A2.0 权威账户 receipt 与 daily_nav SHA-256 一致性。"""
    rolling_rec = json.loads(ROLLING_RECEIPT_PATH.read_text(encoding="utf-8"))
    rec_path = A20_ACCOUNT_DIR / "receipt.json"
    rec_sha = sha256_file(rec_path)
    expected_rec_sha = rolling_rec["rolling/full/cash_1000000"]
    if rec_sha != expected_rec_sha:
        raise ValueError(f"receipt.json SHA256 不一致: {rec_sha} != {expected_rec_sha}")

    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    nav_path = A20_ACCOUNT_DIR / "daily_nav.parquet"
    nav_sha = sha256_file(nav_path)
    if nav_sha != rec["files"]["daily_nav.parquet"]:
        raise ValueError("daily_nav.parquet SHA256 校验失败")

    trades_path = A20_ACCOUNT_DIR / "trades.json"
    trades_sha = sha256_file(trades_path)
    if trades_sha != rec["files"]["trades.json"]:
        raise ValueError("trades.json SHA256 校验失败")

    return {
        "receipt_sha256": rec_sha,
        "daily_nav_sha256": nav_sha,
        "trades_sha256": trades_sha,
        "actual_buys_sha256": sha256_file(ACTUAL_BUYS_PATH),
        "lot_pnl_sha256": sha256_file(LOT_PNL_PATH),
    }


def _dedupe_and_assert_unique(
    df: pd.DataFrame, key_cols: Tuple[str, ...]
) -> Tuple[pd.DataFrame, int]:
    """全字段去重并断言主键唯一（存在主键冲突即报错）。"""
    if df.empty:
        return df.copy(), 0
    raw_len = len(df)
    deduped = df.drop_duplicates().reset_index(drop=True)
    dup_removed = raw_len - len(deduped)
    if deduped.duplicated(subset=list(key_cols)).any():
        conflict = deduped[deduped.duplicated(subset=list(key_cols), keep=False)]
        raise ValueError(f"检测到主键 {key_cols} 冲突（内容不一致）: {len(conflict)} 行")
    return deduped, dup_removed


def fetch_tushare_paginated(
    client: Any,
    api_name: str,
    ts_code: str,
    start_date: str,
    end_date: str,
    limit: int = 2000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """按 limit + offset 循环翻页直至空表，返回全字段去重后的 DataFrame 与统计。"""
    pages: List[pd.DataFrame] = []
    offset = 0
    page_count = 0
    raw_rows = 0
    while True:
        chunk = client.query(
            api_name,
            ts_code=ts_code,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            offset=offset,
        )
        page_count += 1
        if chunk is None or chunk.empty:
            break
        raw_rows += len(chunk)
        pages.append(chunk)
        offset += min(len(chunk), limit)

    combined = pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()
    deduped, dup_removed = _dedupe_and_assert_unique(combined, ("ts_code", "trade_date"))
    if not deduped.empty:
        deduped["trade_date"] = deduped["trade_date"].astype(str)
        deduped = deduped.sort_values("trade_date").reset_index(drop=True)
    meta = {
        "api_name": api_name,
        "ts_code": ts_code,
        "start_date": start_date,
        "end_date": end_date,
        "limit": limit,
        "pages_fetched": page_count,
        "raw_rows": raw_rows,
        "dedup_removed": dup_removed,
        "unique_rows": len(deduped),
    }
    return deduped, meta


def _yearly_ranges(start_date: str, end_date: str) -> List[Tuple[str, str]]:
    """生成年度切分区间列表。"""
    y0, y1 = int(start_date[:4]), int(end_date[:4])
    ranges: List[Tuple[str, str]] = []
    for y in range(y0, y1 + 1):
        s = start_date if y == y0 else f"{y}0101"
        e = end_date if y == y1 else f"{y}1231"
        ranges.append((s, e))
    return ranges


def fetch_etf_with_yearly_check(
    client: Any,
    api_name: str,
    ts_code: str,
    start_date: str,
    end_date: str,
    limit: int = 2000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """全区间分页拉取，并与按年分段分页拉取结果做行数与日期集合相等断言。"""
    full_df, full_meta = fetch_tushare_paginated(
        client, api_name, ts_code, start_date, end_date, limit=limit
    )
    yearly_parts: List[pd.DataFrame] = []
    for s_date, e_date in _yearly_ranges(start_date, end_date):
        part, _ = fetch_tushare_paginated(client, api_name, ts_code, s_date, e_date, limit=limit)
        if not part.empty:
            yearly_parts.append(part)
    yearly_all = pd.concat(yearly_parts, ignore_index=True) if yearly_parts else pd.DataFrame()
    yearly_df, _ = _dedupe_and_assert_unique(yearly_all, ("ts_code", "trade_date"))

    if len(full_df) != len(yearly_df):
        raise ValueError(
            f"{api_name} {ts_code} 全区间({len(full_df)})与年度合并({len(yearly_df)})行数不等"
        )
    if set(full_df["trade_date"]) != set(yearly_df["trade_date"]):
        raise ValueError(f"{api_name} {ts_code} 全区间与年度合并日期集合不一致")

    full_meta["yearly_check_rows"] = len(yearly_df)
    full_meta["yearly_check_passed"] = True
    return full_df, full_meta


def build_etf_frame(
    daily_df: pd.DataFrame,
    adj_df: pd.DataFrame,
    required_start: str = ANCHOR_DATE,
    required_end: str = EXT_END_DATE,
) -> pd.DataFrame:
    """合并 fund_daily 与 fund_adj，计算复权价并校验正有限性、覆盖度与无除权断崖。"""
    daily_clean, _ = _dedupe_and_assert_unique(daily_df, ("ts_code", "trade_date"))
    adj_clean, _ = _dedupe_and_assert_unique(adj_df, ("ts_code", "trade_date"))
    daily_clean["trade_date"] = daily_clean["trade_date"].astype(str)
    adj_clean["trade_date"] = adj_clean["trade_date"].astype(str)

    merged = daily_clean.merge(
        adj_clean[["ts_code", "trade_date", "adj_factor"]],
        on=["ts_code", "trade_date"],
        how="left",
        validate="one_to_one",
    ).sort_values("trade_date").reset_index(drop=True)

    for col in ("open", "high", "low", "close", "adj_factor"):
        vals = pd.to_numeric(merged[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals).all() or (vals <= 0).any():
            raise ValueError(f"ETF 字段 {col} 存在缺失/非有限/非正值")
        merged[col] = vals

    merged["open_adj"] = merged["open"] * merged["adj_factor"]
    merged["close_adj"] = merged["close"] * merged["adj_factor"]
    ret_adj = merged["close_adj"].pct_change().dropna()
    max_abs_ret = float(ret_adj.abs().max()) if not ret_adj.empty else 0.0
    if max_abs_ret >= 0.20:
        raise ValueError(f"检测到异常复权涨跌幅断崖: max_abs_ret={max_abs_ret:.4f}")

    min_d, max_d = str(merged["trade_date"].iloc[0]), str(merged["trade_date"].iloc[-1])
    if min_d > required_start or max_d < required_end:
        raise ValueError(f"ETF 日期覆盖不足: [{min_d}, {max_d}] vs [{required_start}, {required_end}]")
    return merged


def fetch_and_cache_all_etfs(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, Any]:
    """拉取三只场内现货 ETF 数据并写入隔离目录与 fetch_receipt.json。"""
    from dotenv import load_dotenv
    from src.lazybull.data import TushareClient

    load_dotenv(ROOT / ".env")
    etf_dir = out_dir / "etf_inputs"
    etf_dir.mkdir(parents=True, exist_ok=True)
    client = TushareClient()
    receipt: Dict[str, Any] = {
        "fetch_window": {"start_date": ETF_FETCH_START, "end_date": ETF_FETCH_END},
        "etfs": {},
    }

    for code in ETF_CODES:
        daily_df, daily_meta = fetch_etf_with_yearly_check(
            client, "fund_daily", code, ETF_FETCH_START, ETF_FETCH_END
        )
        adj_df, adj_meta = fetch_etf_with_yearly_check(
            client, "fund_adj", code, ETF_FETCH_START, ETF_FETCH_END
        )
        merged = build_etf_frame(daily_df, adj_df)
        fname = f"{code.replace('.', '_')}.parquet"
        fpath = etf_dir / fname
        merged.to_parquet(fpath, index=False)
        receipt["etfs"][code] = {
            "name": ETF_NAMES[code],
            "file": fname,
            "sha256": sha256_file(fpath),
            "rows": len(merged),
            "min_date": str(merged["trade_date"].iloc[0]),
            "max_date": str(merged["trade_date"].iloc[-1]),
            "max_abs_daily_ret_adj": float(merged["close_adj"].pct_change().abs().max()),
            "fund_daily_meta": daily_meta,
            "fund_adj_meta": adj_meta,
        }

    receipt_path = etf_dir / "fetch_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


def load_cached_etfs(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, pd.DataFrame]:
    """从隔离缓存目录加载三只 ETF 数据并校验 SHA-256。"""
    etf_dir = out_dir / "etf_inputs"
    receipt = json.loads((etf_dir / "fetch_receipt.json").read_text(encoding="utf-8"))
    result: Dict[str, pd.DataFrame] = {}
    for code in ETF_CODES:
        info = receipt["etfs"][code]
        fpath = etf_dir / info["file"]
        if sha256_file(fpath) != info["sha256"]:
            raise ValueError(f"ETF 缓存文件 SHA256 不一致: {fpath}")
        df = pd.read_parquet(fpath)
        df["trade_date"] = df["trade_date"].astype(str)
        result[code] = df.set_index("trade_date").sort_index()
    return result


# ---- 交易成本与撮合 ----
def calc_etf_commission(notional: float) -> float:
    """计算场内现货 ETF 佣金（单笔最低 5 元，免印花税）。"""
    if notional <= 0.0:
        return 0.0
    return max(notional * COMMISSION_RATE, MIN_COMMISSION)


def calc_etf_buy(
    budget: float, open_price: float, adj_factor: float
) -> Tuple[int, float, float, float]:
    """按整手 100 份 + 5bp 滑点 + 5 元最低佣金计算 ETF 买入。

    返回 ``(shares, adj_shares, total_cost_fee, cash_left)``。
    """
    if budget <= 0.0 or open_price <= 0.0 or adj_factor <= 0.0:
        return 0, 0.0, 0.0, max(budget, 0.0)
    exec_price = open_price * (1.0 + SLIPPAGE_RATE)
    max_lots = int(budget // (exec_price * ETF_LOT_SIZE))
    while max_lots > 0:
        shares = max_lots * ETF_LOT_SIZE
        gross = shares * exec_price
        comm = calc_etf_commission(gross)
        if gross + comm <= budget + 1e-9:
            slippage_fee = shares * open_price * SLIPPAGE_RATE
            adj_shares = shares / adj_factor
            return shares, adj_shares, comm + slippage_fee, budget - gross - comm
        max_lots -= 1
    return 0, 0.0, 0.0, budget


def calc_etf_sell(adj_shares: float, open_price: float, adj_factor: float) -> Tuple[float, float]:
    """计算 ETF 卖出净回款与总交易摩擦（免征印花税，5 元最低佣金 + 5bp 滑点）。"""
    if adj_shares <= 0.0:
        return 0.0, 0.0
    shares = adj_shares * adj_factor
    gross_mid = shares * open_price
    exec_gross = shares * open_price * (1.0 - SLIPPAGE_RATE)
    comm = calc_etf_commission(exec_gross)
    slippage_fee = gross_mid * SLIPPAGE_RATE
    stamp = exec_gross * ETF_STAMP_TAX
    net_proceeds = max(exec_gross - comm - stamp, 0.0)
    return net_proceeds, comm + slippage_fee + stamp


def calc_stock_rebalance_fee(notional: float, is_sell: bool) -> float:
    """计算 A 股腿再平衡交易摩擦（佣金最低 5 元 + 滑点 + 卖出印花税）。"""
    if notional <= 0.0:
        return 0.0
    comm = max(notional * COMMISSION_RATE, MIN_COMMISSION)
    slip = notional * SLIPPAGE_RATE
    stamp = notional * STOCK_STAMP_TAX if is_sell else 0.0
    return comm + slip + stamp


# ---- 绩效与分块自举 ----
def compute_curve_metrics(
    dates: pd.Series, values: pd.Series, start_date: str, end_date: str
) -> Dict[str, float]:
    """计算单条净值曲线的自然日年化、252 日年化、MDD、Sharpe 与期末总资产。"""
    mask = (dates >= start_date) & (dates <= end_date)
    sub_d = dates[mask].reset_index(drop=True)
    sub_v = values[mask].astype(float).reset_index(drop=True)
    init_v = float(sub_v.iloc[0])
    end_v = float(sub_v.iloc[-1])
    end_d = str(sub_d.iloc[-1])
    cal_cagr = calculate_annualized_return(init_v, end_v, end_d, str(sub_d.iloc[0]))
    n_intervals = max(len(sub_v) - 1, 1)
    td_cagr = ((end_v / init_v) ** (252.0 / n_intervals) - 1.0) * 100.0
    mdd = float(-(sub_v / sub_v.cummax() - 1.0).min() * 100.0)
    rets = sub_v.pct_change().dropna()
    sharpe = (
        float(rets.mean() / rets.std(ddof=1) * math.sqrt(252.0))
        if len(rets) > 1 and rets.std(ddof=1) > 0
        else 0.0
    )
    return {
        "calendar_cagr_pct": float(cal_cagr) if cal_cagr is not None else 0.0,
        "trading252_cagr_pct": float(td_cagr),
        "mdd_pct": mdd,
        "sharpe": sharpe,
        "end_value": end_v,
    }


def block_bootstrap_ci(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    stat_fn: Callable[[np.ndarray, np.ndarray], float],
    block_len: int = BOOTSTRAP_BLOCK_LEN,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """20 日分块自举，返回点估计、90% 区间与 95% 单侧上界。"""
    n = len(arr_a)
    point = float(stat_fn(arr_a, arr_b))
    if n < block_len:
        return {"point": point, "ci90_lo": point, "ci90_hi": point, "ub95": point}
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    max_start = n - block_len + 1
    samples = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        samples[b] = stat_fn(arr_a[idx], arr_b[idx])
    valid = samples[np.isfinite(samples)]
    if len(valid) == 0:
        return {"point": point, "ci90_lo": point, "ci90_hi": point, "ub95": point}
    return {
        "point": point,
        "ci90_lo": float(np.percentile(valid, 5)),
        "ci90_hi": float(np.percentile(valid, 95)),
        "ub95": float(np.percentile(valid, 95)),
    }


# ---- 实验 A：80/20 跨资产现货底仓硬对照 ----
def _semiannual_rebalance_exec_dates(dates: List[str]) -> set:
    """返回每半年末 T0 信号后的下一个交易日（1 月 / 7 月首个交易日，2019 起）。"""
    exec_dates = set()
    for i in range(1, len(dates)):
        prev_ym = dates[i - 1][:6]
        curr_ym = dates[i][:6]
        if prev_ym != curr_ym and curr_ym[4:6] in ("01", "07") and curr_ym >= "201901":
            exec_dates.add(dates[i])
    return exec_dates


def _rebalance_day(
    a_val: float,
    etf_adj_shares: Dict[str, float],
    cash: float,
    etf_weights: Dict[str, float],
    a_weight: float,
    etf_map: Dict[str, pd.DataFrame],
    trade_date: str,
) -> Tuple[float, Dict[str, float], float, float]:
    """在再平衡执行日开盘按目标权重调整 A 腿与 ETF 腿并扣除真实摩擦。"""
    etf_open_vals = {
        code: adj_sh * float(etf_map[code].loc[trade_date, "open_adj"])
        for code, adj_sh in etf_adj_shares.items()
    }
    total_open = a_val + sum(etf_open_vals.values()) + cash
    fee_sum = 0.0

    # 1. 调整 A 股腿
    target_a = total_open * a_weight
    diff_a = target_a - a_val
    if diff_a < -1.0:
        sell_amt = -diff_a
        fee = calc_stock_rebalance_fee(sell_amt, is_sell=True)
        a_val -= sell_amt
        cash += sell_amt - fee
        fee_sum += fee
    elif diff_a > 1.0:
        fee = calc_stock_rebalance_fee(diff_a, is_sell=False)
        a_val += diff_a
        cash -= diff_a + fee
        fee_sum += fee

    # 2. 先卖超配 ETF 释放现金，再买低配 ETF
    new_shares = dict(etf_adj_shares)
    for code, w in etf_weights.items():
        row = etf_map[code].loc[trade_date]
        open_p, adj_f = float(row["open"]), float(row["adj_factor"])
        cur_val = new_shares.get(code, 0.0) * float(row["open_adj"])
        diff = total_open * w - cur_val
        if diff < -open_p * ETF_LOT_SIZE:
            sell_lots = int((-diff) // (open_p * ETF_LOT_SIZE))
            sell_adj = min(sell_lots * ETF_LOT_SIZE / adj_f, new_shares[code])
            proceeds, fee = calc_etf_sell(sell_adj, open_p, adj_f)
            new_shares[code] -= sell_adj
            cash += proceeds
            fee_sum += fee

    for code, w in etf_weights.items():
        row = etf_map[code].loc[trade_date]
        open_p, adj_f = float(row["open"]), float(row["adj_factor"])
        cur_val = new_shares.get(code, 0.0) * float(row["open_adj"])
        diff = total_open * w - cur_val
        buy_budget = min(max(diff, 0.0), max(cash, 0.0))
        if buy_budget >= open_p * ETF_LOT_SIZE:
            _, add_adj, fee, left = calc_etf_buy(buy_budget, open_p, adj_f)
            new_shares[code] = new_shares.get(code, 0.0) + add_adj
            cash = cash - buy_budget + left
            fee_sum += fee

    return a_val, new_shares, cash, fee_sum


def simulate_allocation_curve(
    nav_df: pd.DataFrame,
    etf_map: Dict[str, pd.DataFrame],
    a_weight: float,
    etf_weights: Dict[str, float],
    rebalance_semiannual: bool,
) -> Tuple[pd.DataFrame, float]:
    """模拟同本金 100 万元的 A2.0 + 现金/ETF 组合逐日总资产曲线。"""
    dates = nav_df["trade_date"].astype(str).tolist()
    a_nav = nav_df["nav"].astype(float).tolist()
    reb_dates = _semiannual_rebalance_exec_dates(dates) if rebalance_semiannual else set()

    a_val = INITIAL_CAPITAL * a_weight
    cash = INITIAL_CAPITAL * (1.0 - a_weight)
    etf_adj_shares: Dict[str, float] = {code: 0.0 for code in etf_weights}
    total_fees = 0.0
    records: List[Dict[str, Any]] = []

    for i, d in enumerate(dates):
        if i > 0:
            a_ret = a_nav[i] / a_nav[i - 1] - 1.0
            a_val *= 1.0 + a_ret
        if i == 1 and etf_weights:
            # 20181127 开盘建仓 ETF，与 A2.0 首笔成交日对齐
            init_cash = cash
            for code, w in etf_weights.items():
                budget = INITIAL_CAPITAL * w
                row = etf_map[code].loc[d]
                _, add_adj, fee, left = calc_etf_buy(
                    min(budget, init_cash), float(row["open"]), float(row["adj_factor"])
                )
                etf_adj_shares[code] = add_adj
                init_cash = init_cash - min(budget, init_cash) + left
                total_fees += fee
            cash = init_cash
        elif d in reb_dates:
            a_val, etf_adj_shares, cash, fee = _rebalance_day(
                a_val, etf_adj_shares, cash, etf_weights, a_weight, etf_map, d
            )
            total_fees += fee

        etf_val = sum(
            sh * float(etf_map[c].loc[d, "close_adj"]) for c, sh in etf_adj_shares.items()
        )
        records.append({"trade_date": d, "total_value": a_val + etf_val + cash})

    return pd.DataFrame(records), total_fees


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """计算 Pearson 相关系数（常数序列返回 NaN）。"""
    if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _compute_exp_a_correlations(
    nav_df: pd.DataFrame, etf_map: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """计算防守 ETF 及 50/50 债金组合与 A2.0 的三口径相关系数及 20 日分块自举区间。"""
    dates = nav_df["trade_date"].astype(str)
    a_ret = nav_df["total_value"].astype(float).pct_change().iloc[1:].to_numpy()
    d_ret = dates.iloc[1:].tolist()

    etf_rets: Dict[str, np.ndarray] = {}
    for code in ETF_CODES:
        s = etf_map[code].loc[dates, "close_adj"].astype(float).pct_change().iloc[1:].to_numpy()
        etf_rets[code] = s
    etf_rets["BG_50_50"] = 0.5 * etf_rets["511010.SH"] + 0.5 * etf_rets["518880.SH"]

    rows: List[Dict[str, Any]] = []
    down_mask = a_ret < 0.0
    n_blocks = len(a_ret) // 20
    a_20d = np.array([np.prod(1.0 + a_ret[k * 20:(k + 1) * 20]) - 1.0 for k in range(n_blocks)])

    for label, r_e in etf_rets.items():
        e_20d = np.array([np.prod(1.0 + r_e[k * 20:(k + 1) * 20]) - 1.0 for k in range(n_blocks)])
        modes = (
            ("daily_full", a_ret, r_e, BOOTSTRAP_BLOCK_LEN),
            ("rebalance_20d", a_20d, e_20d, 5),
            ("a20_down_days", a_ret[down_mask], r_e[down_mask], BOOTSTRAP_BLOCK_LEN),
        )
        for mode_name, x_arr, y_arr, blk in modes:
            ci = block_bootstrap_ci(x_arr, y_arr, _safe_corr, block_len=blk)
            rows.append(
                {
                    "asset": label,
                    "mode": mode_name,
                    "n_obs": len(x_arr),
                    "corr": ci["point"],
                    "ci90_lo": ci["ci90_lo"],
                    "ci90_hi": ci["ci90_hi"],
                    "ub95": ci["ub95"],
                    "date_start": d_ret[0],
                    "date_end": d_ret[-1],
                }
            )
    return pd.DataFrame(rows)


def run_experiment_a(
    nav_df: pd.DataFrame, etf_map: Dict[str, pd.DataFrame], out_dir: Path
) -> Dict[str, pd.DataFrame]:
    """执行实验 A 并落盘 3 张 CSV 产物。"""
    configs = (
        ("A100", 1.0, {}, False),
        ("A80_CASH20_DRIFT", 0.8, {}, False),
        ("A80_CASH20_REB6M", 0.8, {}, True),
        ("A80_BOND20_REB6M", 0.8, {"511010.SH": 0.2}, True),
        ("A80_BOND10Y20_REB6M", 0.8, {"511260.SH": 0.2}, True),
        ("A80_BG20_DRIFT", 0.8, {"511010.SH": 0.1, "518880.SH": 0.1}, False),
        ("A80_BG20_REB6M", 0.8, {"511010.SH": 0.1, "518880.SH": 0.1}, True),
    )
    alloc_rows: List[Dict[str, Any]] = []
    for name, a_w, e_w, reb in configs:
        if name == "A100":
            curve = nav_df[["trade_date", "total_value"]].copy()
            fees = 0.0
        else:
            curve, fees = simulate_allocation_curve(nav_df, etf_map, a_w, e_w, reb)
        for win_name, end_d in (("main", MAIN_END_DATE), ("extended", EXT_END_DATE)):
            m = compute_curve_metrics(curve["trade_date"], curve["total_value"], START_DATE, end_d)
            alloc_rows.append({"curve": name, "window": win_name, "extra_fees": fees, **m})

    alloc_df = pd.DataFrame(alloc_rows)
    alloc_df.to_csv(out_dir / "exp_a_asset_allocation_comparison.csv", index=False)

    # 危机窗口 ETF 收益
    nav_idx = nav_df.set_index("trade_date")["total_value"].astype(float)
    crisis_rows: List[Dict[str, Any]] = []
    for w_name, s_d, e_d in CRISIS_WINDOWS:
        a_ret = float(nav_idx.loc[e_d] / nav_idx.loc[s_d] - 1.0) * 100.0
        crisis_rows.append(
            {"window": w_name, "start": s_d, "end": e_d, "asset": "A2.0", "ret_pct": a_ret}
        )
        r_map: Dict[str, float] = {}
        for code in ETF_CODES:
            p_end = float(etf_map[code].loc[e_d, "close_adj"])
            p_start = float(etf_map[code].loc[s_d, "close_adj"])
            r = (p_end / p_start - 1.0) * 100.0
            r_map[code] = r
            crisis_rows.append(
                {"window": w_name, "start": s_d, "end": e_d, "asset": code, "ret_pct": r}
            )
        crisis_rows.append(
            {
                "window": w_name,
                "start": s_d,
                "end": e_d,
                "asset": "BG_50_50",
                "ret_pct": 0.5 * r_map["511010.SH"] + 0.5 * r_map["518880.SH"],
            }
        )
    crisis_df = pd.DataFrame(crisis_rows)
    crisis_df.to_csv(out_dir / "exp_a_crisis_window_etf_returns.csv", index=False)

    corr_df = _compute_exp_a_correlations(nav_df, etf_map)
    corr_df.to_csv(out_dir / "exp_a_correlations_3modes.csv", index=False)
    return {"alloc": alloc_df, "crisis": crisis_df, "corr": corr_df}


# ---- 实验 B：事前微观流动性预警 × 新仓保护 ----
def compute_vr10(ret_matrix: np.ndarray) -> float:
    """计算 10 日横截面方差比 VR_10 = Var(mean_r) / mean(Var(r_i))。"""
    if ret_matrix.ndim != 2 or ret_matrix.shape[0] < 5 or ret_matrix.shape[1] < 2:
        return float("nan")
    valid_cols = np.all(np.isfinite(ret_matrix), axis=0)
    sub = ret_matrix[:, valid_cols]
    if sub.shape[1] < 2:
        return float("nan")
    col_vars = np.var(sub, axis=0, ddof=1)
    mean_col_var = float(np.mean(col_vars))
    if mean_col_var <= 1e-16:
        return float("nan")
    ew_ret = np.mean(sub, axis=1)
    ew_var = float(np.var(ew_ret, ddof=1))
    return float(np.clip(ew_var / mean_col_var, 0.0, 1.0))


def rolling_empirical_percentile(
    series: np.ndarray, window: int = ROLLING_PCT_WINDOW
) -> np.ndarray:
    """严格只用 [T-window, T-1] 过去历史计算经验百分位（无任何未来泄漏）。"""
    n = len(series)
    out = np.full(n, np.nan, dtype=float)
    for t in range(window, n):
        curr = series[t]
        if not np.isfinite(curr):
            continue
        hist = series[t - window:t]
        hist = hist[np.isfinite(hist)]
        if len(hist) == 0:
            continue
        out[t] = float(np.mean(hist <= curr))
    return out


def _load_qualified_pools(score_root: Path) -> Dict[str, List[str]]:
    """加载 A2.0 全部封存逐日合格池股票名单。"""
    pools: Dict[str, List[str]] = {}
    for seg in sorted(score_root.iterdir()):
        fpath = seg / "full.parquet"
        if not fpath.exists():
            continue
        df = pd.read_parquet(fpath, columns=["trade_date", "ts_code"])
        df["trade_date"] = df["trade_date"].astype(str)
        for d, grp in df.groupby("trade_date", sort=False):
            pools[str(d)] = grp["ts_code"].astype(str).tolist()
    return pools


def _list_daily_files(directory: Path, start_date: str, end_date: str) -> List[Tuple[str, Path]]:
    """列出指定日期范围内的 YYYY-MM-DD.parquet 文件。"""
    items: List[Tuple[str, Path]] = []
    for p in sorted(directory.glob("*.parquet")):
        d = p.stem.replace("-", "")
        if start_date <= d <= end_date:
            items.append((d, p))
    return items


def _calc_tail_panic(active: pd.DataFrame, lim_path: Path) -> float:
    """计算当日非停牌股的跌停及准跌停（距跌停 <= 2%）占比。"""
    if len(active) == 0:
        return float("nan")
    if not lim_path.exists():
        return float((active["is_limit_down"] == 1).mean())
    lim = pd.read_parquet(lim_path, columns=["ts_code", "down_limit"])
    merged = active[["ts_code", "close", "is_limit_down"]].merge(lim, on="ts_code", how="left")
    near_ld = (merged["down_limit"] > 0) & (
        (merged["close"] - merged["down_limit"]) / merged["down_limit"] <= 0.02
    )
    return float(((merged["is_limit_down"] == 1) | near_ld).mean())


def _update_price_history(
    curr_close: Dict[str, float],
    close_hist: Dict[str, List[float]],
    ret_hist: Dict[str, List[float]],
) -> None:
    """增量更新个股 20 日复权收盘价与 10 日收益率历史窗口。"""
    for code, c_val in curr_close.items():
        if not math.isfinite(c_val) or c_val <= 0.0:
            continue
        ch = close_hist.setdefault(code, [])
        if ch:
            rh = ret_hist.setdefault(code, [])
            rh.append(c_val / ch[-1] - 1.0)
            if len(rh) > 10:
                del rh[:-10]
        ch.append(c_val)
        if len(ch) > 20:
            del ch[:-20]


def _calc_midcap_drain(
    active: pd.DataFrame, basic_path: Path, close_hist: Dict[str, List[float]]
) -> float:
    """计算 50~200 亿总市值非停牌股中收盘低于 MA20 超过 8% 的占比。"""
    if not basic_path.exists() or len(active) == 0:
        return float("nan")
    basic = pd.read_parquet(basic_path, columns=["ts_code", "total_mv"])
    mid = active[["ts_code", "close_adj"]].merge(basic, on="ts_code", how="inner")
    mid = mid[(mid["total_mv"] >= 500_000.0) & (mid["total_mv"] < 2_000_000.0)]
    if len(mid) == 0:
        return float("nan")
    drained = 0
    valid_n = 0
    for code, c_val in zip(mid["ts_code"], mid["close_adj"]):
        ch = close_hist.get(code)
        if ch and len(ch) >= 20:
            valid_n += 1
            if c_val / (sum(ch[-20:]) / 20.0) - 1.0 < -0.08:
                drained += 1
    return drained / valid_n if valid_n > 0 else float("nan")


def compute_daily_stress_series(
    clean_daily_dir: Path = CLEAN_DAILY_DIR,
    stk_limit_dir: Path = STK_LIMIT_DIR,
    daily_basic_dir: Path = DAILY_BASIC_DIR,
    score_root: Path = SCORE_ROOT,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """逐日计算三项微观冲击指标与严格无前视 S_stress(T)，并返回股票 close_adj 字典。"""
    pools = _load_qualified_pools(score_root)
    files = _list_daily_files(clean_daily_dir, WARMUP_START, MARKET_END)
    close_hist: Dict[str, List[float]] = {}
    ret_hist: Dict[str, List[float]] = {}
    daily_close_map: Dict[str, Dict[str, float]] = {}
    last_pool: List[str] = []
    rows: List[Dict[str, Any]] = []

    for d, daily_path in files:
        df = pd.read_parquet(
            daily_path,
            columns=["ts_code", "close", "close_adj", "is_st", "is_suspended", "is_limit_down"],
        )
        df["ts_code"] = df["ts_code"].astype(str)
        curr_close = dict(zip(df["ts_code"], df["close_adj"].astype(float)))
        if d >= START_DATE:
            daily_close_map[d] = curr_close

        active = df[df["is_suspended"] == 0]
        tail_panic = _calc_tail_panic(active, stk_limit_dir / daily_path.name)
        _update_price_history(curr_close, close_hist, ret_hist)
        midcap_drain = _calc_midcap_drain(active, daily_basic_dir / daily_path.name, close_hist)

        pool_codes = pools.get(d)
        if pool_codes:
            last_pool = pool_codes
        use_codes = last_pool if last_pool else active[active["is_st"] == 0]["ts_code"].tolist()
        valid_vecs = [ret_hist[c] for c in use_codes if c in ret_hist and len(ret_hist[c]) == 10]
        vr10 = compute_vr10(np.column_stack(valid_vecs)) if len(valid_vecs) >= 2 else float("nan")
        rows.append(
            {
                "trade_date": d,
                "tail_panic": tail_panic,
                "midcap_drain": midcap_drain,
                "corr_spike": vr10,
                "pool_size": len(valid_vecs),
            }
        )

    res = pd.DataFrame(rows)
    res["q1_panic"] = rolling_empirical_percentile(res["tail_panic"].to_numpy())
    res["q2_midcap"] = rolling_empirical_percentile(res["midcap_drain"].to_numpy())
    res["q3_corr"] = rolling_empirical_percentile(res["corr_spike"].to_numpy())
    res["s_stress"] = (res["q1_panic"] + res["q2_midcap"] + res["q3_corr"]) / 3.0
    res["stress_on"] = res["s_stress"] >= STRESS_THRESHOLD
    return res, daily_close_map


def _cluster_trigger_dates(dates: List[str], all_dates: List[str]) -> List[Tuple[str, str, int]]:
    """将相隔 <= 5 个交易日的触发日合并为连续日期簇。"""
    if not dates:
        return []
    pos = {d: i for i, d in enumerate(all_dates)}
    clusters: List[Tuple[str, str, int]] = []
    start_d = prev_d = dates[0]
    cnt = 1
    for d in dates[1:]:
        if pos[d] - pos[prev_d] <= 5:
            prev_d = d
            cnt += 1
        else:
            clusters.append((start_d, prev_d, cnt))
            start_d = prev_d = d
            cnt = 1
    clusters.append((start_d, prev_d, cnt))
    return clusters


def audit_stress_triggers(stress_df: pd.DataFrame, nav_df: pd.DataFrame) -> pd.DataFrame:
    """审计 20181126 ~ 20261029 期间所有 STRESS_ON 日期簇及后续 20 日表现。"""
    sub = stress_df[
        (stress_df["trade_date"] >= START_DATE) & (stress_df["trade_date"] <= EXT_END_DATE)
    ].reset_index(drop=True)
    nav_s = nav_df.set_index("trade_date")["total_value"].astype(float)
    all_dates = nav_df["trade_date"].astype(str).tolist()
    pos = {d: i for i, d in enumerate(all_dates)}

    trig_dates = sub.loc[sub["stress_on"], "trade_date"].tolist()
    clusters = _cluster_trigger_dates(trig_dates, all_dates)
    audit_rows: List[Dict[str, Any]] = []
    for c_start, c_end, n_days in clusters:
        c_sub = sub[
            (sub["trade_date"] >= c_start) & (sub["trade_date"] <= c_end) & sub["stress_on"]
        ]
        i0 = pos[c_start]
        i1 = min(pos[c_end] + 20, len(all_dates) - 1)
        i_prev = max(i0 - 20, 0)
        pre20_ret = float(nav_s.iloc[i0] / nav_s.iloc[i_prev] - 1.0) * 100.0
        post20_ret = float(nav_s.iloc[i1] / nav_s.iloc[pos[c_end]] - 1.0) * 100.0
        matched_ep = "other"
        for ep_name, ep_s, ep_e in HISTORICAL_EPISODES:
            if not (c_end < ep_s or c_start > ep_e):
                matched_ep = ep_name
                break
        audit_rows.append(
            {
                "cluster_start": c_start,
                "cluster_end": c_end,
                "trigger_days": n_days,
                "max_s_stress": float(c_sub["s_stress"].max()),
                "mean_tail_panic": float(c_sub["tail_panic"].mean()),
                "mean_midcap_drain": float(c_sub["midcap_drain"].mean()),
                "mean_corr_spike": float(c_sub["corr_spike"].mean()),
                "a20_pre20d_ret_pct": pre20_ret,
                "a20_post20d_ret_pct": post20_ret,
                "matched_episode": matched_ep,
            }
        )
    return pd.DataFrame(audit_rows)


def _extract_batch_schedules(
    actual_buys: pd.DataFrame, lot_pnl: pd.DataFrame, trades: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """按 signal_date 聚合 A2.0 rolling 真实新开仓批次的买入本金、净盈亏与退出日。"""
    ab = actual_buys[(actual_buys["arm"] == "A2.0") & (actual_buys["scope"] == "rolling")].copy()
    lp = lot_pnl[
        (lot_pnl["arm"] == "A2.0")
        & (lot_pnl["scope"] == "rolling")
        & (lot_pnl["window"] == "extended")
    ].copy()
    sell_dates: Dict[Tuple[str, str], str] = {}
    for tr in trades:
        if tr.get("action") == "sell":
            b_d = str(tr["buy_date"])[:10].replace("-", "")
            s_d = str(tr["date"])[:10].replace("-", "")
            sell_dates[(b_d, str(tr["stock"]))] = s_d

    lp["sell_date"] = [
        sell_dates.get((str(bd), str(st)), EXT_END_DATE)
        for bd, st in zip(lp["buy_date"], lp["stock"])
    ]
    sig_map = ab.groupby(["date", "stock"])["signal_date"].first().to_dict()
    lp["signal_date"] = [
        str(sig_map.get((str(bd), str(st)), str(rd)))
        for bd, st, rd in zip(lp["buy_date"], lp["stock"], lp["ranking_date"])
    ]

    batches: List[Dict[str, Any]] = []
    for sig_d, grp in lp.groupby("signal_date", sort=True):
        buy_d = str(grp["buy_date"].min())
        exit_d = str(grp["sell_date"].mode().iloc[0])
        capital_in = float((grp["buy"] + grp["fees"]).sum())
        net_pnl = float(grp["net"].sum())
        batches.append(
            {
                "signal_date": str(sig_d),
                "buy_date": buy_d,
                "exit_date": exit_d,
                "n_stocks": len(grp),
                "buy_capital": capital_in,
                "lot_net_pnl": net_pnl,
                "lot_ret": net_pnl / capital_in if capital_in > 0 else 0.0,
                "stocks": list(
                    zip(
                        grp["stock"].astype(str),
                        grp["buy"].astype(float),
                        grp["sell_date"].astype(str),
                    )
                ),
            }
        )
    return batches


def _simulate_etf_leg_daily_pnl(
    budget: float,
    buy_date: str,
    exit_date: str,
    dates: List[str],
    etf_map: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, float], float]:
    """模拟单批次缩减资金转买 50% 511010 + 50% 518880 的逐日市值差额与最终净盈亏。"""
    half = 0.5 * budget
    holdings: Dict[str, float] = {}
    cash = budget
    for code in ("511010.SH", "518880.SH"):
        row = etf_map[code].loc[buy_date]
        _, adj_sh, _, left = calc_etf_buy(half, float(row["open"]), float(row["adj_factor"]))
        holdings[code] = adj_sh
        cash = cash - half + left

    daily_val: Dict[str, float] = {}
    i0 = dates.index(buy_date)
    i1 = dates.index(exit_date)
    for idx in range(i0, i1):
        d = dates[idx]
        mv = sum(sh * float(etf_map[c].loc[d, "close_adj"]) for c, sh in holdings.items())
        daily_val[d] = mv + cash

    final_cash = cash
    for code, adj_sh in holdings.items():
        row = etf_map[code].loc[exit_date]
        proceeds, _ = calc_etf_sell(adj_sh, float(row["open"]), float(row["adj_factor"]))
        final_cash += proceeds
    daily_val[exit_date] = final_cash
    return daily_val, final_cash - budget


def _build_batch_stock_mtm(
    batch: Dict[str, Any], dates: List[str], daily_close_map: Dict[str, Dict[str, float]]
) -> Dict[str, float]:
    """用复权收盘价重构单批次在持有期内的逐日市值，并使退出日精确对齐 lot_net_pnl。"""
    buy_d, exit_d = batch["buy_date"], batch["exit_date"]
    i0, i1 = dates.index(buy_d), dates.index(exit_d)
    cap = batch["buy_capital"]
    end_val = cap + batch["lot_net_pnl"]
    raw_vals: List[float] = []
    for idx in range(i0, i1 + 1):
        d = dates[idx]
        c_map = daily_close_map.get(d, {})
        b_map = daily_close_map.get(buy_d, {})
        val = 0.0
        for st, amt, _ in batch["stocks"]:
            p0 = b_map.get(st, 0.0)
            pt = c_map.get(st, p0)
            val += amt * (pt / p0) if p0 > 0 else amt
        raw_vals.append(val)
    scale = end_val / raw_vals[-1] if raw_vals and raw_vals[-1] > 0 else 1.0
    return {dates[i0 + k]: raw_vals[k] * scale for k in range(len(raw_vals))}


def _apply_triggered_batch(
    batch: Dict[str, Any],
    dates: List[str],
    pos: Dict[str, int],
    base_vals: np.ndarray,
    etf_map: Dict[str, pd.DataFrame],
    daily_close_map: Dict[str, Dict[str, float]],
    delta_ret_b1: np.ndarray,
    delta_ret_b2: np.ndarray,
) -> Dict[str, Any]:
    """将单个触发批次的 50% 缩放差额累加到 B1/B2 收益差序列并返回批次明细。"""
    cut_budget = 0.5 * batch["buy_capital"]
    stock_mtm = _build_batch_stock_mtm(batch, dates, daily_close_map)
    etf_mtm, etf_net = _simulate_etf_leg_daily_pnl(
        cut_budget, batch["buy_date"], batch["exit_date"], dates, etf_map
    )
    i0, i1 = pos[batch["buy_date"]], pos[batch["exit_date"]]
    prev_stock = cut_budget
    prev_etf = cut_budget
    for idx in range(i0, i1 + 1):
        d = dates[idx]
        curr_stock = 0.5 * stock_mtm[d]
        curr_etf = etf_mtm[d]
        denom = base_vals[idx - 1] if idx > 0 else INITIAL_CAPITAL
        delta_ret_b1[idx] += -(curr_stock - prev_stock) / denom
        delta_ret_b2[idx] += ((curr_etf - prev_etf) - (curr_stock - prev_stock)) / denom
        prev_stock = curr_stock
        prev_etf = curr_etf

    return {
        "signal_date": batch["signal_date"],
        "buy_date": batch["buy_date"],
        "exit_date": batch["exit_date"],
        "cut_budget": cut_budget,
        "orig_lot_ret_pct": batch["lot_ret"] * 100.0,
        "b1_cash_delta_yuan": -0.5 * batch["lot_net_pnl"],
        "b2_etf_delta_yuan": etf_net - 0.5 * batch["lot_net_pnl"],
        "etf_leg_ret_pct": (etf_net / cut_budget * 100.0) if cut_budget > 0 else 0.0,
    }


def _compound_rets(rets: np.ndarray) -> pd.Series:
    """由日简单收益率序列复利生成总资产曲线。"""
    v = np.empty(len(rets), dtype=float)
    v[0] = INITIAL_CAPITAL
    for i in range(1, len(rets)):
        v[i] = v[i - 1] * (1.0 + rets[i])
    return pd.Series(v)


def simulate_new_lot_protection(
    nav_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    etf_map: Dict[str, pd.DataFrame],
    daily_close_map: Dict[str, Dict[str, float]],
    out_dir: Path,
) -> Dict[str, Any]:
    """执行实验 B 第 2 步：新仓 50% 缩放保护（B1 无息现金 / B2 50/50 债金 ETF）。"""
    actual_buys = pd.read_parquet(ACTUAL_BUYS_PATH)
    lot_pnl = pd.read_parquet(LOT_PNL_PATH)
    trades = json.loads((A20_ACCOUNT_DIR / "trades.json").read_text(encoding="utf-8"))
    batches = _extract_batch_schedules(actual_buys, lot_pnl, trades)

    stress_on_map = dict(zip(stress_df["trade_date"], stress_df["stress_on"]))
    dates = nav_df["trade_date"].astype(str).tolist()
    base_vals = nav_df["total_value"].astype(float).to_numpy()
    base_rets = np.zeros(len(dates), dtype=float)
    base_rets[1:] = base_vals[1:] / base_vals[:-1] - 1.0

    delta_ret_b1 = np.zeros(len(dates), dtype=float)
    delta_ret_b2 = np.zeros(len(dates), dtype=float)
    pos = {d: i for i, d in enumerate(dates)}
    triggered_records = [
        _apply_triggered_batch(
            b, dates, pos, base_vals, etf_map, daily_close_map, delta_ret_b1, delta_ret_b2
        )
        for b in batches
        if stress_on_map.get(b["signal_date"], False)
    ]

    b1_vals = _compound_rets(base_rets + delta_ret_b1)
    b2_vals = _compound_rets(base_rets + delta_ret_b2)
    d_ser = pd.Series(dates)
    trig_df = pd.DataFrame(triggered_records)

    def _mean_diff_ann(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(x - y) * 252.0 * 100.0)

    main_n = int((d_ser <= MAIN_END_DATE).sum())
    boot_b1 = block_bootstrap_ci(
        (base_rets + delta_ret_b1)[1:main_n], base_rets[1:main_n], _mean_diff_ann
    )
    boot_b2 = block_bootstrap_ci(
        (base_rets + delta_ret_b2)[1:main_n], base_rets[1:main_n], _mean_diff_ann
    )

    rows: List[Dict[str, Any]] = []
    for arm_name, v_ser, boot in (
        ("A100_BASE", pd.Series(base_vals), {"ci90_lo": 0.0, "ci90_hi": 0.0}),
        ("B1_STRESS_CASH50", b1_vals, boot_b1),
        ("B2_STRESS_ETF50", b2_vals, boot_b2),
    ):
        for win_name, end_d in (("main", MAIN_END_DATE), ("extended", EXT_END_DATE)):
            m = compute_curve_metrics(d_ser, v_ser, START_DATE, end_d)
            rows.append(
                {
                    "arm": arm_name,
                    "window": win_name,
                    "triggered_batches": len(trig_df),
                    "total_batches": len(batches),
                    "boot_ann_diff_ci90_lo_pp": boot["ci90_lo"],
                    "boot_ann_diff_ci90_hi_pp": boot["ci90_hi"],
                    **m,
                }
            )
    paired_df = pd.DataFrame(rows)
    paired_df.to_csv(out_dir / "exp_b_new_lot_protection_paired.csv", index=False)
    return {"paired": paired_df, "triggered": trig_df}


def run_all(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, Any]:
    """运行完整 D5 诊断流水线（离线读取已缓存 ETF）并写 verification_manifest.json。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = verify_a20_inputs()
    nav_df = pd.read_parquet(A20_ACCOUNT_DIR / "daily_nav.parquet")
    nav_df["trade_date"] = nav_df["trade_date"].astype(str)
    etf_map = load_cached_etfs(out_dir)

    exp_a = run_experiment_a(nav_df, etf_map, out_dir)
    stress_df, daily_close_map = compute_daily_stress_series()
    audit_df = audit_stress_triggers(stress_df, nav_df)
    audit_df.to_csv(out_dir / "exp_b_stress_trigger_audit.csv", index=False)
    exp_b = simulate_new_lot_protection(nav_df, stress_df, etf_map, daily_close_map, out_dir)

    outputs = [
        "etf_inputs/fetch_receipt.json",
        "exp_a_asset_allocation_comparison.csv",
        "exp_a_crisis_window_etf_returns.csv",
        "exp_a_correlations_3modes.csv",
        "exp_b_stress_trigger_audit.csv",
        "exp_b_new_lot_protection_paired.csv",
    ]
    manifest = {
        "protocol": "docs/experiments/v2_a20_diag_d5_liquidity_etf_protocol_20261217.md",
        "inputs": input_hashes,
        "outputs": {rel: sha256_file(out_dir / rel) for rel in outputs},
        "triggered_batches_detail": exp_b["triggered"].to_dict(orient="records"),
    }
    (out_dir / "verification_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"exp_a": exp_a, "audit": audit_df, "exp_b": exp_b, "manifest": manifest}


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="D5 诊断：ETF 承接与微观流动性新仓保护")
    parser.add_argument("--mode", choices=("fetch-etf", "run", "all"), default="run")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    if args.mode in ("fetch-etf", "all"):
        fetch_and_cache_all_etfs(args.out_dir)
    if args.mode in ("run", "all"):
        run_all(args.out_dir)


if __name__ == "__main__":
    main()
