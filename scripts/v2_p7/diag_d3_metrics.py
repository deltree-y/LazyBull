"""D3 排期分散诊断纯指标与偏移排期辅助模块（仅研究诊断，不入生产链路）。

复杂度豁免：阶段专用研究工具，不入生产链路（AGENTS.md §7.8）。
证据口径：历史回放证据（等级 H），不代表前向或真实日历验证。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from scripts.v2_p7.cashflow_sleeve_split.metrics import bootstrap_diff
from src.lazybull.v2.common.rules.stagger import compute_tranche_schedule
from src.lazybull.v2.hosts.paper.performance import calculate_annualized_return

MIN_FREE_NOTIONAL: float = max(25_000.0, 5.0 / 0.0001954)
CASH: int = 1_000_000
MAIN_END: str = "20251212"
EXT_END: str = "20261029"


def date_str(value: Any) -> str:
    """将 Timestamp 或日期字符串统一为 YYYYMMDD。"""
    return str(value)[:10].replace("-", "")


def configure_offset_schedule(engine: Any, dates: Sequence[pd.Timestamp], offset: int) -> None:
    """为指定偏移重置引擎分批排期表与周期锚点。

    offset == 0 时保持原生行为；offset > 0 时将调仓起点平移至 dates[offset]，
    并在 idx < offset 期间禁用空仓提前调仓，防止首日空仓把 anchor 拉回 0。
    """
    if offset < 0 or offset >= len(dates):
        raise ValueError(f"非法的起始偏移 offset={offset}，日历长度={len(dates)}")
    if offset == 0:
        return
    shifted = list(dates[offset:])
    engine._signal_dates = compute_tranche_schedule(
        shifted, engine.rebalance_freq, engine.stagger_tranches
    )
    engine._cycle_anchor_idx = offset
    engine.enable_early_rebalance_on_empty = False


def prepare_step_for_offset(
    engine: Any, day_idx: int, date: pd.Timestamp, offset: int
) -> None:
    """在单日 run_step 前按偏移相位切换空仓提前调仓开关并断言锚点。"""
    if offset == 0:
        return
    if day_idx < offset:
        engine.enable_early_rebalance_on_empty = False
        return
    if day_idx == offset:
        if engine._cycle_anchor_idx != offset:
            raise AssertionError(
                f"偏移 {offset} 到达首调仓日前 anchor 已被篡改: {engine._cycle_anchor_idx}"
            )
        if engine._signal_dates.get(date) != 0:
            raise AssertionError(f"偏移 {offset} 首调仓日 {date} 未排入批次 0")
        engine.enable_early_rebalance_on_empty = True


def compute_drawdown(nav: pd.Series, dates: pd.Series) -> tuple[float, str, str]:
    """计算最大回撤（正数表示跌幅）及对应峰谷交易日。"""
    running_max = nav.cummax()
    dd = 1.0 - nav / running_max
    bottom_pos = int(dd.idxmax())
    mdd = float(dd.iloc[bottom_pos])
    peak_pos = int(nav.iloc[: bottom_pos + 1].idxmax())
    return mdd, str(dates.iloc[peak_pos]), str(dates.iloc[bottom_pos])


def _filter_trades(
    trades: Sequence[Mapping[str, Any]], start_date: str, end_date: str
) -> list[dict[str, Any]]:
    """筛出 (start_date, end_date] 区间内实际成交记录。"""
    out = []
    for row in trades:
        day = date_str(row["date"])
        if start_date < day <= end_date:
            out.append(dict(row))
    return out


def compute_window_metrics(
    daily_rows: Sequence[Mapping[str, Any]],
    trades: Sequence[Mapping[str, Any]],
    cash_events: Sequence[Mapping[str, Any]],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """按统一自然日 365 与交易日 252 双口径核算单窗口绩效与摩擦指标。"""
    df = pd.DataFrame(daily_rows)
    df = df.loc[df["trade_date"].between(start_date, end_date)].reset_index(drop=True)
    if len(df) < 2:
        raise ValueError(f"窗口 {start_date}~{end_date} 净值行数不足: {len(df)}")
    start_eq = float(df["total_value"].iloc[0])
    end_eq = float(df["total_value"].iloc[-1])
    nav = df["total_value"].astype(float) / start_eq
    intervals = len(df) - 1
    cal_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
    cal_cagr_pct = calculate_annualized_return(start_eq, end_eq, end_date, start_date)
    if cal_cagr_pct is None or not math.isfinite(cal_cagr_pct):
        raise ValueError(f"自然日年化计算失败: {start_date}~{end_date}")
    cal_cagr = float(cal_cagr_pct) / 100.0
    trading_cagr = float((end_eq / start_eq) ** (252.0 / intervals) - 1.0)
    mdd, peak_date, bottom_date = compute_drawdown(nav, df["trade_date"])

    win_trades = _filter_trades(trades, start_date, end_date)
    buys = [t for t in win_trades if t["action"] == "buy"]
    sells = [t for t in win_trades if t["action"] == "sell"]
    buy_amounts = [float(t["amount"]) for t in buys]
    sell_amounts = [float(t["amount"]) for t in sells]
    total_fees = float(sum(float(t["cost"]) for t in win_trades))
    mean_eq = float(df["total_value"].iloc[1:].mean())
    bilateral_turnover = (
        (sum(buy_amounts) + sum(sell_amounts)) / mean_eq * (365.0 / cal_days)
        if mean_eq > 0 and cal_days > 0
        else 0.0
    )
    small_buys = sum(1 for amt in buy_amounts if amt < MIN_FREE_NOTIONAL)
    small_ratio = small_buys / len(buys) if buys else 0.0

    win_cash = [e for e in cash_events if start_date < str(e["trade_date"]) <= end_date]
    cash_scaled = sum(1 for e in win_cash if e["event"] == "scaled")
    cash_unfilled = sum(1 for e in win_cash if e["event"] == "unfilled")

    first_buy_signal = min((date_str(t["signal_date"]) for t in buys), default=None)
    first_buy_date = min((date_str(t["date"]) for t in buys), default=None)
    mean_exposure = float((df["market_value"] / df["total_value"]).iloc[1:].mean())
    return {
        "start_date": start_date,
        "end_date": end_date,
        "intervals": intervals,
        "calendar_days": cal_days,
        "start_equity": start_eq,
        "end_equity": end_eq,
        "total_return": float(end_eq / start_eq - 1.0),
        "calendar_cagr": cal_cagr,
        "trading_cagr": trading_cagr,
        "mdd": mdd,
        "peak_date": peak_date,
        "bottom_date": bottom_date,
        "mean_exposure": mean_exposure,
        "max_positions": int(df["positions"].max()),
        "total_fees": total_fees,
        "annual_bilateral_turnover": float(bilateral_turnover),
        "buy_count": len(buys),
        "sell_count": len(sells),
        "total_orders": len(win_trades),
        "small_buy_count": small_buys,
        "small_buy_ratio": float(small_ratio),
        "cash_scaled_count": cash_scaled,
        "cash_unfilled_count": cash_unfilled,
        "cash_shortage_total": cash_scaled + cash_unfilled,
        "first_buy_signal": first_buy_signal,
        "first_buy_date": first_buy_date,
    }


def paired_calendar_bootstrap(
    left_daily: Sequence[Mapping[str, Any]],
    right_daily: Sequence[Mapping[str, Any]],
    start_date: str,
    end_date: str,
    *,
    block: int = 20,
    repetitions: int = 2000,
    seed: int = 42,
    label: str = "",
) -> dict[str, Any]:
    """对同窗口两条净值曲线做 20 日循环块配对自举（同时输出 252 与 365 自然日口径）。"""
    df_l = pd.DataFrame(left_daily)
    df_r = pd.DataFrame(right_daily)
    df_l = df_l.loc[df_l["trade_date"].between(start_date, end_date)].reset_index(drop=True)
    df_r = df_r.loc[df_r["trade_date"].between(start_date, end_date)].reset_index(drop=True)
    native = bootstrap_diff(
        df_l[["trade_date", "nav"]],
        df_r[["trade_date", "nav"]],
        block=block,
        repetitions=repetitions,
        seed=seed,
        label=label,
        anchor_nav=1.0,
    )
    cal_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
    ret_l = df_l["nav"].astype(float).to_numpy()
    ret_r = df_r["nav"].astype(float).to_numpy()
    dr_l = ret_l[1:] / ret_l[:-1] - 1.0
    dr_r = ret_r[1:] / ret_r[:-1] - 1.0
    n = len(dr_l)
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    cal_diffs = np.empty(repetitions)
    for rep in range(repetitions):
        starts = rng.integers(0, n, size=n_blocks)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).reshape(-1)[:n]
        c_l = float(np.prod(1.0 + dr_l[idx]) ** (365.0 / cal_days) - 1.0)
        c_r = float(np.prod(1.0 + dr_r[idx]) ** (365.0 / cal_days) - 1.0)
        cal_diffs[rep] = c_r - c_l
    quantiles = (0.05, 0.25, 0.5, 0.75, 0.95)
    native["calendar_cagr_diff"] = {
        "mean": float(cal_diffs.mean()),
        **{f"p{int(q * 100)}": float(np.quantile(cal_diffs, q)) for q in quantiles},
        "prob_positive": float((cal_diffs > 0).mean()),
    }
    native["window"] = {"start_date": start_date, "end_date": end_date, "calendar_days": cal_days}
    return native


def summarize_dispersion(df: pd.DataFrame, window: str) -> dict[str, Any]:
    """计算 2 批 vs 4 批跨偏移离散度统计、压缩比及协议晋级判定。"""
    sub = df.loc[df["window"].eq(window)].copy()
    groups: dict[int, dict[str, float]] = {}
    for tranches in (2, 4):
        part = sub.loc[sub["stagger_tranches"].eq(tranches)]
        cagr = part["calendar_cagr"].astype(float)
        mdd = part["mdd"].astype(float)
        small_ratio = part["small_buy_ratio"].astype(float)
        groups[tranches] = {
            "count": int(len(part)),
            "cagr_mean": float(cagr.mean()),
            "cagr_median": float(cagr.median()),
            "cagr_std": float(cagr.std(ddof=1)),
            "cagr_min": float(cagr.min()),
            "cagr_max": float(cagr.max()),
            "cagr_range": float(cagr.max() - cagr.min()),
            "mdd_mean": float(mdd.mean()),
            "mdd_max": float(mdd.max()),
            "mdd_min": float(mdd.min()),
            "mdd_range": float(mdd.max() - mdd.min()),
            "small_buy_ratio_mean": float(small_ratio.mean()),
            "small_buy_ratio_max": float(small_ratio.max()),
        }
    g2, g4 = groups[2], groups[4]
    std_comp = 1.0 - g4["cagr_std"] / g2["cagr_std"] if g2["cagr_std"] > 0 else 0.0
    range_comp = 1.0 - g4["cagr_range"] / g2["cagr_range"] if g2["cagr_range"] > 0 else 0.0
    mdd_range_comp = 1.0 - g4["mdd_range"] / g2["mdd_range"] if g2["mdd_range"] > 0 else 0.0
    cagr_mean_diff = g4["cagr_mean"] - g2["cagr_mean"]
    mdd_mean_diff = g4["mdd_mean"] - g2["mdd_mean"]

    cond_compression = (std_comp >= 0.30) or (range_comp >= 0.30)
    cond_cagr = cagr_mean_diff >= -0.0030
    cond_mdd = mdd_mean_diff <= 0.0
    cond_small = g4["small_buy_ratio_max"] < 0.05
    passed = bool(cond_compression and cond_cagr and cond_mdd and cond_small)
    return {
        "window": window,
        "tranches_2": g2,
        "tranches_4": g4,
        "cagr_std_compression": float(std_comp),
        "cagr_range_compression": float(range_comp),
        "mdd_range_compression": float(mdd_range_comp),
        "cagr_mean_diff": float(cagr_mean_diff),
        "mdd_mean_diff": float(mdd_mean_diff),
        "criteria": {
            "compression_ge_30pct": bool(cond_compression),
            "cagr_drop_le_30bp": bool(cond_cagr),
            "mdd_not_worse": bool(cond_mdd),
            "small_buy_lt_5pct": bool(cond_small),
            "all_passed": passed,
        },
        "recommendation": "promote_4_tranches_candidate" if passed else "keep_2_tranches",
    }
