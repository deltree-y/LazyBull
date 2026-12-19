# -*- coding: utf-8 -*-
"""E3 协议全离线物理回放入口：6 臂 × 2 档本金（12 本物理账）与守恒验收。"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v2_p7.a20_size_concentration_run import sources  # noqa: E402
from scripts.v2_p7.buffer_native_replay import (  # noqa: E402
    engine_kwargs,
    initialize_driver,
    plain,
)
from scripts.v2_p7.diag_d5_liquidity_and_etf import block_bootstrap_ci  # noqa: E402
from scripts.v2_p7.e3_etf_physical_account import (  # noqa: E402
    ETF_FROZEN_SHA256,
    FROZEN_ARMS,
    ArmSpec,
    JointRebalanceCoordinator,
    PhysicalEtfBook,
    RebalanceAwareStockEngine,
    load_and_verify_etf_quotes,
    sha256_file,
    validate_joint_physical_account,
)
from scripts.v2_p7.run_buffer_native import cash_anchor  # noqa: E402
from src.lazybull.paper.performance import calculate_annualized_return  # noqa: E402

OUT_DIR = ROOT / "data/reports/v2_a20_etf_physical_20261218"
ETF_DIR = ROOT / "data/reports/v2_a20_diag_d5_20261217/etf_inputs"
D5_CMP_CSV = ROOT / "data/reports/v2_a20_diag_d5_20261217/exp_a_asset_allocation_comparison.csv"
BASE_ACC_ROOT = ROOT / "data/reports/v2_a_industry_macd_clock_20261207/accounts/rolling/full"

CAPITALS: Tuple[int, ...] = (1_000_000, 2_000_000)
ANCHOR_DATE, START_DATE, MAIN_END, EXT_END = "20181123", "20181126", "20251212", "20261029"
CRISIS_START, CRISIS_END = "20230508", "20240205"
CALENDAR_YEARS = tuple(range(2019, 2027))


def _build_stock_engine(
    schedule: Any, ranked: Dict[str, List[Tuple[str, float]]],
    stock_capital: float, rebalance_hook: Any,
) -> RebalanceAwareStockEngine:
    from account_sources import market_piece, quarter

    kwargs = engine_kwargs(ROOT, ranked, int(round(stock_capital)), False)
    kwargs["initial_capital"] = float(stock_capital)
    engine = RebalanceAwareStockEngine(
        **kwargs, corporate_book=schedule.book, rebalance_hook=rebalance_hook,
    )
    frame, indexes = market_piece(quarter(schedule.days[0]))
    initialize_driver(engine, schedule.dates, frame, indexes)
    init_ts = pd.Timestamp(schedule.anchor)
    engine.native_corporate.before_day(engine, init_ts)
    engine.native_corporate.after_day(engine, init_ts)
    row, state = cash_anchor(schedule.anchor, stock_capital)
    engine.research_daily.append(row)
    engine.research_states.append(state)
    return engine


def _anchor_joint_row(
    anchor: str, stock_cap: float, etf_cap: float, etf_codes: Tuple[str, ...]
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "trade_date": anchor, "total_value": float(stock_cap + etf_cap), "nav": 1.0,
        "stock_total_value": float(stock_cap), "stock_cash": float(stock_cap),
        "stock_market_value": 0.0, "stock_receivable": 0.0, "stock_buy_amount": 0.0,
        "stock_sell_amount": 0.0, "stock_fees": 0.0, "stock_div_cash": 0.0, "stock_positions": 0,
        "etf_total_value": float(etf_cap), "etf_cash": float(etf_cap), "etf_market_value": 0.0,
        "etf_buy_amount": 0.0, "etf_sell_amount": 0.0, "etf_fees": 0.0, "etf_div_cash": 0.0,
        "transfer_in_stock": 0.0, "transfer_in_etf": 0.0,
    }
    for code in etf_codes:
        row[f"etf_shares_{code.replace('.', '_')}"] = 0
    return row


def _day_joint_row(
    trade_date: str, stock_row: Mapping[str, Any], etf_book: PhysicalEtfBook,
    close_prices: Mapping[str, float], etf_trades_day: List[Dict[str, Any]],
    etf_div_cash: float, transfer_in_stock: float, initial_capital: float,
) -> Dict[str, Any]:
    etf_mkt = etf_book.market_value(close_prices)
    etf_tot = etf_book.cash + etf_mkt
    stock_tot = float(stock_row["total_value"])
    tot = stock_tot + etf_tot
    row: Dict[str, Any] = {
        "trade_date": trade_date, "total_value": tot, "nav": tot / initial_capital,
        "stock_total_value": stock_tot, "stock_cash": float(stock_row["cash"]),
        "stock_market_value": float(stock_row["market_value"]),
        "stock_receivable": float(stock_row["receivable"]),
        "stock_buy_amount": float(stock_row["buy_amount"]),
        "stock_sell_amount": float(stock_row["sell_amount"]),
        "stock_fees": float(stock_row["fees"]), "stock_div_cash": 0.0,
        "stock_positions": int(stock_row["positions"]),
        "etf_total_value": etf_tot, "etf_cash": float(etf_book.cash), "etf_market_value": etf_mkt,
        "etf_buy_amount": sum(float(t["amount"]) for t in etf_trades_day if t["action"] == "buy"),
        "etf_sell_amount": sum(float(t["amount"]) for t in etf_trades_day if t["action"] == "sell"),
        "etf_fees": sum(float(t["fee"]) for t in etf_trades_day),
        "etf_div_cash": float(etf_div_cash),
        "transfer_in_stock": float(transfer_in_stock),
        "transfer_in_etf": float(-transfer_in_stock),
    }
    for code in etf_book.codes:
        row[f"etf_shares_{code.replace('.', '_')}"] = int(etf_book.shares[code])
    return row


def run_single_arm(
    capital: int, arm: ArmSpec, ranked: Dict[str, List[Tuple[str, float]]],
    schedule: Any, etf_quotes: Mapping[str, pd.DataFrame], out_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]], PhysicalEtfBook]:
    """运行单本物理双桶账户并强制执行守恒校验。"""
    stock_cap = round(capital * arm.w_a, 2)
    etf_cap = round(capital - stock_cap, 2)
    etf_codes = tuple(arm.etf_weights().keys())
    etf_book = PhysicalEtfBook(etf_cap, etf_codes)
    coord = JointRebalanceCoordinator(arm, etf_book, etf_quotes, schedule.days[0])
    hook = coord.on_before_stock_buys if arm.rebalance_semiannual else None
    engine = _build_stock_engine(schedule, ranked, stock_cap, hook)
    rows = [_anchor_joint_row(schedule.anchor, stock_cap, etf_cap, etf_codes)]
    prev_day: Optional[str] = schedule.anchor
    for day in schedule.days:
        offset = len(etf_book.trades)
        coord.on_day_start(day, prev_day)
        schedule.drive(engine, [day])
        rows.append(
            _day_joint_row(
                day, engine.research_daily[-1], etf_book, coord.prices(day, "close"),
                etf_book.trades[offset:], coord.today_etf_div_cash,
                coord.today_transfer_in_stock, float(capital),
            )
        )
        prev_day = day
    daily_df = pd.DataFrame(rows)
    corp_paid = engine.native_corporate.payload()["cash_paid_by_day"]
    daily_df["stock_div_cash"] = daily_df["trade_date"].map(lambda d: float(corp_paid.get(d, 0.0)))
    val = validate_joint_physical_account(
        daily_df, engine.research_states, etf_codes, float(capital)
    )
    if not val["valid"]:
        raise AssertionError(f"物理守恒校验失败 {capital} {arm.arm_id}: {val['violations'][:3]}")
    val.update(
        etf_trade_count=len(etf_book.trades), etf_corp_event_count=len(etf_book.corporate_events),
        etf_total_fees=float(daily_df["etf_fees"].sum()),
        stock_total_fees=float(daily_df["stock_fees"].sum()),
        rebalance_events=len(coord.transfers_log),
    )
    acc_dir = out_dir / "accounts" / str(capital) / arm.arm_id
    acc_dir.mkdir(parents=True, exist_ok=True)
    daily_df.to_parquet(acc_dir / "daily_joint_nav.parquet", index=False)
    return daily_df, val, [{"capital": capital, **r} for r in coord.transfers_log], etf_book


def compute_segment_metrics(
    df: pd.DataFrame, start_date: str, end_date: str, anchor_date: Optional[str] = None
) -> Dict[str, float]:
    """计算指定时间窗的自然日年化、252 日年化、区间收益、MDD、Sharpe 与期末资产。"""
    sub = df[
        (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
    ].reset_index(drop=True)
    if anchor_date is not None:
        init_v = float(df[df["trade_date"] <= anchor_date]["total_value"].iloc[-1])
        vals = pd.concat([pd.Series([init_v]), sub["total_value"].astype(float)], ignore_index=True)
    else:
        init_v = float(sub["total_value"].iloc[0])
        vals = sub["total_value"].astype(float).reset_index(drop=True)
    end_v, end_d = float(sub["total_value"].iloc[-1]), str(sub["trade_date"].iloc[-1])
    cal_cagr = calculate_annualized_return(init_v, end_v, end_d, str(sub["trade_date"].iloc[0]))
    n_int = max(len(sub) - (0 if anchor_date else 1), 1)
    rets = vals.pct_change().dropna()
    sharpe = (
        float(rets.mean() / rets.std(ddof=1) * math.sqrt(252.0))
        if len(rets) > 1 and rets.std(ddof=1) > 0 else 0.0
    )
    return {
        "start_value": init_v, "end_value": end_v,
        "total_return_pct": (end_v / init_v - 1.0) * 100.0,
        "calendar_cagr_pct": float(cal_cagr) if cal_cagr is not None else 0.0,
        "trading252_cagr_pct": ((end_v / init_v) ** (252.0 / n_int) - 1.0) * 100.0,
        "mdd_pct": float(-(vals / vals.cummax() - 1.0).min() * 100.0),
        "sharpe": sharpe, "n_days": len(sub),
    }


def build_capital_metrics_table(arm_dfs: Mapping[str, pd.DataFrame], capital: int) -> pd.DataFrame:
    segments: List[Tuple[str, str, str, Optional[str]]] = [
        ("main", START_DATE, MAIN_END, ANCHOR_DATE),
        ("extended", START_DATE, EXT_END, ANCHOR_DATE),
        ("crisis_20230508_20240205", CRISIS_START, CRISIS_END, None),
        *[(f"year_{y}", f"{y}0101", f"{y}1231", f"{y - 1}1231") for y in CALENDAR_YEARS],
    ]
    rows: List[Dict[str, Any]] = []
    for arm in FROZEN_ARMS:
        df = arm_dfs[arm.arm_id]
        for seg_name, s_d, e_d, anc in segments:
            m = compute_segment_metrics(df, s_d, e_d, anc)
            rows.append(
                {
                    "capital": capital, "arm": arm.arm_id, "segment": seg_name,
                    "etf_total_fees": float(df["etf_fees"].sum()),
                    "stock_total_fees": float(df["stock_fees"].sum()), **m,
                }
            )
    return pd.DataFrame(rows)


def _boot_delta_cagr(r_cand: np.ndarray, r_ref: np.ndarray) -> float:
    n = len(r_cand)
    return (
        (float(np.prod(1.0 + r_cand)) ** (252.0 / n) - float(np.prod(1.0 + r_ref)) ** (252.0 / n))
        * 100.0
    )


def _boot_delta_sharpe(r_cand: np.ndarray, r_ref: np.ndarray) -> float:
    sd_c, sd_r = r_cand.std(ddof=1), r_ref.std(ddof=1)
    sc = float(r_cand.mean() / sd_c * math.sqrt(252.0)) if sd_c > 0 else 0.0
    sr = float(r_ref.mean() / sd_r * math.sqrt(252.0)) if sd_r > 0 else 0.0
    return sc - sr


def compute_paired_bootstrap(
    arm_dfs_by_cap: Mapping[int, Mapping[str, pd.DataFrame]]
) -> Dict[str, Any]:
    pairs = (
        ("PHYS_80_10Y10_AU10_REB", "PHYS_80_CASH20_REB"),
        ("PHYS_80_10Y10_AU10_REB", "PHYS_A100"),
        ("PHYS_85_10Y75_AU75_REB", "PHYS_80_CASH20_REB"),
        ("PHYS_85_10Y75_AU75_REB", "PHYS_A100"),
        ("PHYS_80_10Y10_AU10_REB", "PHYS_80_10Y10_AU10_DRIFT"),
    )
    out: Dict[str, Any] = {}
    for cap, dfs in arm_dfs_by_cap.items():
        cap_out: Dict[str, Any] = {}
        for win_name, end_d in (("main", MAIN_END), ("extended", EXT_END)):
            win_out: Dict[str, Any] = {}
            for cand, ref in pairs:
                df_c, df_r = dfs[cand], dfs[ref]
                rc = df_c.loc[df_c["trade_date"] <= end_d, "total_value"].pct_change().dropna()
                rr = df_r.loc[df_r["trade_date"] <= end_d, "total_value"].pct_change().dropna()
                win_out[f"{cand}_vs_{ref}"] = {
                    "delta_cagr252_pp": block_bootstrap_ci(
                        rc.to_numpy(), rr.to_numpy(), _boot_delta_cagr
                    ),
                    "delta_sharpe": block_bootstrap_ci(
                        rc.to_numpy(), rr.to_numpy(), _boot_delta_sharpe
                    ),
                }
            cap_out[win_name] = win_out
        out[str(cap)] = cap_out
    return out


def build_d5_tracking_table(arm_dfs_1m: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    d5 = pd.read_csv(D5_CMP_CSV)
    rows: List[Dict[str, Any]] = []
    for win_name, end_d in (("main", MAIN_END), ("extended", EXT_END)):
        d5_row = d5[(d5["curve"] == "A80_BG20_REB6M") & (d5["window"] == win_name)].iloc[0]
        for arm_id in ("PHYS_80_5Y10_AU10_REB", "PHYS_80_10Y10_AU10_REB"):
            m = compute_segment_metrics(arm_dfs_1m[arm_id], START_DATE, end_d, ANCHOR_DATE)
            rows.append(
                {
                    "window": win_name, "physical_arm": arm_id, "d5_ideal_curve": "A80_BG20_REB6M",
                    "phys_calendar_cagr_pct": m["calendar_cagr_pct"],
                    "d5_calendar_cagr_pct": float(d5_row["calendar_cagr_pct"]),
                    "diff_cagr_pp": m["calendar_cagr_pct"] - float(d5_row["calendar_cagr_pct"]),
                    "phys_mdd_pct": m["mdd_pct"], "d5_mdd_pct": float(d5_row["mdd_pct"]),
                    "diff_mdd_pp": m["mdd_pct"] - float(d5_row["mdd_pct"]),
                    "phys_sharpe": m["sharpe"], "d5_sharpe": float(d5_row["sharpe"]),
                    "phys_end_value": m["end_value"], "d5_end_value": float(d5_row["end_value"]),
                }
            )
    return pd.DataFrame(rows)


def verify_a100_baseline_exact(
    arm_dfs_by_cap: Mapping[int, Mapping[str, pd.DataFrame]]
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for cap in CAPITALS:
        ref = pd.read_parquet(BASE_ACC_ROOT / f"cash_{cap}" / "daily_nav.parquet")
        phys = arm_dfs_by_cap[cap]["PHYS_A100"]
        ref_m = float(ref.loc[ref["trade_date"] == MAIN_END, "total_value"].iloc[0])
        phys_m = float(phys.loc[phys["trade_date"] == MAIN_END, "total_value"].iloc[0])
        ref_e = float(ref.loc[ref["trade_date"] == EXT_END, "total_value"].iloc[0])
        phys_e = float(phys.loc[phys["trade_date"] == EXT_END, "total_value"].iloc[0])
        if abs(phys_m - ref_m) > 1e-4 or abs(phys_e - ref_e) > 1e-4:
            raise AssertionError(f"PHYS_A100 基线复现偏差 {cap}: {phys_m} vs {ref_m}")
        summary[str(cap)] = {
            "ref_main_end": ref_m, "phys_main_end": phys_m, "main_diff": phys_m - ref_m,
            "ref_ext_end": ref_e, "phys_ext_end": phys_e, "ext_diff": phys_e - ref_e,
            "exact_match": True,
        }
    return summary


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(plain(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def run_all(out_dir: Path = OUT_DIR) -> None:
    """运行协议 E3 全部 12 本物理账并输出冻结交付清单。"""
    logger.remove()
    out_dir.mkdir(parents=True, exist_ok=True)
    etf_quotes = load_and_verify_etf_quotes(ETF_DIR)
    original, _, boards, schedule = sources("rolling")
    ranked = {d: boards[d] for d in schedule.days}
    arm_dfs_by_cap: Dict[int, Dict[str, pd.DataFrame]] = {}
    all_transfers: List[Dict[str, Any]] = []
    validations: Dict[str, Any] = {}
    for cap in CAPITALS:
        arm_dfs_by_cap[cap] = {}
        for arm in FROZEN_ARMS:
            print(f"[E3] 开始回放 capital={cap} arm={arm.arm_id}", flush=True)
            df, val, transfers, _ = run_single_arm(cap, arm, ranked, schedule, etf_quotes, out_dir)
            arm_dfs_by_cap[cap][arm.arm_id] = df
            validations[f"{cap}/{arm.arm_id}"] = val
            all_transfers.extend(transfers)
            gc.collect()
        build_capital_metrics_table(arm_dfs_by_cap[cap], cap).to_csv(
            out_dir / f"metrics_{cap}.csv", index=False
        )
    aa_check = verify_a100_baseline_exact(arm_dfs_by_cap)
    pd.DataFrame(all_transfers).to_csv(out_dir / "rebalance_transfers_log.csv", index=False)
    build_d5_tracking_table(arm_dfs_by_cap[1_000_000]).to_csv(
        out_dir / "physical_vs_d5_ideal_tracking.csv", index=False
    )
    _write_json(out_dir / "paired_bootstrap_ci.json", compute_paired_bootstrap(arm_dfs_by_cap))
    _write_json(out_dir / "joint_validation_summary.json", {
        "all_valid": all(v["valid"] for v in validations.values()),
        "total_accounts": len(validations),
        "total_violations": sum(v["violation_count"] for v in validations.values()),
        "a100_exact_match": aa_check, "accounts": validations,
    })
    out_files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "freeze.json")
    _write_json(out_dir / "freeze.json", {
        "protocol": "docs/experiments/v2_a20_etf_physical_rebalance_protocol_20261218.md",
        "baseline_receipt_sha256": sha256_file(original / "receipt.json"),
        "etf_inputs_sha256": {
            c: sha256_file(ETF_DIR / fn) for c, (fn, _) in ETF_FROZEN_SHA256.items()
        },
        "code_sha256": {
            "e3_etf_physical_account.py": sha256_file(
                Path(__file__).with_name("e3_etf_physical_account.py")
            ),
            "e3_etf_physical_run.py": sha256_file(Path(__file__)),
        },
        "outputs_sha256": {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in out_files},
    })
    print("[E3] 全部 12 本物理账回放与守恒校验完成！", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    run_all(args.out_dir)


if __name__ == "__main__":
    main()
