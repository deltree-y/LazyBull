"""D3 诊断：A2.0 2 批 vs 4 批排期分散原生百万元账本配对（仅研究诊断，不入生产）。

复杂度豁免：阶段专用研究工具，不入生产链路（AGENTS.md §7.8）。
证据口径：所有读数均为历史回放证据（等级 H），不构成前向或真实日历验证。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from itertools import groupby
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "data/reports"
PRIOR = REPORTS / "v2_a_industry_macd_clock_20261207"
EIGHT = REPORTS / "v2_a20_eight_year_attribution_20261207"
REFIT = REPORTS / "v2_a20_yearend_refit_20261208"
OUT_DIR = REPORTS / "v2_a20_diag_d3_20261217"

sys.dont_write_bytecode = True
for _path in (PRIOR / "methods", EIGHT / "updates", REFIT / "accounts", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from accounts_scores import sha  # noqa: E402
from account_sources import market_piece, quarter  # noqa: E402
from accounts_run import assert_cash, drive, verify_executor  # noqa: E402
from native_books import put  # noqa: E402
from scripts.v2_p7.a20_size_concentration_run import compare_original, sources  # noqa: E402
from scripts.v2_p7.buffer_native_replay import initialize_driver  # noqa: E402
from scripts.v2_p7.diag_d3_metrics import (  # noqa: E402
    CASH,
    EXT_END,
    MAIN_END,
    MIN_FREE_NOTIONAL,
    compute_window_metrics,
    configure_offset_schedule,
    date_str,
    paired_calendar_bootstrap,
    prepare_step_for_offset,
    summarize_dispersion,
)
from scripts.v2_p7.operating_monthly_baseline import (  # noqa: E402
    OperatingBaselineEngine,
    baseline_result_payload,
    cash_anchor,
    engine_kwargs,
    validate_account,
)
from src.lazybull.v2.core.decision.sizing import compute_lot_shares  # noqa: E402

ROLLING_PATHS: tuple[tuple[int, int], ...] = (
    (2, 0),
    (2, 2),
    (2, 4),
    (2, 6),
    (2, 8),
    (4, 0),
    (4, 1),
    (4, 2),
    (4, 3),
    (4, 4),
)
ANNUAL_YEARS: tuple[str, ...] = tuple(str(y) for y in range(2019, 2027))
FRICTION_COLS: tuple[str, ...] = (
    "scope",
    "window",
    "stagger_tranches",
    "offset",
    "start_date",
    "end_date",
    "total_fees",
    "annual_bilateral_turnover",
    "buy_count",
    "sell_count",
    "total_orders",
    "small_buy_count",
    "small_buy_ratio",
    "cash_scaled_count",
    "cash_unfilled_count",
    "cash_shortage_total",
    "max_positions",
    "first_buy_signal",
    "first_buy_date",
)


class DiagnosticBaselineEngine(OperatingBaselineEngine):
    """在原生撮合外附加只读现金不足缩量/未成交旁路计数，不改写任何账户状态。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.cash_events: list[dict[str, Any]] = []
        super().__init__(*args, **kwargs)

    def _buy_stock_direct(
        self,
        date: pd.Timestamp,
        stock: str,
        target_value: float,
        signal_date: pd.Timestamp | None = None,
        requested_shares: int | None = None,
    ) -> None:
        cash_before = float(self.current_capital)
        trades_before = len(self.trades)
        cash_short = False
        trade_price = self._get_trade_price(date, stock)
        if trade_price is not None and trade_price > 0 and stock not in self.positions:
            if requested_shares is not None:
                orig_shares = max(int(requested_shares), 0)
            else:
                orig_shares = compute_lot_shares(target_value, trade_price)
            if orig_shares > 0:
                orig_amount = orig_shares * trade_price
                orig_total = orig_amount + self.cost_model.calculate_buy_cost(orig_amount)
                cash_short = orig_total > cash_before
        super()._buy_stock_direct(
            date,
            stock,
            target_value,
            signal_date=signal_date,
            requested_shares=requested_shares,
        )
        if cash_short:
            event = "scaled" if len(self.trades) > trades_before else "unfilled"
            self.cash_events.append(
                {"trade_date": date_str(date), "ts_code": stock, "event": event}
            )


def build_engine(
    market: Any, ranked: dict, stagger_tranches: int, offset: int
) -> DiagnosticBaselineEngine:
    """构造指定批次数与起始偏移的原生撮合引擎。"""
    kwargs = engine_kwargs(ROOT, ranked, CASH, False)
    kwargs["stagger_tranches"] = stagger_tranches
    engine = DiagnosticBaselineEngine(**kwargs, corporate_book=market.book)
    frame, indexes = market_piece(quarter(market.days[0]))
    initialize_driver(engine, market.dates, frame, indexes)
    init = pd.Timestamp(market.anchor)
    engine.native_corporate.before_day(engine, init)
    engine.native_corporate.after_day(engine, init)
    row, state = cash_anchor(market.anchor, CASH)
    engine.research_daily.append(row)
    engine.research_states.append(state)
    configure_offset_schedule(engine, market.dates, offset)
    assert_cash(engine, CASH)
    verify_executor(engine)
    return engine


def drive_engines_by_quarter(
    market: Any,
    engines: dict[tuple[int, int], DiagnosticBaselineEngine],
    boards: Any,
) -> dict[tuple[int, int], list[dict]]:
    """按季度分片同步推进多条路径，最大化复用季度价格缓存。"""
    absent: dict[tuple[int, int], list[dict]] = {key: [] for key in engines}
    day_index = {d: i for i, d in enumerate(market.days)}
    for _, group in groupby(market.days, key=quarter):
        span = list(group)
        for day in span:
            idx = day_index[day]
            ts = pd.Timestamp(day)
            for key, engine in engines.items():
                _, offset = key
                prepare_step_for_offset(engine, idx, ts, offset)
                absent[key].extend(drive(market, engine, [day], boards))
    return absent


def assert_account_and_offset(
    engine: DiagnosticBaselineEngine,
    market: Any,
    offset: int,
    label: str,
) -> dict[str, Any]:
    """执行资产守恒校验、首笔信号日偏移断言及槽位上限断言。"""
    payload = baseline_result_payload(engine)
    validation = validate_account(payload, CASH)
    if not validation["valid"]:
        raise ValueError(f"{label} 资产守恒校验失败: {validation['violations'][:3]}")
    buys = [t for t in payload["trades"] if t["action"] == "buy"]
    if not buys:
        raise ValueError(f"{label} 没有任何买入成交")
    first_signal = min(date_str(t["signal_date"]) for t in buys)
    first_fill = min(date_str(t["date"]) for t in buys)
    expected_signal = market.days[offset]
    if first_signal != expected_signal:
        raise AssertionError(
            f"{label} 首笔信号日不符: 实测={first_signal}, 期望={expected_signal}"
        )
    max_pos = max(int(r["positions"]) for r in payload["daily"])
    if max_pos > 20:
        raise AssertionError(f"{label} 持仓数突破 top_n=20: max_positions={max_pos}")
    return {
        "payload": payload,
        "validation": validation,
        "first_buy_signal": first_signal,
        "first_buy_date": first_fill,
        "max_positions": max_pos,
    }


def run_aa_gate(original: Path, receipt: dict, boards: Any, market: Any) -> dict[str, Any]:
    """前置必过：rolling (stagger=2, offset=0) 逐表复现硬门。"""
    stats = receipt["stats"]
    ranked = {d: boards[d] for d in market.days}
    engine = build_engine(market, ranked, stagger_tranches=2, offset=0)
    absent = drive_engines_by_quarter(market, {(2, 0): engine}, boards)[(2, 0)]
    tables = compare_original(engine, absent, original, stats)
    checked = assert_account_and_offset(engine, market, 0, "rolling_k2_off0")
    main_m = compute_window_metrics(
        checked["payload"]["daily"],
        checked["payload"]["trades"],
        engine.cash_events,
        stats["left"],
        MAIN_END,
    )
    ext_m = compute_window_metrics(
        checked["payload"]["daily"],
        checked["payload"]["trades"],
        engine.cash_events,
        stats["left"],
        EXT_END,
    )
    assert 4_831_500.0 <= main_m["end_equity"] <= 4_831_600.0, main_m["end_equity"]
    assert abs(main_m["calendar_cagr"] - 0.2504) < 0.0002, main_m["calendar_cagr"]
    assert abs(main_m["mdd"] - 0.2694) < 0.0002, main_m["mdd"]
    assert 4_970_500.0 <= ext_m["end_equity"] <= 4_970_600.0, ext_m["end_equity"]
    assert abs(ext_m["calendar_cagr"] - 0.2241) < 0.0002, ext_m["calendar_cagr"]
    print(
        f"[A/A HARD GATE PASS] 10 张表逐字段一致 | 主窗={main_m['end_equity']:,.2f} "
        f"({main_m['calendar_cagr']:.2%}, MDD={main_m['mdd']:.2%}) | "
        f"延伸窗={ext_m['end_equity']:,.2f} ({ext_m['calendar_cagr']:.2%})",
        flush=True,
    )
    return {
        "engine": engine,
        "checked": checked,
        "exact_tables": tables,
        "main_metrics": main_m,
        "ext_metrics": ext_m,
    }


def run_rolling_suite(
    original: Path, receipt: dict, boards: Any, market: Any, aa_result: dict[str, Any]
) -> tuple[list[dict], list[dict], dict[str, Any], list[dict]]:
    """运行其余 9 条 rolling 偏移路径并汇总全部 10 条路径读数与自举。"""
    left = receipt["stats"]["left"]
    ranked = {d: boards[d] for d in market.days}
    other_keys = [key for key in ROLLING_PATHS if key != (2, 0)]
    engines = {
        key: build_engine(market, ranked, stagger_tranches=key[0], offset=key[1])
        for key in other_keys
    }
    print(f"开始同步推进其余 {len(engines)} 条连续偏移路径...", flush=True)
    drive_engines_by_quarter(market, engines, boards)

    all_engines = {(2, 0): aa_result["engine"], **engines}
    offset_rows: list[dict] = []
    friction_rows: list[dict] = []
    checks: list[dict] = []
    daily_by_key: dict[tuple[int, int], list[dict]] = {}

    for key in ROLLING_PATHS:
        tranches, offset = key
        engine = all_engines[key]
        label = f"rolling_k{tranches}_off{offset}"
        checked = (
            aa_result["checked"]
            if key == (2, 0)
            else assert_account_and_offset(engine, market, offset, label)
        )
        payload = checked["payload"]
        daily_by_key[key] = payload["daily"]
        checks.append(
            {
                "account": label,
                "valid": checked["validation"]["valid"],
                "first_buy_signal": checked["first_buy_signal"],
                "first_buy_date": checked["first_buy_date"],
                "max_positions": checked["max_positions"],
            }
        )
        for win_name, win_end in (("main", MAIN_END), ("extended", EXT_END)):
            metrics = compute_window_metrics(
                payload["daily"], payload["trades"], engine.cash_events, left, win_end
            )
            row = {
                "scope": "rolling",
                "window": win_name,
                "stagger_tranches": tranches,
                "offset": offset,
                **metrics,
            }
            offset_rows.append(row)
            friction_rows.append({col: row[col] for col in FRICTION_COLS})
        print(
            f"  {label}: 主窗年化={offset_rows[-2]['calendar_cagr']:.2%} "
            f"MDD={offset_rows[-2]['mdd']:.2%} | "
            f"延伸年化={offset_rows[-1]['calendar_cagr']:.2%}",
            flush=True,
        )

    boot = {
        "main_offset0_4vs2": paired_calendar_bootstrap(
            daily_by_key[(2, 0)],
            daily_by_key[(4, 0)],
            left,
            MAIN_END,
            block=20,
            repetitions=2000,
            seed=42,
            label="main_offset0_4vs2",
        ),
        "extended_offset0_4vs2": paired_calendar_bootstrap(
            daily_by_key[(2, 0)],
            daily_by_key[(4, 0)],
            left,
            EXT_END,
            block=20,
            repetitions=2000,
            seed=42,
            label="extended_offset0_4vs2",
        ),
    }
    return offset_rows, friction_rows, boot, checks


def run_annual_suite() -> tuple[list[dict], list[dict], list[dict], dict[str, str]]:
    """配对运行 2019..2026 共 8 对年度固定模型账户（offset=0）。"""
    annual_rows: list[dict] = []
    friction_rows: list[dict] = []
    checks: list[dict] = []
    receipt_pins: dict[str, str] = {}

    for year in ANNUAL_YEARS:
        original, receipt, boards, market = sources(year)
        receipt_pins[f"annual_{year}"] = sha(original / "receipt.json")
        stats = receipt["stats"]
        left, right = stats["left"], stats["right"]
        ranked = {d: boards[d] for d in market.days}
        engines = {
            (2, 0): build_engine(market, ranked, stagger_tranches=2, offset=0),
            (4, 0): build_engine(market, ranked, stagger_tranches=4, offset=0),
        }
        absent = drive_engines_by_quarter(market, engines, boards)
        exact_tables = compare_original(engines[(2, 0)], absent[(2, 0)], original, stats)

        pair_metrics: dict[int, dict[str, Any]] = {}
        for tranches in (2, 4):
            label = f"annual_{year}_k{tranches}_off0"
            checked = assert_account_and_offset(engines[(tranches, 0)], market, 0, label)
            metrics = compute_window_metrics(
                checked["payload"]["daily"],
                checked["payload"]["trades"],
                engines[(tranches, 0)].cash_events,
                left,
                right,
            )
            pair_metrics[tranches] = metrics
            checks.append(
                {
                    "account": label,
                    "valid": checked["validation"]["valid"],
                    "exact_baseline_tables": len(exact_tables) if tranches == 2 else None,
                    "first_buy_signal": checked["first_buy_signal"],
                    "first_buy_date": checked["first_buy_date"],
                    "max_positions": checked["max_positions"],
                }
            )
            f_row = {
                "scope": f"annual_{year}",
                "window": "annual_fixed",
                "stagger_tranches": tranches,
                "offset": 0,
                **metrics,
            }
            friction_rows.append({col: f_row[col] for col in FRICTION_COLS})

        m2, m4 = pair_metrics[2], pair_metrics[4]
        annual_rows.append(
            {
                "year": int(year),
                "start_date": left,
                "end_date": right,
                "intervals": m2["intervals"],
                "k2_end_equity": m2["end_equity"],
                "k4_end_equity": m4["end_equity"],
                "k2_total_return": m2["total_return"],
                "k4_total_return": m4["total_return"],
                "delta_total_return": m4["total_return"] - m2["total_return"],
                "k2_calendar_cagr": m2["calendar_cagr"],
                "k4_calendar_cagr": m4["calendar_cagr"],
                "k2_mdd": m2["mdd"],
                "k4_mdd": m4["mdd"],
                "delta_mdd": m4["mdd"] - m2["mdd"],
                "k2_fees": m2["total_fees"],
                "k4_fees": m4["total_fees"],
                "delta_fees": m4["total_fees"] - m2["total_fees"],
                "k2_turnover": m2["annual_bilateral_turnover"],
                "k4_turnover": m4["annual_bilateral_turnover"],
                "k2_buy_count": m2["buy_count"],
                "k4_buy_count": m4["buy_count"],
                "k2_small_buy_ratio": m2["small_buy_ratio"],
                "k4_small_buy_ratio": m4["small_buy_ratio"],
                "k2_cash_shortage": m2["cash_shortage_total"],
                "k4_cash_shortage": m4["cash_shortage_total"],
            }
        )
        print(
            f"  年度固定 {year}: 2批={m2['total_return']:+.2%}(MDD {m2['mdd']:.2%}) | "
            f"4批={m4['total_return']:+.2%}(MDD {m4['mdd']:.2%}) | "
            f"Δ收益={m4['total_return'] - m2['total_return']:+.2%}",
            flush=True,
        )
        del engines
        gc.collect()
    return annual_rows, friction_rows, checks, receipt_pins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aa-only", action="store_true", help="仅运行 A/A 机械复现硬门")
    args = parser.parse_args()
    logger.remove()

    original, receipt, boards, market = sources("rolling")
    aa_result = run_aa_gate(original, receipt, boards, market)
    if args.aa_only:
        return

    offset_rows, rolling_friction, boot, rolling_checks = run_rolling_suite(
        original, receipt, boards, market, aa_result
    )
    del aa_result, boards, market
    gc.collect()

    annual_rows, annual_friction, annual_checks, annual_pins = run_annual_suite()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    offset_df = pd.DataFrame(offset_rows)
    annual_df = pd.DataFrame(annual_rows)
    friction_df = pd.DataFrame([*rolling_friction, *annual_friction])

    offset_df.to_csv(OUT_DIR / "offset_dispersion_metrics.csv", index=False)
    annual_df.to_csv(OUT_DIR / "annual_fixed_2vs4.csv", index=False)
    friction_df.to_csv(OUT_DIR / "trade_friction_and_min_notional.csv", index=False)

    dispersion_summary = {
        "main": summarize_dispersion(offset_df, "main"),
        "extended": summarize_dispersion(offset_df, "extended"),
    }
    boot_payload = {
        "evidence_grade": "H",
        "min_free_notional": MIN_FREE_NOTIONAL,
        "paired_bootstrap": boot,
        "dispersion_summary": dispersion_summary,
    }
    put(OUT_DIR / "paired_bootstrap_ci.json", boot_payload)

    output_files = (
        "offset_dispersion_metrics.csv",
        "annual_fixed_2vs4.csv",
        "trade_friction_and_min_notional.csv",
        "paired_bootstrap_ci.json",
    )
    manifest = {
        "study": "v2_a20_diag_d3_20261217",
        "evidence_grade": "H",
        "capital": CASH,
        "min_free_notional": MIN_FREE_NOTIONAL,
        "aa_gate": {
            "passed": True,
            "baseline_receipt_sha256": sha(original / "receipt.json"),
            "exact_tables": 10,
        },
        "input_receipt_sha256": {
            "rolling": sha(original / "receipt.json"),
            **annual_pins,
        },
        "account_validations": [*rolling_checks, *annual_checks],
        "all_accounts_valid": all(c["valid"] for c in [*rolling_checks, *annual_checks]),
        "output_sha256": {name: sha(OUT_DIR / name) for name in output_files},
    }
    put(OUT_DIR / "verification_manifest.json", manifest)
    print(json.dumps(dispersion_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
