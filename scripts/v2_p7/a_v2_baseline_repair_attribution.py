"""第 0 步账本的配对成交、日净值及现金口径逐股损益。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import read_json
from scripts.v2_p7.a_v2_baseline_inputs import ANCHOR, END, GAP, START, TAIL
from scripts.v2_p7.a_v2_baseline_report import dates_of_drawdown
from scripts.v2_p7.cashflow_sleeve_split.metrics import (
    account_metrics,
    chain_frame,
    segment_metrics,
)

TRADE_COLUMNS = ["date", "signal_date", "stock", "action", "shares", "amount", "cost"]
PAIRS = (("original", "finance"), ("finance", "finance_age"), ("original", "finance_age"))


def transaction_frame(book: Path) -> pd.DataFrame:
    frame = pd.DataFrame(read_json(book / "trades.json"), columns=TRADE_COLUMNS)
    for name in ("date", "signal_date"):
        frame[name] = pd.to_datetime(frame[name], errors="coerce").dt.strftime("%Y%m%d")
    return frame


def positions(state: dict) -> pd.Series:
    return pd.Series(
        {
            code: entry["shares"] * entry["last_known_price"]
            for code, entry in state["positions"].items()
        },
        dtype=float,
    )


def stock_values(
    left: str,
    right: str,
    daily: pd.DataFrame,
    states: dict[str, dict],
    trades: pd.DataFrame,
    company_rows: pd.DataFrame,
) -> pd.DataFrame:
    """逐股还原 (left, right] 的现金、应收增量、费用和期初期末裸股市值。"""
    selected = trades.loc[trades["date"].gt(left) & trades["date"].le(right)]
    cash = selected.groupby(["stock", "action"])["amount"].sum().unstack(fill_value=0.0)
    fees = selected.groupby("stock")["cost"].sum()
    cash = cash.reindex(columns=["buy", "sell"], fill_value=0.0)
    opening = positions(states[left])
    closing = positions(states[right])
    if len(company_rows):
        right_events = company_rows.loc[
            company_rows["trade_date"].gt(left) & company_rows["trade_date"].le(right)
        ]
        accrued = (
            right_events.loc[right_events["kind"].eq("ex")]
            .groupby("ts_code")["cash_receivable"]
            .sum()
        )
        paid = (
            right_events.loc[right_events["kind"].eq("pay")].groupby("ts_code")["cash_paid"].sum()
        )
    else:
        accrued = pd.Series(dtype=float)
        paid = pd.Series(dtype=float)
    frame = pd.concat(
        {
            "opening_value": opening,
            "ending_value": closing,
            "buy_cash": cash["buy"],
            "sell_cash": cash["sell"],
            "fees": fees,
            "dividend_entitled": accrued,
            "dividend_paid": paid,
        },
        axis=1,
    ).fillna(0.0)
    frame["receivable_change"] = frame["dividend_entitled"] - frame["dividend_paid"]
    frame["price_and_shares_pnl"] = (
        frame["ending_value"] - frame["opening_value"] + frame["sell_cash"] - frame["buy_cash"]
    )
    frame["net_pnl"] = frame["price_and_shares_pnl"] + frame["dividend_entitled"] - frame["fees"]
    actual = daily.loc[right, "total_value"] - daily.loc[left, "total_value"]
    required = {
        "net_pnl": actual,
        "opening_value": daily.loc[left, "market_value"],
        "ending_value": daily.loc[right, "market_value"],
        "receivable_change": daily.loc[right, "receivable"] - daily.loc[left, "receivable"],
    }
    for key, amount in required.items():
        gap = frame[key].sum() - amount
        if abs(gap) > 0.01:
            raise ValueError(f"{left}→{right} 逐股 {key} 守恒差 {gap:.8f} 元")
    return frame.rename_axis("ts_code").reset_index()


def account_readout(book: Path, capital: int, out: Path) -> dict[str, Any]:
    daily = read_json(book / "daily.json")
    metrics = account_metrics(daily, str(capital))
    nav = chain_frame(daily, str(capital))
    drawdown = dates_of_drawdown(nav["nav"], nav["trade_date"])
    indexed = pd.DataFrame(daily).set_index("trade_date")
    all_states = read_json(book / "states.json")
    dates = {ANCHOR, END, "20260105", "20260202", drawdown["peak"], drawdown["bottom"]}
    states = {state["trade_date"]: state for state in all_states if state["trade_date"] in dates}
    del all_states
    trades = transaction_frame(book)
    company = pd.DataFrame(read_json(book / "corporate.json")["rows"])
    windows = {
        "full": (ANCHOR, END),
        "pre_seam": (ANCHOR, "20260105"),
        "seam": ("20260105", "20260202"),
        "tail": ("20260202", END),
        "drawdown": (drawdown["peak"], drawdown["bottom"]),
    }
    detail = []
    totals = {}
    main_contributors = {}
    for name, (left, right) in windows.items():
        frame = stock_values(left, right, indexed, states, trades, company)
        totals[name] = frame.drop(columns="ts_code").sum().to_dict()
        leading = frame[["ts_code", "net_pnl"]].sort_values("net_pnl")
        main_contributors[name] = {
            "losses": leading.head(3).to_dict("records"),
            "gains": leading.tail(3).iloc[::-1].to_dict("records"),
        }
        detail.append(frame.assign(window=name, opening_date=left, ending_date=right))
    pd.concat(detail, ignore_index=True).to_parquet(out / "stock_pnl.parquet", index=False)
    indexed.reset_index().to_parquet(out / "daily_nav.parquet", index=False)
    return {
        "final_equity": daily[-1]["total_value"],
        "net_profit": daily[-1]["total_value"] - capital,
        "cagr": metrics["segments"]["full"]["cagr"],
        "mdd": metrics["segments"]["full"]["mdd_loss"],
        "points": metrics["nav_points"],
        "intervals": metrics["segments"]["full"]["trading_days"],
        "peak": drawdown["peak"],
        "bottom": drawdown["bottom"],
        "peak_equity": float(indexed.loc[drawdown["peak"], "total_value"]),
        "bottom_equity": float(indexed.loc[drawdown["bottom"], "total_value"]),
        "fees": float(trades["cost"].sum()),
        "mean_exposure": float((indexed["market_value"] / indexed["total_value"]).iloc[1:].mean()),
        "trades": len(trades),
        "pnl": totals,
        "main_contributors": main_contributors,
        "segments": {
            "pre_seam": segment_metrics(nav, START, "20260105"),
            "seam": segment_metrics(nav, GAP, "20260202"),
            "tail": segment_metrics(nav, TAIL, END),
        },
    }


def date_ranks(ranked: list[tuple[str, float]], limit: int | None = None) -> dict[str, int]:
    return {code: rank for rank, (code, _) in enumerate(ranked[:limit], start=1)}


def rank_differences(left: dict, right: dict) -> pd.DataFrame:
    records = []
    for day in sorted(left):
        old = date_ranks(left[day], 20)
        new = date_ranks(right[day], 20)
        if old == new:
            continue
        first = date_ranks(left[day])
        second = date_ranks(right[day])
        for code in sorted(old.keys() | new.keys()):
            if old.get(code) != new.get(code):
                records.append(
                    {
                        "signal_date": day,
                        "ts_code": code,
                        "old_rank": first.get(code),
                        "new_rank": second.get(code),
                        "old_top20": code in old,
                        "new_top20": code in new,
                    }
                )
    result = pd.DataFrame(records)
    if result.empty:
        return pd.DataFrame(
            columns=["signal_date", "ts_code", "old_rank", "new_rank", "old_top20", "new_top20"]
        )
    return result


def trade_differences(
    old: pd.DataFrame, new: pd.DataFrame, left_rank: dict, right_rank: dict
) -> pd.DataFrame:
    keys = ["date", "signal_date", "stock", "action"]
    values = ["shares", "amount", "cost"]
    aggregate = [
        frame.groupby(keys, dropna=False)[values].sum().add_prefix(prefix)
        for frame, prefix in [(old, "old_"), (new, "new_")]
    ]
    paired = aggregate[0].join(aggregate[1], how="outer").fillna(0.0).reset_index()
    changed = np.zeros(len(paired), dtype=bool)
    for value in values:
        paired[f"delta_{value}"] = paired[f"new_{value}"] - paired[f"old_{value}"]
        changed |= np.abs(paired[f"delta_{value}"].to_numpy()) > 0.000001
    paired = paired.loc[changed].copy()
    used_dates = paired["signal_date"].dropna().unique()
    for name, ranks in [("old_rank", left_rank), ("new_rank", right_rank)]:
        positions_by_day = {day: date_ranks(ranks.get(day, [])) for day in used_dates}
        paired[name] = [
            positions_by_day.get(day, {}).get(stock)
            for day, stock in zip(paired["signal_date"], paired["stock"])
        ]
    return paired.sort_values(["date", "signal_date", "action", "stock"], ignore_index=True)


def nav_pair(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    merged = left.merge(right, on="trade_date", suffixes=("_old", "_new"), validate="one_to_one")
    if len(merged) != len(left) or len(left) != len(right):
        raise ValueError("连续账配对日历不一致")
    merged["equity_delta_yuan"] = merged["total_value_new"] - merged["total_value_old"]
    merged["nav_delta"] = merged["nav_new"] - merged["nav_old"]
    return merged


def reset_pairs(
    base: list[dict], reset: list[dict], dates: list[str], segment: str
) -> pd.DataFrame:
    """配对有相同前后端点的净收益区间，明确重置的首个区间。"""

    def interval(rows: list[dict], name: str) -> pd.DataFrame:
        daily = pd.DataFrame(rows)[["trade_date", "nav"]]
        return daily.assign(
            prior_date=daily["trade_date"].shift(), **{name: daily["nav"].pct_change()}
        ).drop(columns="nav")

    inside = interval(base, "continuous_return")
    outside = interval(reset, "reset_return").dropna()
    pair = inside.merge(outside, on=["prior_date", "trade_date"], validate="one_to_one")
    if pair["trade_date"].tolist() != dates:
        raise ValueError(f"{segment} 同窗结转与重置的日期区间无法一一配对")
    return pair.assign(segment=segment, first_after_reset=pair["trade_date"].eq(dates[0]))


def compounded(returns: pd.Series) -> dict[str, float]:
    nav = pd.concat([pd.Series([1.0]), (1.0 + returns).cumprod()], ignore_index=True)
    return {
        "return": float(nav.iloc[-1] - 1.0),
        "cagr": float(nav.iloc[-1] ** (252.0 / len(returns)) - 1.0),
        "mdd": float(1.0 - nav.div(nav.cummax()).min()),
    }
