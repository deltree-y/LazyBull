"""A2.4 净值配对、同日移动块区间与预登记采纳裁决。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7.a20_size_concentration_stats import cash_path, compound_attribution
from scripts.v2_p7.a_v2_joint_report import summary
from scripts.v2_p7.cashflow_sleeve_split.metrics import chain_metrics
from src.lazybull.paper.performance import calculate_annualized_return

BLOCK, REPEATS, SEED = 20, 2000, 20261208


def natural(initial: float, ending: float, left: str, right: str) -> float:
    result = calculate_annualized_return(initial, ending, right, left)
    if result is None:
        raise ValueError(f"{left} 至 {right} 的自然日年化不可计算")
    return result / 100.0


def metrics(daily: pd.DataFrame) -> dict:
    s = summary(daily)
    start, end = daily.iloc[0], daily.iloc[-1]
    return {
        **s,
        "start_equity": float(start.total_value),
        "return": float(end.total_value / start.total_value - 1),
        "natural_cagr": natural(
            float(start.total_value), float(end.total_value), start.trade_date, end.trade_date
        ),
    }


def matched_cash(base: pd.DataFrame, candidate: pd.DataFrame) -> dict:
    """按上日收盘仓位匹配原持股篮子，原篮子空仓时显式登记不可识别日。"""
    np.testing.assert_array_equal(base.trade_date, candidate.trade_date)
    actual = base.total_value.to_numpy(float)
    covered = candidate.market_value.to_numpy(float) / candidate.total_value.to_numpy(float)
    pnl = np.diff(actual) + base.fees.to_numpy(float)[1:]
    flat = np.abs(base.market_value.to_numpy(float)[:-1]) <= 1e-7
    missing = flat & ((covered[:-1] > 1e-10) | (np.abs(pnl) > 1e-6))
    if missing.any():
        return {
            "available": False,
            "unidentified_dates": base.trade_date.iloc[1:].to_numpy()[missing].tolist(),
        }
    cash = cash_path(base, candidate)
    stats = chain_metrics(cash, "同仓位持有 A2.0 股票篮子")
    return {
        "available": True,
        "return": float(stats["total_return"]),
        "cagr": float(stats["cagr"]),
        "mdd": float(-stats["max_drawdown"]),
        "end_equity": float(cash.total_value.iat[-1]),
        **compound_attribution(cash),
    }


def paired_intervals(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    np.testing.assert_array_equal(a.trade_date, b.trade_date)
    left, right = a.trade_date.iat[0], a.trade_date.iat[-1]
    equity = np.column_stack([x.total_value.to_numpy(dtype=float) for x in (a, b)])
    assert np.isfinite(equity).all() and (equity > 0).all()
    factors = equity[1:] / equity[:-1]
    n = len(factors)
    starts = np.random.default_rng(SEED).integers(0, n, (REPEATS, int(np.ceil(n / BLOCK))))
    draws = []
    for i in range(0, REPEATS, 100):
        idx = ((starts[i : i + 100, :, None] + np.arange(BLOCK)) % n).reshape(
            len(starts[i : i + 100]), -1
        )[:, :n]
        nav = factors[idx].cumprod(axis=1)
        final = nav[:, -1, :]
        dd = (1 - nav / np.maximum.accumulate(np.maximum(nav, 1.0), axis=1)).max(axis=1)
        annual = final ** (252.0 / n) - 1
        calendar = np.array([[natural(1.0, float(v), left, right) for v in pair] for pair in final])
        draws.append(
            np.column_stack(
                [annual[:, 1] - annual[:, 0], calendar[:, 1] - calendar[:, 0], dd[:, 0] - dd[:, 1]]
            )
        )
    stats = np.concatenate(draws)
    return {
        field: {
            "p05": float(np.quantile(stats[:, j], 0.05)),
            "p95": float(np.quantile(stats[:, j], 0.95)),
        }
        for j, field in enumerate(("cagr_change", "natural_cagr_change", "mdd_narrow"))
    }


def decide(main: dict, stress: dict, annual: list[dict], intervals: dict) -> dict:
    assert len(annual) == 8
    count = sum(v["return_change"] >= 0 for v in annual)
    gates = {
        "main_mdd": main["mdd_narrow"] >= 0,
        "main_cagr": main["natural_cagr_change"] >= 0,
        "interval": max(intervals["mdd_narrow"]["p05"], intervals["natural_cagr_change"]["p05"])
        > 0,
        "stress_mdd": stress["mdd_narrow"] >= 0,
        "five_fixed": count >= 5,
    }
    return {
        "gates": {k: bool(v) for k, v in gates.items()},
        "nonnegative_fixed": int(count),
        "historical_candidate": all(gates.values()),
    }


def rank_days(original: pd.DataFrame, candidate: pd.DataFrame, days: list[str]) -> pd.DataFrame:
    data = []
    tables = [dict(tuple(f.groupby("trade_date", sort=False))) for f in (original, candidate)]
    for day in days:
        a, b = [x.get(day) for x in tables]
        row = {
            "date": day,
            "base_rows": 0 if a is None else len(a),
            "new_rows": 0 if b is None else len(b),
            "comparable": a is not None and b is not None,
        }
        if a is not None and b is not None:
            lhs = a.set_index("ts_code")
            rhs = b.set_index("ts_code").reindex(lhs.index)
            assert len(a) == len(b) and rhs["rank"].notna().all()
            top_a = lhs["rank"].le(20)
            top_b = rhs["rank"].le(20)
            row.update(
                top_count=int(top_a.sum()),
                top_replaced=int((top_a & ~top_b).sum()),
                same_rank=int(lhs["rank"].eq(rhs["rank"]).sum()),
                score_changed=int(lhs.score.ne(rhs.score).sum()),
            )
        data.append(row)
    return pd.DataFrame(data)


def trades_in(buys: list[pd.DataFrame], left: str, right: str) -> dict:
    pairs = [
        x.loc[x.date.gt(left) & x.date.le(right)].groupby(["date", "stock"]).shares.sum()
        for x in buys
    ]
    a, b = pairs
    both = a.index.intersection(b.index)
    return {
        "base_buy_keys": len(a),
        "new_buy_keys": len(b),
        "same_buy_keys": len(both),
        "base_only_buy_keys": len(a) - len(both),
        "new_only_buy_keys": len(b) - len(both),
        "common_different_shares": int(a.loc[both].ne(b.loc[both]).sum()),
    }
