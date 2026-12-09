"""从日终实股和成交倒推原生账户收盘买单前的风险金额，独立复核逐单限额。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify_buy_amounts(
    root: Path,
    book: Path,
    orders: pd.DataFrame,
    previous: dict[str, str],
) -> dict:
    states = json.loads((book / "states.json").read_text(encoding="utf8"))
    holdings = {r["trade_date"]: r["positions"] for r in states}
    daily = pd.read_parquet(book / "daily_nav.parquet").set_index("trade_date")
    tape = pd.DataFrame(json.loads((book / "trades.json").read_text(encoding="utf8")))
    tape["day"] = pd.to_datetime(tape.date).dt.strftime("%Y%m%d")
    tapes = dict(tuple(tape.groupby("day", sort=False)))
    fee_config = json.loads((book / "receipt.json").read_text(encoding="utf8"))["stats"][
        "fee_config"
    ]
    max_error = 0.0
    for day, group in orders.groupby("day", sort=False):
        prior = previous[day]
        assert group.classification_day.eq(prior).all()
        source = root / "data/raw/daily_basic" / f"{prior[:4]}-{prior[4:6]}-{prior[6:]}.parquet"
        mv = pd.read_parquet(source, columns=["ts_code", "total_mv"]).set_index("ts_code").total_mv
        valid = mv.gt(0) & np.isfinite(mv)
        band_codes = mv.index[valid & mv.ge(500_000) & mv.lt(2_000_000)]
        known_codes = mv.index[valid]
        in_band = group.stock.isin(band_codes)
        unknown = ~group.stock.isin(known_codes)
        assert np.array_equal(group.classified.isna(), unknown)
        assert np.array_equal(group.classified.eq(True), in_band)
        prices = root / "data/clean/daily" / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"
        close = pd.read_parquet(prices, columns=["ts_code", "close"]).set_index("ts_code").close
        np.testing.assert_allclose(
            group.amount, group.shares * group.stock.map(close), atol=1e-7, rtol=0
        )
        assert group.shares.gt(0).all() and group.shares.mod(100).eq(0).all()
        fee = np.maximum(fee_config["min_commission"], group.amount * fee_config["commission_rate"])
        np.testing.assert_allclose(
            group.fee, fee + group.amount * fee_config["slippage"], atol=1e-8
        )

        # 到期卖出在开盘。先从真实成交核对本日所有卖出均先于收盘买入，
        # 再用收盘实股倒推，保留当天除权、现金支付和尚未到账的应收。
        events = tapes.get(day, tape.iloc[:0])
        assert events.action.tolist() == sorted(events.action.tolist(), reverse=True)
        buys = events.loc[events.action.eq("buy")]
        accepted = group.decision.eq("allow")
        for field in ("stock", "shares", "amount"):
            np.testing.assert_array_equal(group.loc[accepted, field], buys[field])
        values = pd.Series(
            {s: p["shares"] * p["last_known_price"] for s, p in holdings[day].items()}, dtype=float
        )
        final_band = values.loc[values.index.isin(band_codes)].sum()
        final_unknown = values.loc[~values.index.isin(known_codes)].sum()
        amounts = group.amount.where(in_band & accepted, 0.0)
        fees = group.fee.where(accepted, 0.0)
        initial_band = final_band - amounts.sum()
        band_before = initial_band + amounts.cumsum().shift(1, fill_value=0)
        equity_before = (
            daily.at[day, "total_value"] + fees.sum() - fees.cumsum().shift(1, fill_value=0)
        )
        for expected, logged in (
            (band_before, group.existing),
            (final_unknown, group.unknown),
            (equity_before, group.equity),
        ):
            error = float(np.abs(expected - logged).max())
            assert error < 1e-5, (day, error)
            max_error = max(max_error, error)
        exceeds = band_before + final_unknown + group.amount > 0.70 * (equity_before - group.fee)
        decisions = np.select([unknown, in_band & exceeds], ["unknown", "cap"], default="allow")
        np.testing.assert_array_equal(decisions, group.decision)
    buy_days = set(tape.loc[tape.action.eq("buy"), "day"])
    assert buy_days == set(orders.loc[orders.decision.eq("allow"), "day"])
    return dict(
        attempts=len(orders),
        fills=int(orders.decision.eq("allow").sum()),
        rejected_cap=int(orders.decision.eq("cap").sum()),
        max_reconstructed_amount_error_yuan=max_error,
    )
