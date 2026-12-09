"""A2.0 研究账户的单条市值集中约束与逐单证据。"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.lazybull.v2.core.decision.sizing import size_add_shares
from src.lazybull.v2.core.execution.buy_execution import _size_buy_shares

CAP = 0.70
LOW_MV = 500_000
HIGH_MV = 2_000_000


class DailySize:
    """用同一份原始字节计算摘要和总市值，缺报价或无效值留作未知。"""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.pins: dict[str, str] = {}

    @lru_cache(maxsize=4)
    def on(self, day: str) -> dict[str, bool]:
        path = self.directory / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if self.pins.setdefault(day, digest) != digest:
            raise ValueError(f"市值原件发生变化 {path}")
        frame = pd.read_parquet(BytesIO(raw), columns=["trade_date", "ts_code", "total_mv"])
        if frame.empty or not frame.trade_date.eq(day).all() or not frame.ts_code.is_unique:
            raise ValueError(f"市值截面的日期或主键错误 {path}")
        values = frame.set_index("ts_code").total_mv
        valid = values.loc[values.gt(0) & np.isfinite(values)]
        return valid.between(LOW_MV, HIGH_MV, inclusive="left").to_dict()


def book_amounts(positions: dict[str, float], bands: dict[str, bool]) -> tuple[float, float]:
    """返回已知档内金额和未知金额，后者在检查新买单时占用额度。"""
    known = sum(value for code, value in positions.items() if bands.get(code) is True)
    unknown = sum(value for code, value in positions.items() if code not in bands)
    return float(known), float(unknown)


def buy_decision(
    member: bool | None, existing: float, amount: float, fee: float, equity: float
) -> str:
    """对已经按原生资金和整手取整的买单，判定整笔是否可交给原引擎。"""
    if member is None:
        return "unknown"
    if member and existing + amount > CAP * (equity - fee):
        return "cap"
    return "allow"


class SizeBudget:
    """仅装在候选账户实例最终买入入口，递补、卖出及账本继续由原生宿主执行。"""

    def __init__(self, engine: Any, previous: dict[str, str], sizes: DailySize) -> None:
        self.engine = engine
        self.previous = previous
        self.sizes = sizes
        self.native_buy: Callable = engine._buy_stock_direct
        self.orders: list[dict] = []
        engine._buy_stock_direct = self.buy

    def buy(
        self,
        date: pd.Timestamp,
        stock: str,
        target_value: float,
        signal_date: pd.Timestamp | None = None,
        requested_shares: int | None = None,
    ) -> None:
        engine = self.engine
        order = dict(date=date, stock=stock, target_value=target_value,
                     signal_date=signal_date, requested_shares=requested_shares)
        price = engine._get_trade_price(date, stock)
        held = stock in engine.positions
        if price is None or (held and not requested_shares):
            self.native_buy(**order)
            return
        sizing = dict(trade_price=price, capital=engine.current_capital, cost_model=engine.cost_model)
        if held:
            sized = size_add_shares(target_value=float(requested_shares) * price, **sizing)
        else:
            sized = _size_buy_shares(target_value=target_value, requested_shares=requested_shares,
                                     **sizing)
        if sized is None:
            self.native_buy(**order)
            return
        shares, amount, fee, _ = sized
        if not held and amount < engine._get_min_buy_value_threshold(date):
            self.native_buy(**order)
            return
        day = date.strftime("%Y%m%d")
        previous = self.previous[day]
        bands = self.sizes.on(previous)
        values = {s: engine._position_market_value(date, s) for s in engine.positions}
        if any(v is None for v in values.values()):
            raise ValueError(f"现有持股无法估值 {day}")
        known, unknown = book_amounts(values, bands)
        equity = engine._calculate_portfolio_value(date)
        decision = buy_decision(bands.get(stock), known + unknown, amount, fee, equity)
        self.orders.append(dict(day=day, classification_day=previous, stock=stock,
                                signal_day=(signal_date or date).strftime("%Y%m%d"),
                                classified=bands.get(stock), existing=known, unknown=unknown,
                                equity=equity, shares=shares, amount=amount, fee=fee, decision=decision))
        if decision == "allow":
            count = len(engine.trades)
            self.native_buy(**order)
            if len(engine.trades) != count + 1:
                raise ValueError(f"额度检查与原生成交资格不符 {day} {stock}")
            trade = engine.trades[-1]
            if (trade["stock"], trade["shares"], trade["amount"], trade["cost"]) != (
                stock, shares, amount, fee
            ):
                raise ValueError(f"额度检查与原生成交股数、金额或费用不符 {day} {stock}")


def closing_amounts(engine: Any, day: str, sizes: DailySize) -> dict:
    """仅用收盘后的真实账本描绘日终档位，逐日核对全部股票市值。"""
    row = engine.research_daily[-1]
    positions = engine.research_states[-1]["positions"]
    values = {
        code: pos["shares"] * pos.get("last_known_price", pos["buy_trade_price"])
        for code, pos in positions.items()
    }
    np.testing.assert_allclose(sum(values.values()), row["market_value"], rtol=0, atol=1e-6)
    known, unknown = book_amounts(values, sizes.on(day))
    return dict(trade_date=day, known_band=known, unknown=unknown,
                market_value=row["market_value"], total_value=row["total_value"],
                positions=len(values))
