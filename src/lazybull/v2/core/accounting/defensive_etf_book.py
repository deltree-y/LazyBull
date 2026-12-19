"""ETF 整手物理账本、自然现金流再平衡与双桶权威快照投影。"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.lazybull.v2.core.accounting.nav import cached_position_price, generate_nav_curve

DEFENSIVE_ETF_STATE_KEY = "defensive_etf_state"
DEFENSIVE_ETF_STATE_VERSION = 1
COORDINATOR_ATTR = "_defensive_etf_coordinator"
SPLIT_MULTIPLES: Tuple[int, ...] = (2, 3, 4, 5, 10)
_EXPIRY_SELL_TYPES = ("rebalance", "holding_period")
_EMPTY_FILL = {"shares": 0, "amount": 0.0, "total_cost": 0.0}


def calc_etf_fee(
    amount: float,
    *,
    commission_rate: float = 0.0001954,
    min_commission: float = 5.0,
    slippage: float = 0.0005,
) -> Tuple[float, float, float]:
    """返回佣金、滑点、合计，场内现货 ETF 免印花税。"""
    if amount <= 0.0:
        return 0.0, 0.0, 0.0
    comm = max(float(min_commission), float(amount) * float(commission_rate))
    slip = float(amount) * float(slippage)
    return comm, slip, comm + slip


def _is_standard_split(g: float, r_p: float, sh: int, close_p: float, pre_c: float) -> bool:
    if abs(r_p - g) >= 1e-4:
        return False
    near = any(abs(g - k) < 1e-3 or abs(1.0 / g - k) < 1e-3 for k in SPLIT_MULTIPLES)
    return near and abs(round(sh * g) * pre_c - sh * close_p) < 1.0


class DefensiveEtfBook:
    """以不复权价格撮合、按整数份记账的 ETF 子桶。"""

    def __init__(
        self,
        initial_cash: float,
        codes: Sequence[str],
        *,
        lot_size: int = 100,
        commission_rate: float = 0.0001954,
        min_commission: float = 5.0,
        slippage: float = 0.0005,
    ) -> None:
        self.initial_cash = self.cash = float(initial_cash)
        self.codes = tuple(codes)
        self.lot_size = lot_size
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.slippage = slippage
        self.lots: Dict[str, Dict[str, Any]] = {}
        self.trades: List[Dict[str, Any]] = []
        self.corporate_events: List[Dict[str, Any]] = []

    def shares_of(self, code: str) -> int:
        return int((self.lots.get(code) or {}).get("shares", 0))

    def market_value(
        self, prices: Mapping[str, float], *, update_last_known: bool = False
    ) -> float:
        value = 0.0
        for code in self.codes:
            lot = self.lots.get(code)
            if lot is None:
                continue
            price = prices.get(code)
            if price is not None and price > 0.0:
                px = float(price)
                if update_last_known:
                    lot["last_known_price"] = px
            else:
                px = float(lot.get("last_known_price") or lot["buy_trade_price"])
            value += int(lot["shares"]) * px
        return value

    def total_value(
        self, prices: Mapping[str, float], *, update_last_known: bool = False
    ) -> float:
        return self.cash + self.market_value(prices, update_last_known=update_last_known)

    def apply_corporate_actions(
        self, td: str, prev_date: Optional[str], quotes: Mapping[str, pd.DataFrame]
    ) -> float:
        if prev_date is None:
            return 0.0
        div_total = 0.0
        for code in self.codes:
            frame = quotes.get(code)
            if not self.shares_of(code) or frame is None:
                continue
            if prev_date in frame.index and td in frame.index:
                div_total += self._apply_ex_rights(code, td, frame.loc[prev_date], frame.loc[td])
        return div_total

    def _apply_ex_rights(
        self, code: str, td: str, previous: pd.Series, current: pd.Series
    ) -> float:
        g = float(current["adj_factor"]) / float(previous["adj_factor"])
        if abs(g - 1.0) <= 1e-8:
            return 0.0
        close_p, pre_c = float(previous["close"]), float(current["pre_close"])
        lot = self.lots[code]
        old_sh = int(lot["shares"])
        val_before = old_sh * close_p + self.cash
        if _is_standard_split(g, close_p / pre_c, old_sh, close_p, pre_c):
            new_sh = int(round(old_sh * g)) // self.lot_size * self.lot_size
            cash_delta, kind = old_sh * close_p - new_sh * pre_c, "split"
        else:
            new_sh = old_sh
            cash_delta, kind = old_sh * max(0.0, close_p - pre_c), "cash_dividend"
        if abs(new_sh * pre_c + (self.cash + cash_delta) - val_before) >= 1e-4:
            raise AssertionError(f"ETF 除权守恒失败 {code} {td}")
        self.cash += cash_delta
        if new_sh:
            lot.update(shares=new_sh, last_known_price=pre_c)
            if kind == "split":
                lot["buy_trade_price"] = lot["buy_trade_price"] * old_sh / new_sh
        else:
            del self.lots[code]
        self.corporate_events.append({
            "trade_date": td,
            "ts_code": code,
            "kind": kind,
            "old_shares": old_sh,
            "new_shares": new_sh,
            "close_prev": close_p,
            "pre_close": pre_c,
            "adj_ratio": g,
            "cash_delta": cash_delta,
        })
        return cash_delta

    def _calc_fee(self, amount: float) -> Tuple[float, float, float]:
        return calc_etf_fee(
            amount, commission_rate=self.commission_rate,
            min_commission=self.min_commission, slippage=self.slippage,
        )

    def _record(
        self, td: str, code: str, action: str, shares: int, price: float,
        amount: float, fees: Tuple[float, float, float], reason: str,
    ) -> Dict[str, Any]:
        commission, slip, total_cost = fees
        trade = {
            "trade_date": td,
            "ts_code": code,
            "action": action,
            "shares": shares,
            "price": float(price),
            "amount": amount,
            "commission": commission,
            "stamp_tax": 0.0,
            "slippage": slip,
            "total_cost": total_cost,
            "reason": reason,
        }
        self.trades.append(trade)
        return trade

    def buy_etf(
        self, td: str, code: str, open_price: float, budget: float,
        *, adj_factor: float = 1.0, reason: str = "ETF买入",
    ) -> Dict[str, Any]:
        usable = min(float(budget), self.cash)
        if usable <= 0.0 or not math.isfinite(open_price) or open_price <= 0.0:
            return dict(_EMPTY_FILL)
        lot_value = self.lot_size * open_price
        for lots in range(int(usable // lot_value), 0, -1):
            amount = lots * lot_value
            fees = self._calc_fee(amount)
            cost = amount + fees[2]
            if cost <= usable + 1e-9 and cost <= self.cash + 1e-9:
                shares = lots * self.lot_size
                self.cash -= cost
                self._add_lot(td, code, shares, open_price, adj_factor, amount, fees[2])
                return self._record(td, code, "buy", shares, open_price, amount, fees, reason)
        return dict(_EMPTY_FILL)

    def _add_lot(
        self, td: str, code: str, shares: int, px: float, adj: float, amount: float, fee: float
    ) -> None:
        lot = self.lots.get(code)
        if lot is None:
            self.lots[code] = {
                "shares": shares,
                "buy_date": td,
                "buy_trade_price": px,
                "buy_pnl_price": px * adj,
                "buy_cost_cash": amount + fee,
                "last_known_price": px,
            }
            return
        old_sh = int(lot["shares"])
        new_sh = old_sh + shares
        lot.update(
            shares=new_sh,
            buy_trade_price=(lot["buy_trade_price"] * old_sh + px * shares) / new_sh,
            buy_pnl_price=(lot["buy_pnl_price"] * old_sh + px * adj * shares) / new_sh,
            buy_cost_cash=lot["buy_cost_cash"] + amount + fee,
        )

    def sell_etf_lots(
        self, td: str, code: str, open_price: float, lots_to_sell: int,
        *, reason: str = "ETF卖出",
    ) -> Dict[str, Any]:
        old_sh = self.shares_of(code)
        exec_lots = min(max(int(lots_to_sell), 0), old_sh // self.lot_size)
        if not exec_lots or not math.isfinite(open_price) or open_price <= 0.0:
            return dict(_EMPTY_FILL)
        shares = exec_lots * self.lot_size
        amount = shares * open_price
        fees = self._calc_fee(amount)
        self.cash += amount - fees[2]
        remaining = old_sh - shares
        if remaining:
            lot = self.lots[code]
            lot["buy_cost_cash"] *= remaining / old_sh
            lot["shares"] = remaining
        else:
            del self.lots[code]
        return self._record(td, code, "sell", shares, open_price, amount, fees, reason)

    def initial_build(
        self, td: str, opens: Mapping[str, float], adj_factors: Mapping[str, float],
        wmap: Mapping[str, float],
    ) -> List[Dict[str, Any]]:
        weight_sum, total = sum(wmap.values()), self.cash
        fills = [
            self.buy_etf(
                td, code, opens[code], total * (weight / weight_sum),
                adj_factor=adj_factors.get(code, 1.0), reason="ETF防御底仓建仓",
            )
            for code, weight in wmap.items()
        ]
        return [fill for fill in fills if fill["shares"] > 0]

    def rebalance_to_targets(
        self, td: str, opens: Mapping[str, float], adj_factors: Mapping[str, float],
        targets: Mapping[str, float], *, allow_buy: bool = True, reason: str = "ETF半年再平衡",
    ) -> List[Dict[str, Any]]:
        start = len(self.trades)
        for code, target in targets.items():
            px = opens[code]
            excess = self.shares_of(code) * px - target
            if excess > 0.0:
                lots = int(round(excess / (self.lot_size * px)))
                self.sell_etf_lots(td, code, px, lots, reason=reason)
        if allow_buy and self.cash > 0.0:
            deficits = {c: max(0.0, t - self.shares_of(c) * opens[c]) for c, t in targets.items()}
            total_deficit, available = sum(deficits.values()), self.cash
            for code, deficit in deficits.items():
                if deficit > 0.0:
                    self.buy_etf(
                        td, code, opens[code], min(deficit, available * deficit / total_deficit),
                        adj_factor=adj_factors.get(code, 1.0), reason=reason,
                    )
        return self.trades[start:]


def compute_stock_open_equity(stock_engine: Any, date: pd.Timestamp) -> float:
    """按开盘价、收盘价、缓存价顺序估计股票桶权益。"""
    market_value = 0.0
    for code, lot in stock_engine.positions.items():
        shares = int(lot["shares"])
        if shares <= 0:
            continue
        price = stock_engine._get_trade_price_open(date, code)
        if price is None or not math.isfinite(price) or price <= 0.0:
            price = stock_engine._get_trade_price(date, code)
        if price is None or not math.isfinite(price) or price <= 0.0:
            price = lot.get("last_known_price") or lot.get("buy_trade_price") or 0.0
        market_value += shares * price
    adapter = getattr(stock_engine, "native_corporate", None)
    receivable = float(adapter.receivable_value()) if adapter else 0.0
    return float(stock_engine.current_capital) + market_value + receivable


def _preview_stock_values(
    stock_engine: Any, closes: Mapping[str, float]
) -> Tuple[float, float]:
    cash, equity = float(stock_engine.current_capital), float(stock_engine.current_capital)
    for code, lot in stock_engine.positions.items():
        amount = int(lot["shares"]) * (closes.get(code) or cached_position_price(lot))
        equity += amount
        if code in stock_engine.pending_condition_sells:
            cost = stock_engine.cost_model.calculate_sell_cost(amount)
            cash += amount - cost
            equity -= cost
    adapter = getattr(stock_engine, "native_corporate", None)
    return cash, equity + (float(adapter.receivable_value()) if adapter else 0.0)


def _clear_fixed_shares(stock_engine: Any) -> None:
    for entry in stock_engine.pending_signals.values():
        if isinstance(entry, dict):
            entry.pop("instruction_shares", None)


def _instruction_row(
    fill: Mapping[str, Any], td: str, weights: Mapping[str, float]
) -> Dict[str, Any]:
    code = str(fill["ts_code"])
    return {
        "ts_code": code,
        "action": fill["action"],
        "shares": int(fill["shares"]),
        "price_type": "open",
        "reason": f"{fill['reason']}(开盘免印花税)",
        "source_date": td,
        "target_weight": weights[code],
        "original_signal_date": td,
        "desired_position_count": len(weights),
        "retry_attempt": 0,
        "replacement_slot_code": "",
        "keep_buy_date": False,
    }


class DefensiveEtfCoordinator:
    """按同一套日级钩子协调回测和纸面的两只物理子桶。"""

    _STATE_FIELDS = (
        "total_initial_capital", "stock_initial_capital", "etf_initial_cash",
        "initial_signal_armed", "initial_build_done", "rebalance_pending",
        "last_processed_date", "day_trades", "day_corporate_events", "day_transfer",
        "today_transfer_in_stock", "today_etf_div_cash", "transfers_log",
        "joint_portfolio_values", "pending_instruction_rows",
    )

    def __init__(
        self, config: Any, total_initial_capital: float, etf_quotes: Mapping[str, pd.DataFrame],
        book: Optional[DefensiveEtfBook] = None,
    ) -> None:
        self.config = config
        self.etf_weights = config.target_weights_dict()
        self.total_initial_capital = float(total_initial_capital)
        self.stock_initial_capital = round(self.total_initial_capital * config.stock_weight, 2)
        self.etf_initial_cash = round(self.total_initial_capital - self.stock_initial_capital, 2)
        self.etf_quotes = etf_quotes
        self.book = book if book is not None else DefensiveEtfBook(
            self.etf_initial_cash, self.etf_weights, lot_size=config.lot_size,
            commission_rate=config.commission_rate, min_commission=config.min_commission,
            slippage=config.slippage,
        )
        self.initial_signal_armed = False
        self.initial_build_done = False
        self.rebalance_pending = False
        self.last_processed_date: Optional[str] = None
        self.day_trades: List[Dict[str, Any]] = []
        self.day_corporate_events: List[Dict[str, Any]] = []
        self.day_transfer: Optional[Dict[str, Any]] = None
        self.today_transfer_in_stock = self.today_etf_div_cash = 0.0
        self.transfers_log: List[Dict[str, Any]] = []
        self.joint_portfolio_values: List[Dict[str, Any]] = []
        self.pending_instruction_rows: Dict[str, List[Dict[str, Any]]] = {}

    def _prices(self, td: str, column: str) -> Dict[str, float]:
        return {
            code: float(frame.at[td, column])
            for code, frame in self.etf_quotes.items()
            if code in self.etf_weights and td in frame.index
        }

    def _activate_rebalance(self, td: str, prev_date: Optional[str]) -> bool:
        return bool(
            self.initial_build_done and prev_date and prev_date[:6] != td[:6]
            and int(td[4:6]) in self.config.rebalance_months
        )

    def on_day_start(
        self, date: pd.Timestamp, trading_dates_full: Sequence[pd.Timestamp],
        date_to_idx: Mapping[pd.Timestamp, int],
    ) -> None:
        td = date.strftime("%Y%m%d")
        prev_date = self.last_processed_date
        idx = date_to_idx.get(date, 0)
        if prev_date is None and self.initial_build_done and idx > 0:
            prev_date = trading_dates_full[idx - 1].strftime("%Y%m%d")
        self.day_trades = []
        self.day_corporate_events = []
        self.day_transfer = None
        self.today_transfer_in_stock = 0.0
        corp_before = len(self.book.corporate_events)
        self.today_etf_div_cash = self.book.apply_corporate_actions(td, prev_date, self.etf_quotes)
        if self.initial_signal_armed and not self.initial_build_done:
            self.day_trades.extend(self.book.initial_build(
                td, self._prices(td, "open"), self._prices(td, "adj_factor"), self.etf_weights
            ))
            self.initial_build_done = True
        if self._activate_rebalance(td, prev_date):
            self.rebalance_pending = True
        self.day_corporate_events = self.book.corporate_events[corp_before:]

    def on_before_stock_buys(
        self, stock_engine: Any, date: pd.Timestamp, day_sells: List[Dict[str, Any]]
    ) -> None:
        if not self.rebalance_pending:
            return
        has_exp = any(trade.get("sell_type") in _EXPIRY_SELL_TYPES for trade in day_sells)
        has_buy = bool(stock_engine.pending_signals)
        if not ((has_exp and has_buy) or (not stock_engine.positions and has_buy)):
            return
        self.rebalance_pending = False
        td = date.strftime("%Y%m%d")
        opens, adjs = self._prices(td, "open"), self._prices(td, "adj_factor")
        stock_equity = compute_stock_open_equity(stock_engine, date)
        sell_cash = sum(float(trade["amount"]) - float(trade["cost"]) for trade in day_sells)
        transfer, fills = self._rebalance(
            self.book, td, opens, adjs, stock_equity, float(stock_engine.current_capital)
        )
        inflow = transfer["transfer_in_stock"]
        stock_engine.current_capital += inflow
        self.today_transfer_in_stock = inflow
        self.day_trades.extend(fills)
        self.day_transfer = {**transfer, "stock_expiry_sell_net_cash": sell_cash}
        self.transfers_log.append(self.day_transfer)
        if abs(inflow) > 1e-9:
            _clear_fixed_shares(stock_engine)

    def _rebalance(
        self, book: DefensiveEtfBook, td: str, prices: Mapping[str, float],
        adjs: Mapping[str, float], stock_equity: float, stock_cash: float,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        etf_equity = book.total_value(prices)
        total = stock_equity + etf_equity
        diff = float(self.config.stock_weight) * total - stock_equity
        start = len(book.trades)
        if abs(diff) < float(self.config.deadband_ratio) * total or diff == 0.0:
            direction, inflow = "deadband_skip", 0.0
        elif diff < 0.0:
            direction = "stock_to_etf"
            outflow = min(-diff, max(0.0, stock_cash - float(self.config.stock_cash_buffer)))
            inflow = -outflow
            book.cash += outflow
            etf_total, weight_sum = book.total_value(prices), sum(self.etf_weights.values())
            targets = {code: etf_total * (w / weight_sum) for code, w in self.etf_weights.items()}
            book.rebalance_to_targets(td, prices, adjs, targets)
        else:
            direction = "etf_to_stock"
            targets = {code: total * w for code, w in self.etf_weights.items()}
            book.rebalance_to_targets(td, prices, adjs, targets, allow_buy=False)
            inflow = min(diff, max(0.0, book.cash))
            book.cash -= inflow
            if book.cash > 0.0:
                for code, target in targets.items():
                    budget = max(0.0, target - book.shares_of(code) * prices[code])
                    book.buy_etf(
                        td, code, prices[code], budget, adj_factor=adjs.get(code, 1.0),
                        reason="ETF半年再平衡",
                    )
        fills = book.trades[start:]
        return {
            "trade_date": td,
            "e_stock_open": stock_equity,
            "e_etf_open": etf_equity,
            "e_total_open": total,
            "target_diff_stock": diff,
            "transfer_in_stock": inflow,
            "transfer_in_etf": -inflow,
            "direction": direction,
            "etf_fills_count": len(fills),
            "etf_fills_detail": ";".join(
                f"{f['action']}:{f['ts_code']}:{f['shares']}@{f['price']:.4f}" for f in fills
            ),
        }, fills

    def on_day_end(
        self, date: pd.Timestamp, *, stock_cash: float, stock_portfolio_value: float
    ) -> Dict[str, Any]:
        td = date.strftime("%Y%m%d")
        self.initial_signal_armed = True
        etf_market = self.book.market_value(self._prices(td, "close"), update_last_known=True)
        etf_cash = float(self.book.cash)
        stock_market = float(stock_portfolio_value) - float(stock_cash)
        joint_cash = float(stock_cash) + etf_cash
        joint_market = stock_market + etf_market
        row = {
            "date": td,
            "capital": joint_cash,
            "market_value": joint_market,
            "portfolio_value": joint_cash + joint_market,
            "stock_cash": float(stock_cash),
            "stock_market_value": stock_market,
            "stock_value": float(stock_portfolio_value),
            "etf_cash": etf_cash,
            "etf_market_value": etf_market,
            "etf_value": etf_cash + etf_market,
            "transfer_in_stock": self.today_transfer_in_stock,
            "etf_div_cash": self.today_etf_div_cash,
        }
        if self.joint_portfolio_values and self.joint_portfolio_values[-1]["date"] == td:
            self.joint_portfolio_values[-1] = row
        else:
            self.joint_portfolio_values.append(row)
        self.last_processed_date = td
        return row

    def preview_t0_plan(
        self, stock_engine: Any, signal_date: str, signal_ts: pd.Timestamp,
        stock_close_prices: Mapping[str, float],
    ) -> Tuple[float, List[Dict[str, Any]]]:
        initial = self.initial_signal_armed and not self.initial_build_done
        if not initial and not self._has_preview_rebalance(stock_engine, signal_ts):
            return 0.0, []
        book = deepcopy(self.book)
        closes = self._prices(signal_date, "close")
        adjs = self._prices(signal_date, "adj_factor")
        inflow = 0.0
        if initial:
            fills = book.initial_build(signal_date, closes, adjs, self.etf_weights)
        else:
            cash, equity = _preview_stock_values(stock_engine, stock_close_prices)
            transfer, fills = self._rebalance(book, signal_date, closes, adjs, equity, cash)
            inflow = transfer["transfer_in_stock"]
        return inflow, [_instruction_row(fill, signal_date, self.etf_weights) for fill in fills]

    def _has_preview_rebalance(self, stock_engine: Any, signal_ts: pd.Timestamp) -> bool:
        if not self.rebalance_pending:
            return False
        has_exp = any(
            entry.get("sell_type") in _EXPIRY_SELL_TYPES
            for entry in stock_engine.pending_condition_sells.values()
        )
        buy_plan = stock_engine.pending_signals.get(signal_ts)
        has_buy = bool(buy_plan and buy_plan.get("signals"))
        return has_buy and (has_exp or not stock_engine.positions)

    def export_state_dict(self) -> Dict[str, Any]:
        """持久化子桶账本与恢复所需的当日成交和次日指令。"""
        return deepcopy({
            "version": DEFENSIVE_ETF_STATE_VERSION,
            "cash": self.book.cash,
            "lots": self.book.lots,
            "codes": self.book.codes,
            "lot_size": self.book.lot_size,
            **{name: getattr(self, name) for name in self._STATE_FIELDS},
        })

    def restore_state_dict(self, payload: Mapping[str, Any]) -> None:
        if payload.get("version") != DEFENSIVE_ETF_STATE_VERSION:
            raise ValueError(f"ETF 状态版本非法: {payload.get('version')!r}")
        same_codes = tuple(payload["codes"]) == self.book.codes
        if not same_codes or payload["lot_size"] != self.book.lot_size:
            raise ValueError("ETF 快照标的或整手规格与账户配置不符")
        if float(payload["total_initial_capital"]) != self.total_initial_capital:
            raise ValueError("ETF 快照初始总本金与账户配置不符")
        state = deepcopy(dict(payload))
        self.book.cash = float(state["cash"])
        self.book.lots = state["lots"]
        self.book.trades = list(state["day_trades"])
        self.book.corporate_events = list(state["day_corporate_events"])
        for name in self._STATE_FIELDS:
            setattr(self, name, state[name])

    def build_joint_nav_curve(self) -> pd.DataFrame:
        rows = [{**row, "date": pd.Timestamp(row["date"])} for row in self.joint_portfolio_values]
        return generate_nav_curve(rows, self.total_initial_capital)


def attach_defensive_etf_coordinator(
    stock_engine: Any, coordinator: Optional[DefensiveEtfCoordinator]
) -> None:
    if coordinator is not None:
        setattr(stock_engine, COORDINATOR_ATTR, coordinator)


def defensive_etf_enabled(config: Any) -> bool:
    return bool(getattr(config, "enabled", False) and any(config.target_weights_dict().values()))


def joint_account_from_blob_dict(
    blob: Optional[Mapping[str, Any]], state: Any
) -> Tuple[float, Dict[str, Dict[str, Any]]]:
    etf = blob.get(DEFENSIVE_ETF_STATE_KEY) if isinstance(blob, Mapping) else None
    if etf is None:
        return float(state.current_capital), state.positions
    positions = {**state.positions, **dict(etf.get("lots") or {})}
    return float(state.current_capital) + float(etf["cash"]), positions


def authority_pvs_from_blob_dict(
    blob: Optional[Mapping[str, Any]], state: Any
) -> Sequence[Mapping[str, Any]]:
    etf = blob.get(DEFENSIVE_ETF_STATE_KEY) if isinstance(blob, Mapping) else None
    return state.portfolio_values if etf is None else etf["joint_portfolio_values"]
