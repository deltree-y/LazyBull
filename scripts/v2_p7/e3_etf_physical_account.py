# -*- coding: utf-8 -*-
"""E3 协议物理双桶账本、ETF 除权守恒与自然现金流再平衡引擎（研究隔离模块）。"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from scripts.v2_p7.operating_monthly_baseline import OperatingBaselineEngine

COMMISSION_RATE, MIN_COMMISSION, SLIPPAGE_RATE = 0.0001954, 5.0, 0.0005
ETF_LOT_SIZE, REBALANCE_DEADBAND_RATIO, STOCK_CASH_BUFFER = 100, 0.01, 100.0
SPLIT_MULTIPLES = (2, 3, 4, 5, 10)
ETF_FROZEN_SHA256: Dict[str, Tuple[str, str]] = {
    "511260.SH": ("511260_SH.parquet",
                  "9d22db76083277c0c1c01e14d9bcb52bfe02ba3bd95a18598696714fbcea7b6c"),
    "511010.SH": ("511010_SH.parquet",
                  "30e6a3736282a9a52d3dd660c066d1f04af8c4de9d1a8dd10065aba6ae9dc3db"),
    "518880.SH": ("518880_SH.parquet",
                  "08f1fdcedf456c05e217b631c0f482d76bc92580a8ca902bcee97889a7897b35"),
}


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str; w_a: float; bond_code: Optional[str]; w_bond: float  # noqa: E702
    gold_code: Optional[str]; w_gold: float; rebalance_semiannual: bool  # noqa: E702

    def etf_weights(self) -> Dict[str, float]:
        pairs = ((self.bond_code, self.w_bond), (self.gold_code, self.w_gold))
        return {c: w for c, w in pairs if c and w > 0.0}


FROZEN_ARMS: Tuple[ArmSpec, ...] = (
    ArmSpec("PHYS_A100", 1.0, None, 0.0, None, 0.0, False),
    ArmSpec("PHYS_80_CASH20_REB", 0.80, None, 0.0, None, 0.0, True),
    ArmSpec("PHYS_80_10Y10_AU10_REB", 0.80, "511260.SH", 0.10, "518880.SH", 0.10, True),
    ArmSpec("PHYS_80_5Y10_AU10_REB", 0.80, "511010.SH", 0.10, "518880.SH", 0.10, True),
    ArmSpec("PHYS_85_10Y75_AU75_REB", 0.85, "511260.SH", 0.075, "518880.SH", 0.075, True),
    ArmSpec("PHYS_80_10Y10_AU10_DRIFT", 0.80, "511260.SH", 0.10, "518880.SH", 0.10, False),
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_verify_etf_quotes(etf_dir: Path) -> Dict[str, pd.DataFrame]:
    """只读加载三只场内现货 ETF 行情并强制校验冻结 SHA-256。"""
    result: Dict[str, pd.DataFrame] = {}
    for code, (filename, expected_sha) in ETF_FROZEN_SHA256.items():
        fpath = etf_dir / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"ETF 冻结行情文件缺失: {fpath}")
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise ValueError(f"ETF SHA-256 验签失败 {code}: {actual_sha} != {expected_sha}")
        df = pd.read_parquet(fpath)
        df["trade_date"] = df["trade_date"].astype(str)
        result[code] = df.set_index("trade_date").sort_index()
    return result


def calc_etf_fee(amount: float) -> Tuple[float, float, float]:
    """计算场内现货 ETF 单笔费用（佣金、滑点、合计；免印花税）。"""
    if amount <= 0.0:
        return 0.0, 0.0, 0.0
    comm, slip = max(MIN_COMMISSION, amount * COMMISSION_RATE), amount * SLIPPAGE_RATE
    return comm, slip, comm + slip


def _is_standard_split(g: float, r_p: float, sh: int, close_p: float, pre_c: float) -> bool:
    if abs(r_p - g) >= 1e-4:
        return False
    near = any(abs(g - k) < 1e-3 or abs(1.0 / g - k) < 1e-3 for k in SPLIT_MULTIPLES)
    return near and abs(round(sh * g) * pre_c - sh * close_p) < 1.0


class PhysicalEtfBook:
    """整数份（100 份整手）未复权价 ETF 物理账本。"""

    def __init__(self, initial_cash: float, codes: Sequence[str]) -> None:
        self.initial_cash = self.cash = float(initial_cash)
        self.codes = tuple(codes)
        self.shares: Dict[str, int] = {code: 0 for code in self.codes}
        self.trades: List[Dict[str, Any]] = []
        self.corporate_events: List[Dict[str, Any]] = []

    def market_value(self, prices: Mapping[str, float]) -> float:
        return sum(self.shares[c] * float(prices[c]) for c in self.codes if self.shares[c] > 0)

    def total_value(self, prices: Mapping[str, float]) -> float:
        return self.cash + self.market_value(prices)

    def apply_corporate_actions(
        self, td: str, prev_date: Optional[str], quotes: Mapping[str, pd.DataFrame]
    ) -> float:
        """开盘前处理 ETF 现金分红或份额折算，强制校验前后资产守恒。"""
        if prev_date is None:
            return 0.0
        div_total = 0.0
        for code in self.codes:
            old_sh = self.shares[code]
            if old_sh <= 0:
                continue
            p_row, c_row = quotes[code].loc[prev_date], quotes[code].loc[td]
            g = float(c_row["adj_factor"]) / float(p_row["adj_factor"])
            if abs(g - 1.0) <= 1e-8:
                continue
            close_p, pre_c = float(p_row["close"]), float(c_row["pre_close"])
            val_before = old_sh * close_p + self.cash
            if _is_standard_split(g, close_p / pre_c, old_sh, close_p, pre_c):
                new_sh = (int(round(old_sh * g)) // ETF_LOT_SIZE) * ETF_LOT_SIZE
                cash_delta, kind = old_sh * close_p - new_sh * pre_c, "split"
                self.shares[code] = new_sh
            else:
                new_sh, kind = old_sh, "cash_dividend"
                cash_delta = old_sh * max(0.0, close_p - pre_c)
            self.cash += cash_delta
            if abs(self.shares[code] * pre_c + self.cash - val_before) >= 1e-4:
                raise AssertionError(f"ETF 除权守恒失败 {code} {td}")
            div_total += cash_delta
            self.corporate_events.append({
                "trade_date": td, "ts_code": code, "kind": kind, "old_shares": old_sh,
                "new_shares": new_sh, "close_prev": close_p, "pre_close": pre_c,
                "adj_ratio": g, "cash_delta": cash_delta,
            })
        return div_total

    def _record(
        self, td: str, code: str, action: str, px: float, sh: int,
        amt: float, comm: float, slip: float, fee: float,
    ) -> Dict[str, Any]:
        rec = {"trade_date": td, "ts_code": code, "action": action, "price": float(px),
               "shares": sh, "amount": amt, "commission": comm, "slippage": slip, "fee": fee}
        self.trades.append(rec)
        return rec

    def buy_etf(self, td: str, code: str, open_price: float, budget: float) -> Dict[str, Any]:
        usable = min(float(budget), self.cash)
        if usable <= 0.0 or open_price <= 0.0:
            return {"shares": 0, "amount": 0.0, "fee": 0.0}
        lot_val = ETF_LOT_SIZE * open_price
        for lots in range(int(usable // lot_val), 0, -1):
            amt = lots * lot_val
            comm, slip, fee = calc_etf_fee(amt)
            if amt + fee <= usable + 1e-9 and amt + fee <= self.cash + 1e-9:
                sh = lots * ETF_LOT_SIZE
                self.shares[code] += sh
                self.cash -= amt + fee
                return self._record(td, code, "buy", open_price, sh, amt, comm, slip, fee)
        return {"shares": 0, "amount": 0.0, "fee": 0.0}

    def sell_etf_lots(self, td: str, code: str, open_price: float, lots: int) -> Dict[str, Any]:
        exec_lots = min(max(int(lots), 0), self.shares[code] // ETF_LOT_SIZE)
        if exec_lots <= 0 or open_price <= 0.0:
            return {"shares": 0, "amount": 0.0, "fee": 0.0}
        sh = exec_lots * ETF_LOT_SIZE
        amt = sh * open_price
        comm, slip, fee = calc_etf_fee(amt)
        self.shares[code] -= sh
        self.cash += amt - fee
        return self._record(td, code, "sell", open_price, sh, amt, comm, slip, fee)

    def initial_build(self, td: str, opens: Mapping[str, float], wmap: Mapping[str, float]) -> None:
        w_sum, tot = sum(wmap.values()), self.cash
        if w_sum > 0.0 and tot > 0.0:
            for code, w in wmap.items():
                self.buy_etf(td, code, opens[code], tot * (w / w_sum))

    def rebalance_to_targets(
        self, td: str, opens: Mapping[str, float], targets: Mapping[str, float],
        *, allow_buy: bool = True,
    ) -> List[Dict[str, Any]]:
        fills: List[Dict[str, Any]] = []
        for code, target in targets.items():
            px, excess = opens[code], self.shares[code] * opens[code] - target
            if excess > 0.0:
                fill = self.sell_etf_lots(td, code, px, int(round(excess / (ETF_LOT_SIZE * px))))
                if fill["shares"] > 0:
                    fills.append(fill)
        if not allow_buy or self.cash <= 0.0:
            return fills
        defs = {c: max(0.0, t - self.shares[c] * opens[c]) for c, t in targets.items()}
        tot_def, avail = sum(defs.values()), self.cash
        if tot_def > 0.0:
            for c, deficit in defs.items():
                if deficit > 0.0:
                    fill = self.buy_etf(td, c, opens[c], min(deficit, avail * deficit / tot_def))
                    if fill["shares"] > 0:
                        fills.append(fill)
        return fills


class RebalanceAwareStockEngine(OperatingBaselineEngine):
    """极薄研究子类：仅在到期卖出后、收盘买股前提供只读/划转钩子。"""

    def __init__(self, *args: Any, rebalance_hook: Optional[Callable] = None, **kw: Any) -> None:
        self.rebalance_hook = rebalance_hook
        super().__init__(*args, **kw)

    def _run_daily_trade_executions(
        self, date: pd.Timestamp, tds: List[pd.Timestamp], d2i: Dict[pd.Timestamp, int]
    ) -> None:
        if self.rebalance_hook is None:
            super()._run_daily_trade_executions(date, tds, d2i)
            return
        offset = len(self.trades)
        if self.stop_loss_monitor:
            self._execute_pending_stop_loss_sells(date, tds, d2i)
        self._execute_pending_condition_sells(date, tds, d2i)
        self._check_and_sell(date, tds, d2i)
        sells = [t for t in self.trades[offset:] if t.get("action") == "sell"]
        self.rebalance_hook(self, date, sells)
        self._execute_pending_buys(date, tds, d2i)


def stock_open_equity(engine: Any, date: pd.Timestamp) -> float:
    """只读计算股票子桶当日开盘估值（回笼现金 + 在途股票开盘市值 + 应收分红）。"""
    mkt = 0.0
    for stock, info in engine.positions.items():
        shares = int(info["shares"])
        if shares <= 0:
            continue
        px = engine._get_trade_price_open(date, stock)
        if px is None or not math.isfinite(px) or px <= 0.0:
            px = engine._get_trade_price(date, stock)
        if px is None or not math.isfinite(px) or px <= 0.0:
            px = info.get("last_known_price") or info.get("buy_trade_price") or 0.0
        mkt += shares * float(px)
    adapter = getattr(engine, "native_corporate", None)
    rec = float(adapter.receivable_value()) if adapter else 0.0
    return float(engine.current_capital) + mkt + rec


class JointRebalanceCoordinator:
    """协调股票子桶与 ETF 子桶的建仓、除权与半年自然现金流再平衡。"""

    def __init__(self, arm: ArmSpec, etf_book: PhysicalEtfBook,
                 etf_quotes: Mapping[str, pd.DataFrame], first_trade_date: str) -> None:
        self.arm, self.etf_book, self.etf_quotes = arm, etf_book, etf_quotes
        self.first_trade_date, self.etf_weights = first_trade_date, arm.etf_weights()
        self.rebalance_pending, self.transfers_log = False, []
        self.today_transfer_in_stock = self.today_etf_div_cash = 0.0

    def prices(self, td: str, col: str) -> Dict[str, float]:
        return {c: float(self.etf_quotes[c].loc[td, col]) for c in self.etf_book.codes}

    def on_day_start(self, td: str, prev_date: Optional[str]) -> None:
        self.today_transfer_in_stock = 0.0
        self.today_etf_div_cash = self.etf_book.apply_corporate_actions(
            td, prev_date, self.etf_quotes
        )
        if td == self.first_trade_date and self.etf_weights:
            self.etf_book.initial_build(td, self.prices(td, "open"), self.etf_weights)
        if (self.arm.rebalance_semiannual and td >= "20190101" and td[4:6] in ("01", "07")
                and (prev_date is None or prev_date[:6] != td[:6])):
            self.rebalance_pending = True

    def on_before_stock_buys(
        self, engine: Any, date: pd.Timestamp, day_sells: List[Dict[str, Any]]
    ) -> None:
        if not self.rebalance_pending:
            return
        has_exp = any(t.get("sell_type") in ("rebalance", "holding_period") for t in day_sells)
        has_buy = bool(engine.pending_signals)
        if not ((has_exp and has_buy) or (not engine.positions and has_buy)):
            return
        self.rebalance_pending = False
        td = date.strftime("%Y%m%d")
        opens = self.prices(td, "open")
        e_st, e_etf = stock_open_equity(engine, date), self.etf_book.total_value(opens)
        e_tot, diff = e_st + e_etf, self.arm.w_a * (e_st + e_etf) - e_st
        sell_cash = sum(float(t["amount"]) - float(t["cost"]) for t in day_sells)
        if abs(diff) < REBALANCE_DEADBAND_RATIO * e_tot:
            self._log(td, e_st, e_etf, sell_cash, diff, 0.0, "deadband_skip", [])
        elif diff < 0.0:
            self._transfer_stock_to_etf(engine, td, opens, e_st, e_etf, sell_cash, diff)
        else:
            self._transfer_etf_to_stock(engine, td, opens, e_st, e_etf, sell_cash, diff)

    def _transfer_stock_to_etf(
        self, engine: Any, td: str, opens: Dict[str, float],
        e_st: float, e_etf: float, sell_cash: float, diff: float,
    ) -> None:
        out = min(-diff, max(0.0, float(engine.current_capital) - STOCK_CASH_BUFFER))
        engine.current_capital -= out
        self.etf_book.cash += out
        self.today_transfer_in_stock = -out
        w_sum, fills = sum(self.etf_weights.values()), []
        if w_sum > 0.0:
            etf_tot = self.etf_book.total_value(opens)
            targets = {c: etf_tot * (w / w_sum) for c, w in self.etf_weights.items()}
            fills = self.etf_book.rebalance_to_targets(td, opens, targets, allow_buy=True)
        self._log(td, e_st, e_etf, sell_cash, diff, -out, "stock_to_etf", fills)

    def _transfer_etf_to_stock(
        self, engine: Any, td: str, opens: Dict[str, float],
        e_st: float, e_etf: float, sell_cash: float, diff: float,
    ) -> None:
        targets = {c: (e_st + e_etf) * w for c, w in self.etf_weights.items()}
        fills = (
            self.etf_book.rebalance_to_targets(td, opens, targets, allow_buy=False)
            if targets else []
        )
        inflow = min(diff, max(0.0, self.etf_book.cash))
        self.etf_book.cash -= inflow
        engine.current_capital += inflow
        self.today_transfer_in_stock = inflow
        if targets and self.etf_book.cash > 0.0:
            for c, tgt in targets.items():
                bgt = max(0.0, tgt - self.etf_book.shares[c] * opens[c])
                fill = self.etf_book.buy_etf(td, c, opens[c], bgt)
                if fill["shares"] > 0:
                    fills.append(fill)
        self._log(td, e_st, e_etf, sell_cash, diff, inflow, "etf_to_stock", fills)

    def _log(
        self, td: str, e_st: float, e_etf: float, sell_cash: float,
        diff: float, transfer_in: float, direction: str, fills: List[Dict[str, Any]],
    ) -> None:
        detail = ";".join(
            f"{f['action']}:{f['ts_code']}:{f['shares']}@{f['price']:.4f}" for f in fills
        )
        self.transfers_log.append({
            "arm": self.arm.arm_id, "trade_date": td, "e_stock_open": e_st, "e_etf_open": e_etf,
            "e_total_open": e_st + e_etf, "stock_expiry_sell_net_cash": sell_cash,
            "target_diff_stock": diff, "transfer_in_stock": transfer_in,
            "transfer_in_etf": -transfer_in, "direction": direction,
            "etf_fills_count": len(fills), "etf_fills_detail": detail,
        })


def _check_holdings(
    df: pd.DataFrame, states: Sequence[Mapping[str, Any]], etf_codes: Sequence[str], cap: float
) -> List[str]:
    issues: List[str] = []
    if abs(float(df["total_value"].iloc[0]) - cap) > 1e-6:
        issues.append(f"锚日总资产不等于初始本金: {df['total_value'].iloc[0]}")
    if (df["stock_cash"] < -1e-6).any() or (df["etf_cash"] < -1e-6).any():
        issues.append("存在负现金")
    for st in states:
        if any(not isinstance(p["shares"], int) or p["shares"] <= 0
               for p in st["positions"].values()):
            issues.append(f"股票持仓非正整数 {st['trade_date']}")
    for code in etf_codes:
        vals = df[f"etf_shares_{code.replace('.', '_')}"].astype(int)
        if (vals < 0).any() or (vals % ETF_LOT_SIZE != 0).any():
            issues.append(f"ETF 持仓非 100 份非负整数倍: {code}")
    return issues


def validate_joint_physical_account(
    daily_df: pd.DataFrame, stock_states: Sequence[Mapping[str, Any]],
    etf_codes: Sequence[str], initial_capital: float,
) -> Dict[str, Any]:
    """强制双桶物理守恒校验（协议 E3 §5.1）。"""
    violations = _check_holdings(daily_df, stock_states, etf_codes, initial_capital)
    for i in range(1, len(daily_df)):
        p, c = daily_df.iloc[i - 1], daily_df.iloc[i]
        exp_sc = (p["stock_cash"] + c["stock_sell_amount"] - c["stock_buy_amount"]
                  - c["stock_fees"] + c["stock_div_cash"] + c["transfer_in_stock"])
        exp_ec = (p["etf_cash"] + c["etf_sell_amount"] - c["etf_buy_amount"]
                  - c["etf_fees"] + c["etf_div_cash"] - c["transfer_in_stock"])
        if abs(c["stock_cash"] - exp_sc) > 1e-5:
            violations.append(f"股票桶现金不守恒 {c['trade_date']}: {c['stock_cash'] - exp_sc:.6f}")
        if abs(c["etf_cash"] - exp_ec) > 1e-5:
            violations.append(f"ETF 桶现金不守恒 {c['trade_date']}: {c['etf_cash'] - exp_ec:.6f}")
    net = daily_df["transfer_in_stock"] + daily_df["transfer_in_etf"]
    if float(net.abs().sum()) > 1e-9:
        violations.append("跨桶划转代数和不为零")
    return {"valid": not violations, "violation_count": len(violations),
            "violations": violations[:20], "days_checked": len(daily_df),
            "transfer_algebra_sum": float(net.sum())}
