"""同一研究账户宿主上的组合仓位、逐日广度和连续回放。"""

from __future__ import annotations

from contextlib import contextmanager
from math import fsum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import partition
from scripts.v2_p7.a_v2_baseline_repair_accounts import (
    buy_qualification,
    make_inputs,
    prepare_market,
    replay_window,
)
from scripts.v2_p7.a_v2_baseline_repair_scores import verify_files
from scripts.v2_p7.a_v2_joint_inputs import R3
from scripts.v2_p7.a_v2_step0_r3_inputs import R1, parquet_atomic
from scripts.v2_p7.operating_monthly_baseline import OperatingBaselineEngine
from src.lazybull.v2.core.execution import buy_execution
from src.lazybull.v2.core.execution.slot_binding import RESERVATION

CAPITALS = (1_000_000, 2_000_000)
ARMS = ("control", "combo")


def breadth_decision(up: int, known: int, missing: int) -> str:
    total = known + missing
    if not total or 3 * up < total <= 3 * (up + missing):
        return "unknown"
    return "halve" if 3 * (up + missing) < total else "normal"


class Breadth:
    """只在原生调仓日读出判断，窗口以有效收盘计数并识别缺数。"""

    def __init__(self, clock: list[str], anchor: str, end: str):
        first = max(0, clock.index(anchor) - 160)
        self.older_days = clock[:first]
        self.days = clock[first : clock.index(end) + 1]
        stock = pd.read_parquet(DATA / "clean/stock_basic.parquet")
        self.listed = stock.loc[stock["market"].eq("主板")].set_index("ts_code")["list_date"]
        daily = []
        self.files = {}
        columns = ["ts_code", "tradable", "is_suspended", "close_adj"]
        for day in self.days:
            path = partition("clean/daily", day)
            self.files[day] = file_sha(path)
            daily.append(pd.read_parquet(path, columns=columns).assign(day=day))
        all_rows = pd.concat(daily, ignore_index=True)
        self.prices = all_rows.pivot(index="day", columns="ts_code", values="close_adj")
        self.present = all_rows.assign(present=True).pivot(
            index="day", columns="ts_code", values="present"
        )
        self.suspended = all_rows.pivot(index="day", columns="ts_code", values="is_suspended")
        self.tradable = all_rows.pivot(index="day", columns="ts_code", values="tradable")
        self.main_codes = self.prices.columns.intersection(self.listed.index)
        self.records = {}
        self.older_observations = {}

    def older_closes(self, code: str, listing: str) -> tuple[list[float], bool]:
        if code in self.older_observations:
            return self.older_observations[code]
        closes = []
        incomplete = False
        for day in reversed(self.older_days):
            if day < listing:
                break
            path = partition("clean/daily", day)
            if not path.is_file():
                incomplete = True
                break
            if day not in self.files:
                self.files[day] = file_sha(path)
            row = pd.read_parquet(
                path, columns=["close_adj", "is_suspended"], filters=[("ts_code", "==", code)]
            )
            if len(row) != 1:
                incomplete = True
                break
            if row["is_suspended"].iat[0]:
                continue
            value = row["close_adj"].iat[0]
            if not np.isfinite(value) or value <= 0:
                incomplete = True
                break
            closes.append(float(value))
            if len(closes) == 20:
                break
        self.older_observations[code] = closes, incomplete
        return closes, incomplete

    def at(self, day: str) -> dict:
        if day in self.records:
            return self.records[day]
        i = self.days.index(day)
        # 当日缺行时只使用当时以前的历史证据判断该证券仍可能在母表内。
        recent = self.present.iloc[max(0, i - 19) : i + 1][self.main_codes].eq(True).any(axis=0)
        roster = self.listed.reindex(self.main_codes[recent.to_numpy()])
        roster = roster.loc[roster.le(day)]
        codes = roster.index
        present = self.present.loc[day, codes].eq(True)
        eligible = codes[(self.tradable.loc[day, codes].eq(True) | ~present).to_numpy()]
        up, known = 0, 0
        missing, young = [], []
        prices = self.prices.iloc[: i + 1][eligible]
        observed = self.present.iloc[: i + 1][eligible].eq(True)
        suspended = self.suspended.iloc[: i + 1][eligible].eq(True)
        finite = prices.gt(0) & np.isfinite(prices)
        for code in eligible:
            listing = self.listed.at[code]
            history = finite[code] & ~suspended[code]
            history = history.loc[history.index >= listing]
            valid = history.index[history]
            recent = valid[-20:]
            start = recent[0] if len(recent) == 20 else max(listing, self.days[0])
            holes = (~observed[code] | ~(finite[code] | suspended[code])).loc[start:day]
            if holes.any() or not present.at[code]:
                missing.append(code)
                continue
            values = prices.loc[recent, code].to_list()
            if len(values) < 20:
                older, incomplete = self.older_closes(code, listing)
                values.extend(older[: 20 - len(values)])
                if len(values) < 20:
                    (missing if incomplete else young).append(code)
                    continue
            known += 1
            close = prices.at[day, code]
            up += int(fsum(float(value - close) for value in values) < 0)
        total = known + len(missing)
        record = {
            "signal_date": day,
            "up": up,
            "known": known,
            "missing": len(missing),
            "young": len(young),
            "missing_codes": missing,
            "young_codes": young,
            "lower": up / total if total else None,
            "upper": (up + len(missing)) / total if total else None,
            "decision": breadth_decision(up, known, len(missing)),
            "day_sha256": self.files[day],
        }
        self.records[day] = record
        return record


class ScreenEngine(OperatingBaselineEngine):
    """预算预约只作用于明确触发的预定批次；沿原生候选和成交入口。"""

    def __init__(self, *args, breadth: Breadth, **kwargs):
        super().__init__(*args, **kwargs)
        self.breadth = breadth
        self.screen_batches = {}
        self.reservations = {}
        self.current_reservation = None

    def _run_signal_day(
        self,
        idx,
        date,
        cycle_day,
        signal_dates,
        trading_dates,
        price_data,
        date_to_idx,
        cycle_separator,
    ):
        result = super()._run_signal_day(
            idx,
            date,
            cycle_day,
            signal_dates,
            trading_dates,
            price_data,
            date_to_idx,
            cycle_separator,
        )
        if date in signal_dates:
            proof = self.breadth.at(date.strftime("%Y%m%d"))
            self.screen_batches[date] = {
                **proof,
                "tranche": signal_dates[date],
                "queued": date in self.pending_signals,
            }
        return result

    def reserve_context(self, date: pd.Timestamp, signal_date: pd.Timestamp, context: dict) -> dict:
        record = self.screen_batches.get(signal_date)
        if (
            not record
            or not record["queued"]
            or record["decision"] != "halve"
            or context["completion_meta"]
        ):
            return context
        original = context["current_value"]
        context["current_value"] *= 0.5
        record.update(
            execution_date=date.strftime("%Y%m%d"),
            original_notional=original,
            reduced_notional=context["current_value"],
            executed=0.0,
        )
        for i, slot in enumerate(context["slot_weights"]):
            identity = f'{signal_date:%Y%m%d}/{record["tranche"]}/{i}'
            slot[RESERVATION] = identity
            ceiling = context["current_value"] * float(slot["weight"])
            self.reservations[identity] = {
                "signal": signal_date,
                "ceiling": ceiling,
                "spent": 0.0,
                "fills": [],
            }
        return context

    @contextmanager
    def _cash_reservation_scope(self, identity: str | None):
        old = self.current_reservation
        self.current_reservation = identity
        try:
            yield
        finally:
            self.current_reservation = old

    def _buy_stock_with_status_check(self, date, stock, target_value, signal_date=None):
        reservation = self.reservations.get(self.current_reservation)
        if reservation is not None:
            target_value = min(
                target_value, max(0.0, reservation["ceiling"] - reservation["spent"])
            )
        manager = self.pending_order_manager
        previous = manager.pending_orders.get((stock, "buy")) if manager else None
        super()._buy_stock_with_status_check(date, stock, target_value, signal_date)
        if reservation is not None and manager and previous is None:
            pending = manager.pending_orders.get((stock, "buy"))
            if pending is not None:
                setattr(pending, RESERVATION, self.current_reservation)

    def _buy_stock_direct(self, date, stock, target_value, signal_date=None, requested_shares=None):
        reservation = self.reservations.get(self.current_reservation)
        if reservation is None:
            return super()._buy_stock_direct(
                date, stock, target_value, signal_date, requested_shares
            )
        remaining = max(0.0, reservation["ceiling"] - reservation["spent"])
        if remaining <= 0 or reservation["fills"]:
            return
        if requested_shares is not None:
            raise ValueError("组合筛选的预约买单必须用原生金额手数分配")
        count = len(self.trades)
        super()._buy_stock_direct(
            date, stock, min(target_value, remaining), signal_date, requested_shares
        )
        if len(self.trades) > count:
            trade = self.trades[-1]
            reservation["spent"] += trade["amount"]
            if reservation["spent"] > reservation["ceiling"] + 0.005:
                raise ValueError(f"{date} {stock} 新买金额超过原批预约额度")
            reservation["fills"].append(
                {
                    "day": date.strftime("%Y%m%d"),
                    "stock": stock,
                    "amount": trade["amount"],
                    "cost": trade["cost"],
                }
            )
            self.screen_batches[reservation["signal"]]["executed"] += trade["amount"]


def load_rankings(run: Path, segments: tuple[str, ...]) -> tuple[dict, dict]:
    ranks = {arm: {} for arm in ARMS}
    identity = {}
    for name in segments:
        path = run / "scores" / name
        receipt = read_json(path / "receipt.json")
        verify_files(path, receipt["files"])
        identity[name] = receipt
        for arm in ARMS:
            rows = pd.read_parquet(path / f"{arm}.parquet")
            for day, frame in rows.groupby("trade_date", sort=False):
                if day in ranks[arm] or frame["rank"].to_list() != list(range(1, len(frame) + 1)):
                    raise ValueError(f"{name} {day} 评分日期重复或排名不连续")
                ranks[arm][day] = list(zip(frame["ts_code"], frame["score"], strict=True))
    return ranks, identity


def seed_corporate(run: Path, end: str) -> None:
    """重用 R3 已清理公司行为，短窗沿用完整登记日对齐。"""
    from shutil import copyfile

    parent = R3 / "corporate_full"
    proof = read_json(parent / "input_receipt.json")
    verify_files(parent, proof["corporate_resolved"])
    folder = run / ("corporate_full" if end == "20261029" else "corporate_pilot")
    if not (folder / "input_receipt.json").is_file():
        for relative in proof["corporate_resolved"]:
            out = folder / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            copyfile(parent / relative, out)
        write_json(folder / "input_receipt.json", proof)


def run_accounts(run: Path, segments: tuple[str, ...], clock: list[str], end: str) -> None:
    ranks, identity = load_rankings(run, segments)
    days = clock[clock.index("20230605") + 1 : clock.index(end) + 1]
    seed_corporate(run, end)
    inputs = {
        arm: make_inputs(ranks[arm], days, clock, {"arm": arm, "segments": identity})
        for arm in ARMS
    }
    market = prepare_market(run, R1, inputs["control"])
    breadth = Breadth(clock, "20230605", end)
    books = run / "accounts" / end
    original = buy_execution._prepare_pending_buy_context
    columns = ["trade_date", "ts_code", "eligible", "finance_state"]
    qualifications = pd.concat(
        [
            pd.read_parquet(R3 / "folds" / name / "qualification.parquet", columns=columns)
            for name in segments
        ],
        ignore_index=True,
    )
    allowed = qualifications.loc[qualifications["eligible"]]
    if not allowed["finance_state"].eq("non_financial").all():
        raise ValueError("共用资格域含非明确普通非金融股")
    for capital in CAPITALS:
        control = replay_window(
            books / "control", inputs["control"], capital, market, full_state=True
        )
        buy_qualification(
            control / "buy_qualification.parquet",
            read_json(control / "trades.json"),
            qualifications,
            "control",
        )
        engine = None

        def factory(*args, **kwargs):
            nonlocal engine
            engine = ScreenEngine(*args, breadth=breadth, **kwargs)
            return engine

        def prepare(host, date, signal_date, parsed):
            return host.reserve_context(
                date, signal_date, original(host, date, signal_date, parsed)
            )

        with (
            patch("scripts.v2_p7.operating_monthly_baseline.OperatingBaselineEngine", factory),
            patch.object(buy_execution, "_prepare_pending_buy_context", prepare),
        ):
            book = replay_window(books / "combo", inputs["combo"], capital, market, full_state=True)
        if engine is not None:
            write_json(book / "breadth_batches.json", list(engine.screen_batches.values()))
            reservations = {
                key: {**value, "signal": value["signal"].strftime("%Y%m%d")}
                for key, value in engine.reservations.items()
            }
            write_json(book / "breadth_reservations.json", reservations)
        buy_qualification(
            book / "buy_qualification.parquet",
            read_json(book / "trades.json"),
            qualifications,
            "combo",
        )
    write_json(books / "breadth_inputs.json", breadth.files)
