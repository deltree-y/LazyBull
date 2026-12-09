"""复用封存评分和原生撮合，重放两本 A2.0 现金账。"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
STUDY = "v2_a20_size_concentration_20261208"
OUTPUT = ROOT / "data/reports" / STUDY
RUN = OUTPUT / "r02"
PRIOR = OUTPUT.parent / "v2_a_industry_macd_clock_20261207"
EIGHT = OUTPUT.parent / "v2_a20_eight_year_attribution_20261207"
REFIT = OUTPUT.parent / "v2_a20_yearend_refit_20261208"
FREEZE_SHA = "cb6128f5964d65ac2512554ea8500cffd5bc78f051f41af675aff6a2eaa8c9f8"
CASH = 1_000_000
SCOPES = ["rolling", *map(str, range(2019, 2027))]
sys.path[:0] = [str(PRIOR / "methods"), str(EIGHT / "updates"), str(REFIT / "accounts"), str(ROOT)]

from accounts_ledger import save_book, verify_closed
from accounts_run import assert_cash, drive, market_identity, verify_executor
from accounts_scores import ANNUAL, CLOCK, END, LEFT, days, read_json, sha
from evaluate import fresh_boards
from native_books import MarketSchedule, date_of, put
from replay import boards_for
from scripts.v2_p7.a20_size_concentration import DailySize, SizeBudget, closing_amounts
from scripts.v2_p7.buffer_native_replay import plain
from scripts.v2_p7.operating_monthly_baseline import baseline_result_payload, validate_account


def check_freeze() -> None:
    location = OUTPUT / "freeze.json"
    if sha(location) != FREEZE_SHA:
        raise ValueError("冻结收据身份变化")
    for name, digest in read_json(location)["inputs"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"预登记或上游输入收据变化 {name}")


def baseline(scope: str) -> Path:
    if scope == "2026":
        return REFIT / "accounts/fixed_cash/2026/full/cash_1000000"
    relative = "rolling" if scope == "rolling" else f"fixed_cash/{scope}"
    return PRIOR / "accounts" / relative / "full/cash_1000000"


def sources(scope: str) -> tuple:
    original = baseline(scope)
    if scope == "2026":
        parent = read_json(REFIT / "accounts/receipt.json")["account_receipts"]
        expected = parent["december_refit_fixed"]
    else:
        name = "rolling_receipt.json" if scope == "rolling" else f"maintenance_fixed_{scope}_receipt.json"
        expected = read_json(PRIOR / "accounts" / name)[original.relative_to(PRIOR / "accounts").as_posix()]
    assert sha(original / "receipt.json") == expected
    receipt = verify_closed(original)
    info, stats = receipt["input"], receipt["stats"]
    assert info["clock"] == "maintenance" and info["arm"] == "full"
    assert info["source_identity"] == market_identity()
    assert stats["capital"] == stats["start_equity"] == CASH
    left, right = stats["left"], stats["right"]
    calendar = days(left, right)
    assert len(calendar) == stats["intervals"] + 1
    if scope == "2026":
        reference = PRIOR / "accounts/fixed_cash/2026/full/cash_1000000/receipt.json"
        assert sha(reference) == parent["june_fixed"]
        # 旧账只提供资格集合。返回并交给两臂的是年底重训的同一份评分。
        boards = fresh_boards(boards_for(read_json(reference), calendar), calendar)
        assert (left, right) == ("20251231", "20261029")
        assert {r["group"] for r in boards.routes.values()} == {"yearend_2025"}
        assert {r["asof"] for r in boards.routes.values()} == {left}
    else:
        boards = boards_for(receipt, calendar)
    assert boards.proof == info["score_boards"]
    first = left if scope == "rolling" else calendar[1]
    if scope == "rolling":
        assert (left, right) == (LEFT, END)
    else:
        period = ANNUAL.loc[ANNUAL.year.eq(int(scope))].iloc[0]
        assert (left, right) == (period.anchor, period.end)
        assert len({r["models_sha256"] for r in boards.routes.values()}) == 1
    return original, receipt, boards, MarketSchedule(first, right)


def compare_original(engine, absent: list, original: Path, stats: dict) -> list[str]:
    raw = baseline_result_payload(engine)
    left, right = stats["left"], stats["right"]
    values = {k: [r for r in raw[k] if left <= r["trade_date"] <= right]
              for k in ("daily", "states")}
    values.update(trades=raw["trades"], attribution=raw["attribution"], ending=raw["ending"],
                  corporate=[r for r in raw["corporate"]["rows"] if left < r["trade_date"] <= right],
                  validation=validate_account(raw, CASH), unscorable_days=absent,
                  ending_orders=raw["pending_order_obligations"],
                  locked_sell_deferrals=raw["locked_sell_deferrals"])
    for key, table in values.items():
        if plain(table) != read_json(original / f"{key}.json"):
            raise ValueError(f"原账逐字段复演不一致 {original} {key}")
    return list(values)


def run_scope(scope: str) -> None:
    check_freeze()
    path = RUN / scope
    path.mkdir(parents=True, exist_ok=True)
    code = {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("a20_size_concentration.py"))}
    marker = path / "pair_receipt.json"
    if marker.exists():
        previous = read_json(marker)
        assert previous["code"] == code and previous["freeze_sha256"] == FREEZE_SHA
        assert sha(baseline(scope) / "receipt.json") == previous["baseline_sha256"]
        assert sha(path / "capped/receipt.json") == previous["capped_sha256"]
        verify_closed(baseline(scope))
        verify_closed(path / "capped")
        assert all(sha(path / f) == h for f, h in previous["files"].items())
        print(f"{scope} 已复核原配对收据", flush=True)
        return
    print(f"{scope} 校验评分与源账，开始配对回放", flush=True)
    original, receipt, boards, market = sources(scope)
    stats = receipt["stats"]
    left, right = stats["left"], stats["right"]
    ranking = {d: boards[d] for d in market.days}
    base, candidate = [market.engine(ranking, CASH) for _ in range(2)]
    for engine in (base, candidate):
        assert_cash(engine, CASH)
        verify_executor(engine)
    sizes = DailySize(ROOT / "data/raw/daily_basic")
    previous = dict(zip(CLOCK[1:], CLOCK[:-1], strict=True))
    budget = SizeBudget(candidate, previous, sizes)
    marks, absent = [], [[], []]
    for i, engine in enumerate((base, candidate)):
        if market.anchor >= left:
            marks.append({**closing_amounts(engine, market.anchor, sizes), "arm": ("base", "cap")[i]})
    for day in market.days:
        for i, engine in enumerate((base, candidate)):
            absent[i].extend(drive(market, engine, [day], boards))
            marks.append({**closing_amounts(engine, day, sizes), "arm": ("base", "cap")[i]})
        if day.endswith("1231") and scope == "rolling":
            print(f"{scope} 净值与档位已记录至 {day}", flush=True)
    tables = compare_original(base, absent[0], original, stats)
    meta = {**receipt["input"], "constraint": STUDY, "freeze_sha256": FREEZE_SHA,
            "baseline_receipt_sha256": sha(original / "receipt.json")}
    save_book(candidate, CASH, boards, left, right, path / "capped", meta, absent[1])
    candidate_pin = verify_closed(path / "capped")
    assert candidate_pin["input"]["score_boards"] == receipt["input"]["score_boards"]
    assert candidate_pin["stats"]["fee_config"] == stats["fee_config"]
    orders = pd.DataFrame(budget.orders)
    fills = pd.read_parquet(path / "capped/checked_buys.parquet")
    actual = orders.loc[orders.decision.eq("allow")].reset_index(drop=True)
    left_keys = ["day", "stock", "shares", "amount", "fee"]
    right_keys = ["date", "stock", "shares", "amount", "cost"]
    tape = pd.DataFrame([r for r in candidate.trades if r["action"] == "buy"])
    tape["date"] = tape.date.map(date_of)
    for a, b in zip(left_keys, right_keys, strict=True):
        np.testing.assert_array_equal(actual[a], tape[b])
    assert not fills.duplicated(["date", "stock"]).any()
    pd.testing.assert_frame_equal(
        tape[right_keys].sort_values(["date", "stock"]).reset_index(drop=True),
        fills[right_keys].sort_values(["date", "stock"]).reset_index(drop=True),
        check_dtype=False, check_exact=True,
    )
    admitted = actual.loc[actual.classified.eq(True)]
    assert ((admitted.existing + admitted.unknown + admitted.amount)
            <= .70 * (admitted.equity - admitted.fee)).all()
    assert orders.classification_day.eq(orders.day.map(previous)).all()
    orders.to_parquet(path / "buy_decisions.parquet", index=False, compression="zstd")
    pd.DataFrame(marks).to_parquet(path / "closing_size.parquet", index=False, compression="zstd")
    put(path / "raw_size_sha256.json", sizes.pins)
    put(marker, dict(scope=scope, freeze_sha256=FREEZE_SHA, code=code,
                     baseline=original.relative_to(ROOT).as_posix(),
                     baseline_sha256=sha(original / "receipt.json"), exact_tables=tables,
                     capped_sha256=sha(path / "capped/receipt.json"),
                     files={f: sha(path / f) for f in (
                         "buy_decisions.parquet", "closing_size.parquet", "raw_size_sha256.json")},
                     intervals=stats["intervals"], score_files=len(boards.proof)))
    print(f"{scope} 两账封存，原账 {len(tables)} 张表逐字段一致", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", nargs="+", choices=SCOPES, default=SCOPES)
    args = parser.parse_args()
    logger.remove()
    for scope in args.scope:
        run_scope(scope)
        gc.collect()


if __name__ == "__main__":
    main()
