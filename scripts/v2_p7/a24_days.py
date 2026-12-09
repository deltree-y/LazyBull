"""按 A2.0 已登记的历史价格前缀与维护时点，只复建本实验所用的一套母表。"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import pyarrow as pa
from loguru import logger

from scripts.v2_p7.a24_inputs import (
    BASE,
    OUT,
    WORK,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)

enter_methods()
import history_inputs as old
from market_macd import CALENDAR, MacdState, MarketReplay, MarketSources


def expected() -> dict:
    return {
        **read_json(BASE / "sample_market_macd.json")["sources"],
        **read_json(BASE / "history_source_files.json")["market"],
    }


def init_worker() -> None:
    global providers
    logger.remove()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    old.WORK = WORK
    old.CLOCKS = ("maintenance",)
    providers = old.init_input_sources(publish=False)
    providers[0].expected.update(expected())


def span(dates: list[str], file: str, prefix: str) -> dict:
    market = providers[0]
    replay = MarketReplay(market, WORK / "checkpoints")
    replay.state = MacdState.load(Path(file), market.days, market.pins[CALENDAR], prefix)
    assert replay.state.n_days == market.positions[dates[0]]
    local = {}
    for day in dates:
        macd = replay.advance(day)
        old.process_day(day, macd, replay.state.prefix, providers)
        local[day] = {}
        for area in ("daily", "qualification"):
            p = old.work_file(area, "maintenance", day)
            local[day][area] = read_json(p.with_suffix(".json"))["sha256"]
    baseline = read_json(BASE / "history_spans" / f"{dates[0]}_{dates[-1]}.json")
    assert (
        baseline["market_prefix"] == replay.state.prefix and baseline["identity"] == providers[-1]
    )
    receipt = {"first": dates[0], "last": dates[-1], "days": local, "prefix": replay.state.prefix}
    save(OUT / "days" / (dates[0] + ".json"), receipt)
    print(f"母表完成 {dates[0]} 至 {dates[-1]}，共 {len(dates)} 日", flush=True)
    return receipt


def prior_complete(dates: list[str]) -> bool:
    note = OUT / "days" / (dates[0] + ".json")
    if not note.is_file():
        return False
    rec = read_json(note)
    if sorted(rec["days"]) != dates:
        raise ValueError(f"母表分段日期不符 {dates[0]}")
    for day, areas in rec["days"].items():
        for area, h in areas.items():
            path = WORK / area / "maintenance" / f"{day}.parquet"
            if not path.is_file() or not path.with_suffix(".json").is_file():
                return False
            check_pin(path, h)
    return True


def run() -> None:
    freeze()
    delivery = read_json(BASE / "delivery.json")
    for n, h in delivery["methods"].items():
        check_pin(BASE / "methods" / n, h)
    market = MarketSources(expected(), old.END)
    days = [d for d in market.days if d >= old.FIRST]
    chunks = [days[i : i + 100] for i in range(0, len(days), 100)]
    pending = [part for part in chunks if not prior_complete(part)]
    if pending:
        before = {market.days[market.positions[p[0]] - 1]: p for p in pending}
        replay = MarketReplay(market, WORK / "checkpoints", resume_before=pending[0][0])
        futures = []
        with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as pool:

            def enqueue(day: str) -> None:
                if day in before:
                    futures.append(
                        pool.submit(
                            span, before[day], str(replay.checkpoint()), replay.state.prefix
                        )
                    )

            if replay.state.n_days:
                enqueue(market.days[replay.state.n_days - 1])
            for d, _, _ in replay.prices():
                enqueue(d)
                for f in futures:
                    if f.done() and f.exception() is not None:
                        f.result()
                if d == max(before):
                    break
            assert len(futures) == len(pending)
            for f in as_completed(futures):
                f.result()
    save(
        OUT / "days.json",
        {
            "days": len(days),
            "history_sources": sha(BASE / "history_sources.json"),
            "spans": {p[0]: sha(OUT / "days" / (p[0] + ".json")) for p in chunks},
        },
    )


if __name__ == "__main__":
    run()
