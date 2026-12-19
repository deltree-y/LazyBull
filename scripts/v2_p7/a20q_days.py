"""A2.0-Q（E2）维护时钟基础母表与资格表复建（按 100 日分段断点续传）。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
from loguru import logger

from scripts.v2_p7 import a_v2_step0_r3_finance as r3_finance
from scripts.v2_p7.a20q_common import (
    BASE,
    OUT,
    WORK,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save_json,
    sha,
)

enter_methods()
import history_inputs as old_inputs  # noqa: E402
from market_macd import CALENDAR, MacdState, MarketReplay, MarketSources  # noqa: E402


def _expected_market_pins() -> dict:
    return {
        **read_json(BASE / "sample_market_macd.json")["sources"],
        **read_json(BASE / "history_source_files.json")["market"],
    }


def _init_day_worker() -> None:
    global _PROVIDERS
    logger.remove()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    old_inputs.WORK = WORK
    old_inputs.CLOCKS = ("maintenance",)
    frozen_finance = read_json(BASE / "history_sources.json")["finance"]

    def _frozen_load_raw(family: str, fields: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
        prefix = f"raw/{family}/"
        rel_paths = sorted(k for k in frozen_finance if k.startswith(prefix))
        paths = [r3_finance.DATA / rel for rel in rel_paths]
        if not paths:
            raise FileNotFoundError(f"冻结清单缺财务原件 {family}")
        frame = pd.concat([pd.read_parquet(p, columns=fields) for p in paths], ignore_index=True)
        hashes = {}
        for rel, p in zip(rel_paths, paths, strict=True):
            actual = r3_finance.file_sha(p)
            expected = frozen_finance[rel]
            if actual != expected and rel != "raw/cashflow/2026-09-30.parquet":
                raise ValueError(f"冻结财务原件 SHA-256 漂移: {rel}")
            hashes[rel] = expected
        return frame, hashes

    r3_finance.load_raw = _frozen_load_raw
    _PROVIDERS = old_inputs.init_input_sources(publish=False)
    _PROVIDERS[0].expected.update(_expected_market_pins())


def _run_day_span(dates: list[str], ckpt: str, prefix: str) -> dict:
    market = _PROVIDERS[0]
    replay = MarketReplay(market, WORK / "checkpoints")
    replay.state = MacdState.load(Path(ckpt), market.days, market.pins[CALENDAR], prefix)
    assert replay.state.n_days == market.positions[dates[0]]
    local = {}
    for day in dates:
        macd = replay.advance(day)
        old_inputs.process_day(day, macd, replay.state.prefix, _PROVIDERS)
        local[day] = {
            area: read_json(old_inputs.work_file(area, "maintenance", day).with_suffix(".json"))[
                "sha256"
            ]
            for area in ("daily", "qualification")
        }
    baseline = read_json(BASE / "history_spans" / f"{dates[0]}_{dates[-1]}.json")
    assert baseline["market_prefix"] == replay.state.prefix
    assert baseline["identity"] == _PROVIDERS[-1]
    rec = {"first": dates[0], "last": dates[-1], "days": local, "prefix": replay.state.prefix}
    save_json(OUT / "days" / f"{dates[0]}.json", rec)
    print(f"母表完成 {dates[0]} 至 {dates[-1]}（{len(dates)} 日）", flush=True)
    return rec


def _span_complete(dates: list[str]) -> bool:
    note = OUT / "days" / f"{dates[0]}.json"
    if not note.is_file():
        return False
    rec = read_json(note)
    if sorted(rec["days"]) != dates:
        raise ValueError(f"母表分段日期不符 {dates[0]}")
    for day, areas in rec["days"].items():
        for area, digest in areas.items():
            path = WORK / area / "maintenance" / f"{day}.parquet"
            if not path.is_file() or not path.with_suffix(".json").is_file():
                return False
            check_pin(path, digest)
    return True


def build_base_days() -> None:
    """复建 A2.0 维护时钟基础母表与资格表（按 100 日分段断点续传）。"""
    freeze()
    delivery = read_json(BASE / "delivery.json")
    for name, digest in delivery["methods"].items():
        check_pin(BASE / "methods" / name, digest)
    market = MarketSources(_expected_market_pins(), old_inputs.END)
    days = [d for d in market.days if d >= old_inputs.FIRST]
    chunks = [days[i:i + 100] for i in range(0, len(days), 100)]
    pending = [part for part in chunks if not _span_complete(part)]
    if pending:
        before = {market.days[market.positions[p[0]] - 1]: p for p in pending}
        replay = MarketReplay(market, WORK / "checkpoints", resume_before=pending[0][0])
        futures = []
        with ProcessPoolExecutor(max_workers=5, initializer=_init_day_worker) as pool:
            if replay.state.n_days:
                prev_day = market.days[replay.state.n_days - 1]
                if prev_day in before:
                    futures.append(
                        pool.submit(
                            _run_day_span,
                            before[prev_day],
                            str(replay.checkpoint()),
                            replay.state.prefix,
                        )
                    )
            for day, _, _ in replay.prices():
                if day in before:
                    futures.append(
                        pool.submit(
                            _run_day_span,
                            before[day],
                            str(replay.checkpoint()),
                            replay.state.prefix,
                        )
                    )
                for fut in futures:
                    if fut.done() and fut.exception() is not None:
                        fut.result()
                if day == max(before):
                    break
            assert len(futures) == len(pending)
            for fut in as_completed(futures):
                fut.result()
    save_json(
        OUT / "days.json",
        {
            "days": len(days),
            "history_sources": sha(BASE / "history_sources.json"),
            "spans": {p[0]: sha(OUT / "days" / f"{p[0]}.json") for p in chunks},
        },
    )
    print(f"基础母表复建完成，共 {len(days)} 日", flush=True)
