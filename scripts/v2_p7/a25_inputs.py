"""复建 A2.0 逐日输入，核原指纹并加上通过原其余门的已确认金融股。"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts.v2_p7.a24_days import CALENDAR, MacdState, MarketReplay, MarketSources, expected, old
from scripts.v2_p7.a24_score_inputs import native, routes, source_model
from scripts.v2_p7.a25_financial_universe import (
    A24,
    BASE,
    OUT,
    WORK,
    check_pin,
    frame_path,
    freeze,
    qualified_path,
    qualify,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a_v2_step0_r3_inputs import input_spec, parquet_atomic

import pandas as pd
import pyarrow as pa
from loguru import logger


def input_plan() -> tuple[dict, list[str], dict, dict]:
    families, reports = input_spec()
    announcements = list(dict.fromkeys([*families, *sum(families.values(), []), *reports]))
    fields, sources = {}, {}
    for _, group, folder in routes():
        receipt = read_json(folder / "receipt.json")
        path = source_model(group) / "receipt.json"
        check_pin(path, receipt["models_sha256"])
        columns = read_json(path)["arms"]["full"]["columns"]
        for day in receipt["dates"]:
            fields.setdefault(day, []).extend(columns)
            raw = receipt["day_sources"][day]
            src = {k: raw[k] for k in ("mother", "announcements", "qualification", "eligible_rows")}
            src["technology"] = raw.get("archive_technology_with_labels", raw["technology"])
            if day in sources and sources[day] != src:
                raise ValueError(f"{day} 两个路由的原输入身份不同")
            sources[day] = src
    for day, columns in fields.items():
        fields[day] = list(dict.fromkeys([*native.KEYS, *columns, *families]))
        assert not {"_label", "maturity", "buy_day", "raw_return", "neutral_return"}.intersection(
            fields[day]
        )
    pins = read_json(A24 / "score_inputs.json")["dates"]
    assert set(fields) == set(pins)
    return fields, announcements, sources, pins


def init_worker() -> None:
    global providers, columns, events, sources, pins, disclosure
    logger.remove()
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    old.WORK, old.CLOCKS = WORK, ("maintenance",)
    providers = old.init_input_sources(publish=False)
    providers[0].expected.update(expected())
    columns, events, sources, pins = input_plan()
    disclosure = native.disclosure_source()
    native.work_file = lambda area, clock, day: (
        qualified_path(day) if area == "qualification" else old.work_file(area, clock, day)
    )


def prepare_day(day: str) -> dict:
    orig = old.work_file("qualification", "maintenance", day)
    previous = read_json(orig.with_suffix(".json"))
    src = sources[day]
    check_pin(orig, src["qualification"])
    tech = old.work_file("daily", "maintenance", day)
    check_pin(tech, src["technology"])
    qualified = pd.read_parquet(orig)
    keep = qualified.loc[qualified.eligible, "ts_code"]
    assert len(keep) == src["eligible_rows"]
    qualified["eligible"] = qualify(qualified)
    path = qualified_path(day)
    path.parent.mkdir(exist_ok=True, parents=True)
    parquet_atomic(qualified, path)
    digest = sha(path)
    count = int(qualified.eligible.sum())
    note = {
        "day": day,
        "clock": "maintenance",
        "source_sha256": previous["source_sha256"],
        "old_qualification": src["qualification"],
        "fields": list(qualified),
        "sha256": digest,
        "original_rows": len(keep),
        "eligible_rows": count,
        "unresolved_other_eligible": int(
            (qualified.other_eligible & qualified.finance_state.eq("unresolved")).sum()
        ),
    }
    save(path.with_suffix(".json"), note)
    fields = columns[day]
    data, actual = native.prep_source(
        day, "maintenance", [c for c in fields if c not in native.KEYS], events, disclosure
    )
    assert actual == {**src, "qualification": digest, "eligible_rows": count}
    clean = data[fields]
    assert set(clean.ts_code) == set(qualified.loc[qualified.eligible, "ts_code"])
    output = frame_path(day)
    output.parent.mkdir(exist_ok=True, parents=True)
    parent = output.with_suffix(".original.parquet")
    parquet_atomic(clean.loc[clean.ts_code.isin(keep)].reset_index(drop=True), parent)
    check_pin(parent, pins[day])
    parquet_atomic(clean, output)
    parent.unlink()
    return {
        **note,
        "input_sha256": sha(output),
        "original_input": pins[day],
        "technology": src["technology"],
    }


def span(dates: list[str], checkpoint: str, prefix: str) -> str:
    market = providers[0]
    replay = MarketReplay(market, WORK / "checkpoints")
    replay.state = MacdState.load(Path(checkpoint), market.days, market.pins[CALENDAR], prefix)
    assert replay.state.n_days == market.positions[dates[0]]
    target = set(dates)
    results = {}
    for day, macd, current in replay.prices():
        if day in target:
            old.process_day(day, macd, current, providers)
            results[day] = prepare_day(day)
        if day == dates[-1]:
            break
    assert list(results) == dates
    save(OUT / "days" / (dates[0] + ".json"), {"freeze": sha(OUT / "freeze.json"), "days": results})
    print(f"逐日输入已核对 {dates[0]} 至 {dates[-1]}，共 {len(dates)} 日", flush=True)
    return dates[0]


def complete(dates: list[str]) -> bool:
    path = OUT / "days" / (dates[0] + ".json")
    if not path.is_file():
        return False
    pin = read_json(path)
    assert pin["freeze"] == sha(OUT / "freeze.json") and list(pin["days"]) == dates
    for day, info in pin["days"].items():
        if not frame_path(day).is_file():
            return False
        check_pin(frame_path(day), info["input_sha256"])
        check_pin(qualified_path(day), info["sha256"])
    return True


def run() -> None:
    freeze()
    for name, digest in read_json(BASE / "delivery.json")["methods"].items():
        check_pin(BASE / "methods" / name, digest)
    days = sorted(input_plan()[-1])
    chunks = [days[i : i + 50] for i in range(0, len(days), 50)]
    pending = [c for c in chunks if not complete(c)]
    print(f"共 {len(days)} 个独立日期，待处理 {len(pending)} 段", flush=True)
    if pending:
        market = MarketSources(expected(), old.END)
        before = {market.days[market.positions[c[0]] - 1]: c for c in pending}
        last = max(before)
        replay = MarketReplay(market, WORK / "checkpoints", resume_before=pending[0][0])
        with ProcessPoolExecutor(max_workers=5, initializer=init_worker) as pool:
            futures = []

            def enqueue(day: str) -> None:
                if day in before:
                    futures.append(
                        pool.submit(
                            span, before[day], str(replay.checkpoint()), replay.state.prefix
                        )
                    )

            if replay.state.n_days:
                enqueue(market.days[replay.state.n_days - 1])
            for day, _, _ in replay.prices():
                enqueue(day)
                for job in futures:
                    if job.done():
                        job.result()
                if day == last:
                    break
            for job in as_completed(futures):
                job.result()
            assert len(futures) == len(pending)
    save(
        OUT / "days.json",
        {
            "freeze": sha(OUT / "freeze.json"),
            "count": len(days),
            "spans": {c[0]: sha(OUT / "days" / (c[0] + ".json")) for c in chunks},
        },
    )


if __name__ == "__main__":
    run()
