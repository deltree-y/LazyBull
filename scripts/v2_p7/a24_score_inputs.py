"""重建每个评分日的原始候选横截面，并核对 A2.0 的四个来源指纹。"""

from __future__ import annotations

import time
from pathlib import Path

import pyarrow as pa
from loguru import logger

from scripts.v2_p7.a24_inputs import (
    BASE,
    OUT,
    WORK,
    YEAR,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a_v2_step0_r3_inputs import input_spec, parquet_atomic

enter_methods()
import score_models as native


def routes() -> list[tuple[str, str, Path]]:
    inv = read_json(BASE / "input_inventory.json")
    rows = [
        ("rolling/" + s["segment"], s["group"], BASE / "scores/maintenance/rolling" / s["segment"])
        for s in inv["segments"]
    ]
    for s in inv["annual"]:
        year = s["year"]
        where = YEAR / "scores" if year == "2026" else BASE / "scores/maintenance/fixed" / year
        model = "yearend_2025" if year == "2026" else s["fixed_group"]
        rows.append(("fixed/" + year, model, where))
    return rows


def frame_path(day: str) -> Path:
    return WORK / "score_inputs" / day[:6] / (day + ".parquet")


def source_model(group: str) -> Path:
    return YEAR / "fit" if group == "yearend_2025" else BASE / "models/maintenance" / group


def prepare() -> None:
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    fam, report = input_spec()
    announcements = list(dict.fromkeys([*fam, *sum(fam.values(), []), *report]))
    needed, source = {}, {}
    for route, g, where in routes():
        pin = read_json(where / "receipt.json")
        assert pin["clock"] == "maintenance" and pin["group"] == g
        registry = source_model(g) / "receipt.json"
        check_pin(registry, pin["models_sha256"])
        cols = read_json(registry)["arms"]["full"]["columns"]
        for day in pin["dates"]:
            needed.setdefault(day, []).extend(cols)
            old = pin["day_sources"][day]
            normal = {
                k: old[k] for k in ("mother", "announcements", "qualification", "eligible_rows")
            }
            normal["technology"] = old.get("archive_technology_with_labels", old["technology"])
            if day in source:
                assert source[day] == normal
            source[day] = normal
    disclosure = native.disclosure_source()
    native.work_file = lambda area, clock, day: WORK / area / clock / (day + ".parquet")
    result = {}
    for i, day in enumerate(sorted(needed)):
        path = frame_path(day)
        fields = list(dict.fromkeys([*native.KEYS, *needed[day], *fam]))
        assert not {
            "_label",
            "_weight",
            "maturity",
            "buy_day",
            "neutral_return",
            "raw_return",
        }.intersection(fields)
        note = path.with_suffix(".json")
        if note.is_file():
            pin = read_json(note)
            assert pin["fields"] == fields and pin["sources"] == source[day]
            check_pin(path, pin["sha256"])
        else:
            while not (WORK / "daily/maintenance" / (day + ".json")).is_file():
                time.sleep(10)
            features = [n for n in fields if n not in native.KEYS]
            frame, derived = native.prep_source(
                day, "maintenance", features, announcements, disclosure
            )
            if derived != source[day]:
                raise ValueError(f"{day} 母表或股票池与 A2.0 不符 {derived} {source[day]}")
            path.parent.mkdir(exist_ok=True, parents=True)
            parquet_atomic(frame[fields], path)
            pin = {"sources": derived, "fields": fields, "sha256": sha(path)}
            save(note, pin)
        result[day] = pin["sha256"]
        if i % 150 == 0:
            print(f"评分横截面 {i+1}/{len(needed)} {day}", flush=True)
    save(
        OUT / "score_inputs.json",
        {"dates": result, "groups": {route: g for route, g, _ in routes()}},
    )


if __name__ == "__main__":
    prepare()
