"""从 A2.0 原始证券键重建 A2.1 的逐日字段年龄和成熟行业超额收益。"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a21_age_sources import (
    BASE, END, FIRST, OUT, ROOT, IndustrySources, LabelSources, check_pin, check_sample,
    economic_labels, finance_states, frozen, partition, qualification, read_json, sha, write_json,
)


class DailyFinance:
    """按事件推进最近状态，保留同一可用日最后一条逐字段状态。"""

    def __init__(self, events: pd.DataFrame) -> None:
        self.events = events
        self.dates = pd.DatetimeIndex(events["_effective"])
        self.last = 0
        self.positions: dict[str, int] = {}

    def at(self, day: pd.Timestamp, codes: pd.Index) -> pd.DataFrame:
        stop = int(self.dates.searchsorted(day, side="right"))
        if stop < self.last:
            raise ValueError(f"财务游标回退到 {day}")
        rows = self.events.iloc[self.last:stop]
        self.positions.update(zip(rows.ts_code, rows.index, strict=True))
        self.last = stop
        index = pd.Series(codes.map(self.positions), index=codes).dropna().astype(int)
        state = self.events.iloc[index].set_index("ts_code").reindex(codes)
        if state[["inv_turn_first", "_first"]].gt(day).any().any():
            raise ValueError(f"{day} 出现未可用的财务值")
        if state.inv_turn.notna().ne(state.inv_turn_release.notna()).any():
            raise ValueError(f"{day} 字段数值与时钟缺失状态不一致")
        return state


def date_number(values: pd.Series) -> pd.Series:
    return (values.dt.year * 10000 + values.dt.month * 100 + values.dt.day).astype("Int32")


def build_day(day: str, ranks: pd.Series, current: pd.DataFrame, sector: pd.DataFrame,
              caps: pd.Series, labels: pd.DataFrame) -> pd.DataFrame:
    date = pd.Timestamp(day)
    field = current.reindex(ranks.index)
    info = labels.reindex(ranks.index)
    if ranks.index.difference(labels.index).size:
        raise ValueError(f"{day} 可选证券在行情母体中缺行")
    panel = pd.DataFrame({"rank": ranks, "inv_turn": field.inv_turn,
                          "field_age": (date - field.inv_turn_release).dt.days.astype("Int32"),
                          "report_age": (date - field._release).dt.days.astype("Int32"),
                          "field_period": pd.to_numeric(field.inv_turn_end_date).astype("Int32"),
                          "report_period": pd.to_numeric(field.end_date).astype("Int32"),
                          "field_release": date_number(field.inv_turn_release),
                          "field_first": date_number(field.inv_turn_first),
                          "field_update": field.inv_turn_update_flag.astype("string"),
                          "report_release": date_number(field._release),
                          "report_first": date_number(field._first),
                          "total_mv_wan": caps.reindex(ranks.index),
                          "sector": sector.sw_l1_code.reindex(ranks.index),
                          "maturity": info.maturity, "maturity_status": info.maturity_status,
                          "neutral_return": info.neutral_return}, index=ranks.index)
    panel["trade_date"] = day
    return panel.reset_index()


def run() -> None:
    started = time.monotonic()
    prereg = frozen()
    ranked, checks = qualification()
    ledger = read_json(BASE / "history_source_files.json")["market"]
    labels = LabelSources(ledger)
    calendar = pd.DatetimeIndex(pd.to_datetime(labels.days, format="%Y%m%d"))
    expected = [d for d in labels.days if FIRST <= d <= END]
    if sorted(ranked) != expected:
        raise ValueError("A2.0 评分日与完整上交所日历不同")
    events, finance = finance_states(calendar)
    financial = DailyFinance(events)
    industries = IndustrySources()
    artifacts, samples, size_pins = {}, [], {}
    target = OUT / "panel"
    target.mkdir(exist_ok=True)
    years = sorted({day[:4] for day in expected})
    for year in years:
        pieces = []
        for day in (d for d in expected if d.startswith(year)):
            raw = labels.returns(day, END)
            sector = industries.at(day, raw.index)
            economic = economic_labels(raw, sector)
            basic = partition("raw/daily_basic", day)
            key = basic.relative_to(ROOT).as_posix()
            size_pins[key] = check_pin(basic, ledger[key])
            size = pd.read_parquet(basic, columns=["ts_code", "total_mv"]).set_index(
                "ts_code", verify_integrity=True)["total_mv"]
            sample = (BASE / f"sample_finance_{day}.parquet").is_file()
            current = financial.at(pd.Timestamp(day), raw.index if sample else ranked[day].index)
            if sample:
                samples.append(check_sample(day, current, sector, size, raw.tradable))
            pieces.append(build_day(day, ranked[day], current, sector, size, economic))
        path = target / f"{year}.parquet"
        frame = pd.concat(pieces, ignore_index=True)
        frame.to_parquet(path, index=False, compression="zstd")
        artifacts[path.name] = {"sha256": sha(path), "rows": len(frame), "days": len(pieces)}
        print(f"{year} 已落 {len(frame):,} 个股票日，耗时 {time.monotonic()-started:.1f} 秒", flush=True)
    if set(labels.hashes).difference(ledger):
        raise ValueError("存在未与 A2.0 核对的行情来源")
    receipt = {"control": "A2.0", "candidate": "A2.1", "frozen_at": prereg["frozen_at"],
               "freeze_sha256": sha(OUT / "freeze.json"), "qualification": checks,
               "finance": finance, "industry_source": industries.hashes, "price_inputs": labels.hashes,
               "size_inputs": size_pins, "samples": samples, "panel": artifacts,
               "code": {name: sha(Path(__file__).with_name(name)) for name in
                        ("a21_age_sources.py", "a21_age_panel.py")}}
    write_json(OUT / "panel_receipt.json", receipt)


if __name__ == "__main__":
    run()
