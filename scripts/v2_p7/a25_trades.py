"""对齐 A2.0、A2.5 的同日名单与实际买入，并核对五批的逐笔净损益。"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a25_financial_universe import OUT, ROOT, check_pin, qualified_path, read_json

ARMS = ("A2.0", "A2.5")
FOCUS = {
    "rolling": (["20240103", "20240117", "20240131"], "20240205"),
    "2026": (["20260930", "20261021"], "20261029"),
}
FILL = [
    "date",
    "stock",
    "signal_date",
    "ranking_date",
    "actual_input_rank",
    "shares",
    "amount",
    "cost",
]
FIN = ["finance_state", "finance_evidence", "l1_name", "comp_type"]


def books(scope: str) -> tuple[Path, Path]:
    from scripts.v2_p7.a24_accounts import original

    return original.baseline(scope), OUT / "accounts" / scope / "candidate"


def rank_slice(
    left: pd.DataFrame, right: pd.DataFrame, financial: pd.DataFrame, bought: set[str]
) -> tuple[dict, pd.DataFrame]:
    indices = [frame.set_index("ts_code") for frame in (left, right)]
    assert all(frame.index.is_unique for frame in indices)
    old, new = indices
    tops = [set(frame.index[frame["rank"].le(20)]) for frame in indices]
    incoming, leaving = tops[1] - tops[0], tops[0] - tops[1]
    comparable = bool(len(left) and len(right))
    if comparable:
        assert set(old.index).issubset(new.index) and len(incoming) == len(leaving)
        assert all(financial.at[code, "finance_state"] == "financial" for code in incoming)
    keys = sorted(set.union(*tops, bought))
    info = financial.reindex(keys)[FIN].copy()
    assert info.finance_state.notna().all()
    for name, frame in zip(("base", "new"), indices, strict=True):
        info[name + "_rank"] = frame["rank"].reindex(keys).astype("Int64")
        info[name + "_score"] = frame.score.reindex(keys)
    info["old_top"] = info.index.isin(tops[0])
    info["new_top"] = info.index.isin(tops[1])
    summary = {
        "base_rows": len(left),
        "new_rows": len(right),
        "comparable": comparable,
        "top_replaced": len(leaving) if comparable else None,
        "entered": len(incoming),
        "left_top": len(leaving),
        "financial_top": int((info.finance_state.eq("financial") & info.new_top).sum()),
    }
    return summary, info.rename_axis("stock").reset_index()


def fill_tables() -> dict:
    from scripts.v2_p7.a24_accounts import original

    tables = {}
    for scope in original.SCOPES:
        fills = []
        for arm, folder in zip(ARMS, books(scope), strict=True):
            receipt = original.verify_closed(folder)
            path = folder / "checked_buys.parquet"
            check_pin(path, receipt["files"][path.name])
            frame = pd.read_parquet(path, columns=FILL)
            assert not frame.duplicated(["date", "stock"]).any()
            fills.append(frame.assign(arm=arm, scope=scope))
        tables[scope] = fills
    return tables


def ranking(tables: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from scripts.v2_p7.a24_score_inputs import routes

    manifest = read_json(OUT / "scores.json")
    day_rows, selections = [], []
    wanted = {
        (scope, day): set(frame.stock)
        for scope, fills in tables.items()
        for day, frame in pd.concat(fills).groupby("ranking_date")
    }
    for route, _, parent in routes():
        directory = OUT / "scores" / route
        check_pin(directory / "receipt.json", manifest[route])
        pin = read_json(directory / "receipt.json")
        scope = route.split("/")[1] if route.startswith("fixed/") else "rolling"
        groups, empty = [], None
        for folder, h in (
            (parent, pin["original_score_sha256"]),
            (directory, pin["files"]["full.parquet"]),
        ):
            path = folder / "full.parquet"
            check_pin(path, h)
            frame = pd.read_parquet(path, columns=["trade_date", "ts_code", "rank", "score"])
            groups.append(dict(tuple(frame.groupby("trade_date", sort=False))))
            empty = frame.iloc[:0]
        for day in pin["dates"]:
            path = qualified_path(day)
            check_pin(path, pin["day_sources"][day]["qualification"])
            qualified = pd.read_parquet(path, columns=["ts_code", *FIN]).set_index("ts_code")
            assert qualified.index.is_unique
            row, names = rank_slice(
                groups[0].get(day, empty),
                groups[1].get(day, empty),
                qualified,
                wanted.get((scope, day), set()),
            )
            day_rows.append({"scope": scope, "route": route, "date": day, **row})
            if not names.empty:
                selections.append(names.assign(scope=scope, route=route, ranking_date=day))
    daily, names = pd.DataFrame(day_rows), pd.concat(selections, ignore_index=True)
    assert not daily.duplicated(["scope", "date"]).any()
    assert not names.duplicated(["scope", "ranking_date", "stock"]).any()
    daily.to_parquet(OUT / "rank_days.parquet", index=False, compression="zstd")
    names.to_parquet(OUT / "rank_and_fill_names.parquet", index=False, compression="zstd")
    return daily, names


def actual_fills(tables: dict, names: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for scope, fills in tables.items():
        for flank, frame in zip(("base", "new"), fills, strict=True):
            joined = frame.merge(
                names, on=["scope", "ranking_date", "stock"], how="left", validate="many_to_one"
            )
            assert joined[flank + "_rank"].eq(joined.actual_input_rank).fillna(False).all()
            assert joined.finance_state.isin(["non_financial", "financial"]).all()
            if flank == "base":
                assert joined.finance_state.eq("non_financial").all()
            selected.append(joined)
    union = pd.concat(selected, ignore_index=True)
    keys = ["scope", "date", "stock"]
    counts = union.groupby(keys).arm.transform("size")
    assert counts.isin([1, 2]).all()
    union["both_filled"] = counts.eq(2)
    union.to_parquet(OUT / "actual_buys.parquet", index=False, compression="zstd")
    return union


def lots_method() -> Callable[[str, Path, str, str], tuple[pd.DataFrame, dict]]:
    directory = ROOT / "data/reports/v2_a20_weak_mechanisms_20261208"
    path = directory / "industry_and_stress.py"
    check_pin(path, read_json(directory / "industry_stress_checks.json")["method"])
    spec = importlib.util.spec_from_file_location("a20_historical_lot_attribution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.attribution


def funding_bridge(base_buy: float, base_net: float, new_buy: float, new_net: float) -> dict:
    """将同批净损益变化拆为按原买入额的回报变化、按候选回报的金额变化。"""
    if min(base_buy, new_buy) <= 0:
        return {"available": False, "net_change": new_net - base_net}
    base_rate, new_rate = base_net / base_buy, new_net / new_buy
    same_amount = base_buy * (new_rate - base_rate)
    amount_effect = (new_buy - base_buy) * new_rate
    np.testing.assert_allclose(
        same_amount + amount_effect, new_net - base_net, rtol=1e-12, atol=1e-7
    )
    return {
        "available": True,
        "base_rate": base_rate,
        "new_rate": new_rate,
        "net_change": new_net - base_net,
        "same_original_amount_effect": same_amount,
        "different_amount_effect": amount_effect,
    }


def weak_names(ledger: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """逐股展示五天进出前二十、实际成交股数及同终点费后损益。"""
    rows = []
    keys = ["scope", "ranking_date", "stock"]
    for scope, (days, _) in FOCUS.items():
        chosen = names.loc[names.scope.eq(scope) & names.ranking_date.isin(days)].copy()
        window = "stress" if scope == "rolling" else "2026"
        positions = ledger.loc[ledger.window.eq(window) & ledger.ranking_date.isin(days)]
        for arm, prefix in zip(ARMS, ("base", "new"), strict=True):
            filled = (
                positions.loc[positions.arm.eq(arm)]
                .groupby(keys)
                .agg(
                    buy_dates=("buy_date", lambda dates: ",".join(sorted(dates))),
                    shares=("share_bought", "sum"),
                    buy=("buy", "sum"),
                    net=("net", "sum"),
                )
            )
            chosen = chosen.merge(
                filled.add_prefix(prefix + "_"), on=keys, how="left", validate="one_to_one"
            )
        chosen = chosen.loc[
            chosen.old_top.ne(chosen.new_top) | chosen.base_buy.notna() | chosen.new_buy.notna()
        ]
        rows.append(chosen)
    return pd.concat(rows, ignore_index=True).sort_values(
        ["ranking_date", "new_rank", "base_rank", "stock"]
    )


def lot_results(details: pd.DataFrame, fills: pd.DataFrame) -> None:
    attribution = lots_method()
    pieces = []
    for row in details.itertuples():
        scope = "rolling" if row.window in ("main", "extended", "stress") else row.window
        folder = books(scope)[ARMS.index(row.arm)]
        positions, _ = attribution(row.arm, folder, row.start, row.end)
        match = fills.loc[
            fills.arm.eq(row.arm) & fills.scope.eq(scope),
            ["stock", "date", "ranking_date", "finance_state", "both_filled"],
        ]
        part = positions.merge(
            match.rename(columns={"date": "buy_date"}),
            on=["stock", "buy_date", "ranking_date"],
            how="left",
            validate="one_to_one",
        )
        assert part.finance_state.notna().all()
        np.testing.assert_allclose(part.net.sum(), row.profit, rtol=0, atol=1e-6)
        pieces.append(part.assign(window=row.window, scope=scope))
    ledger = pd.concat(pieces, ignore_index=True)
    ledger.to_parquet(OUT / "lot_pnl.parquet", index=False, compression="zstd")
    weak_names(ledger, pd.read_parquet(OUT / "rank_and_fill_names.parquet")).to_csv(
        OUT / "weak_names.csv", index=False, encoding="utf-8-sig"
    )
    grouped = ledger.groupby(["window", "arm", "finance_state", "both_filled"], sort=False).agg(
        lots=("net", "size"), net=("net", "sum"), buy=("buy", "sum"), fees=("fees", "sum")
    )
    grouped.to_csv(OUT / "pnl_by_finance.csv", encoding="utf-8-sig")
    batches = []
    for scope, (days, end) in FOCUS.items():
        window = "stress" if scope == "rolling" else "2026"
        focus = ledger.loc[ledger.window.eq(window) & ledger.ranking_date.isin(days)]
        assert focus.end.eq(end).all()
        lookup = focus.groupby(["ranking_date", "arm"])
        for day in days:
            for arm in ARMS:
                sub = (
                    lookup.get_group((day, arm)) if (day, arm) in lookup.groups else focus.iloc[:0]
                )
                financial = sub.finance_state.eq("financial")
                batches.append(
                    {
                        "scope": scope,
                        "ranking_date": day,
                        "arm": arm,
                        "end": end,
                        "lots": len(sub),
                        "buy": sub.buy.sum(),
                        "fees": sub.fees.sum(),
                        "net": sub.net.sum(),
                        "financial_lots": int(financial.sum()),
                        "financial_buy": sub.loc[financial, "buy"].sum(),
                        "financial_net": sub.loc[financial, "net"].sum(),
                        "only_this_arm": ",".join(sub.loc[~sub.both_filled, "stock"].sort_values()),
                        "financial_stocks": ",".join(sub.loc[financial, "stock"].sort_values()),
                    }
                )
    batch_frame = pd.DataFrame(batches)
    batch_frame.to_csv(OUT / "weak_batches.csv", index=False, encoding="utf-8-sig")
    bridges = []
    for (scope, day), group in batch_frame.groupby(["scope", "ranking_date"], sort=False):
        left, right = group.set_index("arm").loc[list(ARMS)].itertuples()
        bridges.append(
            {
                "scope": scope,
                "ranking_date": day,
                **funding_bridge(left.buy, left.net, right.buy, right.net),
            }
        )
    pd.DataFrame(bridges).to_csv(OUT / "weak_batch_funding.csv", index=False, encoding="utf-8-sig")
