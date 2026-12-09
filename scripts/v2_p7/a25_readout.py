"""核对百万元历史窗口、同仓位现金归因以及 A2.5 的事前裁决。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a24_accounts import original
from scripts.v2_p7.a24_metrics import (
    BLOCK,
    REPEATS,
    SEED,
    decide,
    matched_cash,
    metrics,
    paired_intervals,
)
from scripts.v2_p7.a24_readout import comparison, indices, windows
from scripts.v2_p7.a25_financial_universe import OUT, check_pin, freeze, read_json, save, sha
from scripts.v2_p7.a25_trades import ARMS, actual_fills, books, fill_tables, lot_results, ranking


def plot(ledgers: list[pd.DataFrame], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as dates
    import matplotlib.pyplot as plt

    with plt.rc_context(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    ):
        fig, axes = plt.subplots(
            2, 1, figsize=(10, 5.6), sharex=True, height_ratios=[1.6, 1], layout="constrained"
        )
        for label, frame, color in zip(ARMS, ledgers, ["#28557c", "#bc581f"], strict=True):
            d = pd.to_datetime(frame.trade_date, format="%Y%m%d")
            nav = frame.total_value / 10000
            axes[0].plot(d, nav, color=color, label=label, lw=1.4)
            axes[1].plot(d, (nav / nav.cummax() - 1) * 100, color=color, lw=1.2)
        axes[0].set(title="100 万元连续账户，交易费用已扣除", ylabel="账户权益（万元）")
        axes[1].set(ylabel="距各自高点（%）")
        for ax in axes:
            ax.axvspan(
                pd.Timestamp("2023-05-08"), pd.Timestamp("2024-02-05"), color="#555d68", alpha=0.10
            )
            ax.axvline(pd.Timestamp("2025-12-12"), color="#777777", ls="--", lw=1)
            ax.grid(axis="y", alpha=0.2)
        axes[1].xaxis.set_major_formatter(dates.DateFormatter("%Y"))
        axes[1].xaxis.set_major_locator(dates.YearLocator())
        axes[0].legend(frameon=False)
        fig.savefig(path, dpi=160)
        plt.close(fig)


def run() -> None:
    freeze()
    manifests = {arm: read_json(OUT / ("accounts_" + arm + ".json")) for arm in ARMS}
    index, index_proof = indices()
    tables = fill_tables()
    ranks, names = ranking(tables)
    fills = actual_fills(tables, names)
    cash, intervals, details, pairs, short_windows = {}, {}, [], [], []
    for scope in original.SCOPES:
        navs = []
        for arm, folder in zip(ARMS, books(scope), strict=True):
            marker = OUT / "accounts" / scope / (arm + ".json")
            check_pin(marker, manifests[arm][scope])
            check_pin(
                folder / "receipt.json",
                read_json(marker)["control" if arm == "A2.0" else "candidate"],
            )
            rec = original.verify_closed(folder)
            nav = pd.read_parquet(folder / "daily_nav.parquet")
            assert nav.trade_date.tolist() == original.days(
                rec["stats"]["left"], rec["stats"]["right"]
            )
            assert nav.total_value.iat[0] == original.CASH
            navs.append(nav)
        np.testing.assert_array_equal(navs[0].trade_date, navs[1].trade_date)
        if scope == "rolling":
            plot(navs, OUT / "continuous_paths.png")
        short_bounds = {"rolling": ("20231229", "20240205"), "2026": ("20260930", "20261029")}
        if scope in short_bounds:
            begin, finish = short_bounds[scope]
            for arm, nav in zip(ARMS, navs, strict=True):
                part = nav.loc[nav.trade_date.between(begin, finish)]
                short_windows.append(
                    {"scope": scope, "arm": arm, "start": begin, "end": finish, **metrics(part)}
                )
        for name, left, right in windows(
            scope, navs[0].trade_date.iat[0], navs[0].trade_date.iat[-1]
        ):
            daily = [nav.loc[nav.trade_date.between(left, right)] for nav in navs]
            assert all(t.trade_date.iat[0] == left and t.trade_date.iat[-1] == right for t in daily)
            stats = [metrics(t) for t in daily]
            cash[name] = matched_cash(*daily)
            details.extend(
                {"window": name, "arm": arm, "start": left, "end": right, **s}
                for arm, s in zip(ARMS, stats, strict=True)
            )
            row = comparison(name, scope, left, right, stats, index, ranks, tables[scope])
            subset = fills.loc[fills.scope.eq(scope) & fills.date.gt(left) & fills.date.le(right)]
            financial = subset.loc[subset.finance_state.eq("financial")]
            candidates = subset.loc[subset.arm.eq("A2.5")]
            row.update(
                financial_buys=len(financial),
                financial_buy_amount=financial.amount.sum(),
                new_buys=len(candidates),
                new_buy_amount=candidates.amount.sum(),
            )
            pairs.append(row)
            if name == "main":
                intervals = paired_intervals(*daily)
    detail = pd.DataFrame(details)
    detail.to_csv(OUT / "window_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(OUT / "paired_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(short_windows).to_csv(
        OUT / "weak_account_slices.csv", index=False, encoding="utf-8-sig"
    )
    save(OUT / "cash_comparison.json", cash)
    lookup = {r["window"]: r for r in pairs}
    annual = [lookup[str(i)] for i in range(2019, 2027)]
    ruling = decide(lookup["main"], lookup["stress"], annual, intervals)
    save(
        OUT / "verdict.json",
        {
            "freeze": sha(OUT / "freeze.json"),
            "index": index_proof,
            "block_days": BLOCK,
            "replicates": REPEATS,
            "seed": SEED,
            "intervals": intervals,
            **ruling,
            "sse_up": [r["window"] for r in annual if r["sse_return"] > 0],
        },
    )
    lot_results(detail, fills)
    print("主窗、固定窗、压力段和五批成交已核对", flush=True)


if __name__ == "__main__":
    run()
