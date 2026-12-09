"""从原生现金账户和签名日榜读取 A2.4 的预登记窗口。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a24_inputs import (
    OUT,
    ROOT,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a24_metrics import (
    BLOCK,
    REPEATS,
    SEED,
    decide,
    matched_cash,
    metrics,
    paired_intervals,
    rank_days,
    trades_in,
)
from scripts.v2_p7.a24_plot import plot_accounts
from scripts.v2_p7.a24_score_inputs import routes
from scripts.v2_p7.a24_serving_audit import run as audit_serving

enter_methods()
from accounts_readout import INDEX_CODES, indices


def rank_comparisons() -> pd.DataFrame:
    parts = []
    pins = read_json(OUT / "scores.json")
    for route, _, old in routes():
        where = OUT / "scores" / route
        check_pin(where / "receipt.json", pins[route])
        pin = read_json(where / "receipt.json")
        tables = []
        for folder, digest in (
            (old, pin["original_score_sha256"]),
            (where, pin["files"]["full.parquet"]),
        ):
            path = folder / "full.parquet"
            check_pin(path, digest)
            tables.append(pd.read_parquet(path, columns=["trade_date", "ts_code", "rank", "score"]))
        parts.append(
            rank_days(*tables, pin["dates"]).assign(
                route=route, scope=route.split("/")[1] if route.startswith("fixed/") else "rolling"
            )
        )
    ranks = pd.concat(parts, ignore_index=True)
    assert not ranks.duplicated(["scope", "date"]).any()
    ranks.to_parquet(OUT / "rank_days.parquet", index=False, compression="zstd")
    return ranks


def windows(scope: str, first: str, last: str) -> list[tuple[str, str, str]]:
    if scope == "rolling":
        assert (first, last) == ("20181126", "20261029")
        return [
            ("main", first, "20251212"),
            ("extended", first, last),
            ("stress", "20230508", "20240205"),
        ]
    return [(scope, first, last)]


def comparison(
    name: str,
    scope: str,
    left: str,
    right: str,
    stats: list[dict],
    index: pd.DataFrame,
    ranks: pd.DataFrame,
    buys: list[pd.DataFrame],
) -> dict:
    a, b = stats
    daily = ranks.loc[ranks.scope.eq(scope) & ranks.date.between(left, right)]
    ranked = daily.loc[daily.comparable]
    difference = {
        key + "_change": b[key] - a[key]
        for key in ("end_equity", "return", "cagr", "natural_cagr", "fees", "mean_exposure")
    }
    return {
        "window": name,
        "scope": scope,
        "start": left,
        "end": right,
        **difference,
        "mdd_narrow": a["mdd"] - b["mdd"],
        "normalized_profit_change": (b["return"] - a["return"]) * original.CASH,
        **{
            k + "_return": float(index.at[right, c] / index.at[left, c] - 1)
            for k, c in INDEX_CODES.items()
        },
        "rank_days": len(daily),
        "comparable_rank_days": len(ranked),
        "base_unranked": int(daily.base_rows.eq(0).sum()),
        "new_unranked": int(daily.new_rows.eq(0).sum()),
        "mean_top_replaced": float(ranked.top_replaced.mean()),
        "changed_top_days": int(ranked.top_replaced.gt(0).sum()),
        **trades_in(buys, left, right),
    }


def run() -> None:
    freeze()
    audit_serving()
    note = read_json(OUT / "metrics_note.json")
    assert note["freeze"] == sha(OUT / "freeze.json")
    check_pin(ROOT / note["path"], note["sha256"])
    manifests = {arm: read_json(OUT / ("accounts_" + arm + ".json")) for arm in ("A2.0", "A2.4")}
    index, index_proof = indices()
    ranks = rank_comparisons()
    details, pairs, intervals = [], [], {}
    cash = {}
    for scope in original.SCOPES:
        area = OUT / "accounts" / scope
        sources, buys = [], []
        for arm, where in (("A2.0", original.baseline(scope)), ("A2.4", area / "candidate")):
            marker = area / (arm + ".json")
            check_pin(marker, manifests[arm][scope])
            record = read_json(marker)
            check_pin(where / "receipt.json", record["control" if arm == "A2.0" else "candidate"])
            ledger = original.verify_closed(where)
            nav = pd.read_parquet(where / "daily_nav.parquet")
            assert nav.trade_date.tolist() == original.days(
                ledger["stats"]["left"], ledger["stats"]["right"]
            )
            assert nav.total_value.iat[0] == original.CASH
            sources.append(nav)
            buys.append(
                pd.read_parquet(where / "checked_buys.parquet", columns=["date", "stock", "shares"])
            )
        np.testing.assert_array_equal(sources[0].trade_date, sources[1].trade_date)
        if scope == "rolling":
            plot_accounts(sources, OUT / "continuous_paths.png")
        for name, left, right in windows(
            scope, sources[0].trade_date.iat[0], sources[0].trade_date.iat[-1]
        ):
            daily = [x.loc[x.trade_date.between(left, right)] for x in sources]
            assert all(x.trade_date.iat[0] == left and x.trade_date.iat[-1] == right for x in daily)
            stats = [metrics(x) for x in daily]
            cash[name] = matched_cash(*daily)
            details.extend(
                {"window": name, "arm": arm, "start": left, "end": right, **s}
                for arm, s in zip(manifests, stats, strict=True)
            )
            pairs.append(comparison(name, scope, left, right, stats, index, ranks, buys))
            if name == "main":
                intervals = paired_intervals(*daily)
    pd.DataFrame(details).to_csv(OUT / "window_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(OUT / "paired_windows.csv", index=False, encoding="utf-8-sig")
    save(OUT / "cash_comparison.json", cash)
    lookup = {r["window"]: r for r in pairs}
    annual = [lookup[str(year)] for year in range(2019, 2027)]
    ruling = decide(lookup["main"], lookup["stress"], annual, intervals)
    save(
        OUT / "verdict.json",
        {
            "freeze": sha(OUT / "freeze.json"),
            "metrics_note": sha(OUT / "metrics_note.json"),
            "index": index_proof,
            "block_days": BLOCK,
            "replicates": REPEATS,
            "seed": SEED,
            "intervals": intervals,
            **ruling,
            "sse_up": [r["window"] for r in annual if r["sse_return"] > 0],
            "a20_up": [
                r["window"]
                for r in annual
                if next(
                    x["return"]
                    for x in details
                    if x["window"] == r["window"] and x["arm"] == "A2.0"
                )
                > 0
            ],
            "files": {
                n: sha(OUT / n)
                for n in (
                    "window_metrics.csv",
                    "paired_windows.csv",
                    "rank_days.parquet",
                    "continuous_paths.png",
                    "cash_comparison.json",
                )
            },
        },
    )
    print(f"已封存 {len(pairs)} 个窗口、{len(details)} 条账户读数与原始裁决", flush=True)


if __name__ == "__main__":
    run()
