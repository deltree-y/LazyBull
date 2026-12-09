"""从正式归档独立核对扩大股票池的逐日资格、三种子日榜、成交与窗口裁决。"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a24_metrics import decide, matched_cash, metrics, paired_intervals
from scripts.v2_p7.a24_readout import windows
from scripts.v2_p7.a24_score_inputs import routes, source_model
from scripts.v2_p7.a25_financial_universe import (
    A24,
    OUT,
    ROOT,
    SCORES,
    check_pin,
    freeze,
    qualified_path,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a25_trades import ARMS, FOCUS, books


def eligibility() -> dict[str, set[str]]:
    sign = read_json(OUT / "days.json")
    assert sign["freeze"] == sha(OUT / "freeze.json")
    historic = read_json(A24 / "score_inputs.json")["dates"]
    old_days = {}
    for day, digest in read_json(A24 / "days.json")["spans"].items():
        path = A24 / "days" / (day + ".json")
        check_pin(path, digest)
        old_days.update(read_json(path)["days"])
    observed = {}
    for first, digest in sign["spans"].items():
        file = OUT / "days" / (first + ".json")
        check_pin(file, digest)
        span = read_json(file)
        assert span["freeze"] == sign["freeze"]
        for day, src in span["days"].items():
            assert src["original_input"] == historic[day]
            assert src["old_qualification"] == old_days[day]["qualification"]
            assert src["technology"] == old_days[day]["daily"]
            path = qualified_path(day)
            check_pin(path, src["sha256"])
            frame = pd.read_parquet(path)
            assert frame.trade_date.eq(day).all() and frame.ts_code.is_unique
            admitted = frame.eligible & frame.finance_state.eq("financial")
            expected = frame.other_eligible & frame.finance_state.eq("financial")
            assert admitted.equals(expected)
            assert frame.eligible.sum() == src["eligible_rows"]
            assert not (frame.eligible & frame.finance_state.eq("unresolved")).any()
            frame["eligible"] &= ~admitted
            assert frame.eligible.sum() == src["original_rows"]
            data = BytesIO()
            frame.to_parquet(data, index=False, compression="zstd")
            assert sha256(data.getbuffer()).hexdigest() == src["old_qualification"]
            assert day not in observed
            observed[day] = set(frame.loc[admitted, "ts_code"])
    assert len(observed) == sign["count"] and set(observed) == set(historic)
    prior = ROOT / "data/reports/v2_a20_pool_layers_20261208"
    upstream = pd.read_csv(prior / "financial_input_keys.csv", dtype={"day": str})
    assert all(len(observed[r.day]) == r.confirmed for r in upstream.itertuples())
    return observed


def scores(finance: dict[str, set[str]]) -> dict:
    manifest = read_json(OUT / "scores.json")
    ranks = pd.read_parquet(OUT / "rank_days.parquet").set_index(["route", "date"])
    names = pd.read_parquet(OUT / "rank_and_fill_names.parquet")
    top = {
        key: (set(f.loc[f.old_top, "stock"]), set(f.loc[f.new_top, "stock"]))
        for key, f in names.groupby(["route", "ranking_date"])
    }
    original_rows = common_rows = total = appearances = 0
    absent_counts = [0, 0]
    changed_quality = []
    for route, group, base in routes():
        folder = OUT / "scores" / route
        check_pin(folder / "receipt.json", manifest[route])
        rc = read_json(folder / "receipt.json")
        check_pin(base / "receipt.json", rc["original_receipt"])
        old = read_json(base / "receipt.json")
        assert rc["group"] == group and rc["models_sha256"] == old["models_sha256"]
        model = source_model(group)
        check_pin(model / "receipt.json", old["models_sha256"])
        artifact = read_json(model / "receipt.json")["arms"]["full"]
        check_pin(model / "full" / artifact["file"], artifact["sha256"])
        if route == "fixed/2026":
            assert group == "yearend_2025" and rc["asof"] == "20251231"
        frames = []
        for path, digest in (
            (base, rc["original_score_sha256"]),
            (folder, rc["files"]["full.parquet"]),
        ):
            check_pin(path / "full.parquet", digest)
            df = pd.read_parquet(path / "full.parquet")
            frames.append(dict(tuple(df.groupby("trade_date", sort=False))))
        assert rc["dates"] == old["dates"]
        assert rc["original_no_score"] == old["unscorable_days"]["full"]
        for k, excluded in enumerate((rc["original_no_score"], rc["unscorable_days"]["full"])):
            assert set(frames[k]).isdisjoint(excluded) and set(frames[k]) | set(excluded) == set(
                rc["dates"]
            )
            absent_counts[k] += len(excluded)
        for day in rc["dates"]:
            appearances += 1
            left, right = [f.get(day) for f in frames]
            old_top, new_top = top.get((route, day), (set(), set()))
            row = ranks.loc[route, day]
            boards = [left, right]
            for frame, recorded in zip(boards, (old_top, new_top), strict=True):
                actual = set() if frame is None else set(frame.head(20).ts_code)
                assert recorded == actual
            if (left is None) != (right is None):
                changed_quality.append(
                    {"route": route, "day": day, "new_ranked": right is not None}
                )
            if left is not None:
                original_rows += len(left)
            if right is not None:
                total += len(right)
                assert right.ts_code.is_unique and right.score.is_monotonic_decreasing
                np.testing.assert_array_equal(right["rank"], np.arange(1, len(right) + 1))
                assert finance[day].issubset(set(right.ts_code))
            if left is None or right is None:
                continue
            base_codes = set(left.ts_code)
            assert set(right.ts_code) - base_codes == finance[day] and base_codes.isdisjoint(
                finance[day]
            )
            same = right.loc[right.ts_code.isin(base_codes)]
            np.testing.assert_array_equal(same.ts_code, left.ts_code)
            np.testing.assert_array_equal(same[SCORES].to_numpy(), left[SCORES].to_numpy())
            assert len(old_top - new_top) == len(new_top - old_top) == row.top_replaced
            common_rows += len(same)
    return {
        "route_days": appearances,
        "baseline_rows": original_rows,
        "common_score_rows": common_rows,
        "candidate_rows": total,
        "common_seed_values": 3 * common_rows,
        "no_score_route_days": absent_counts,
        "quality_changes": changed_quality,
    }


def signed_navs(scope: str, fills: pd.DataFrame) -> list[pd.DataFrame]:
    navs = []
    for arm, path in zip(ARMS, books(scope), strict=True):
        stamp = OUT / "accounts" / scope / (arm + ".json")
        check_pin(stamp, read_json(OUT / ("accounts_" + arm + ".json"))[scope])
        proof = read_json(stamp)
        assert proof["freeze"] == sha(OUT / "freeze.json")
        if arm == "A2.0":
            assert {"daily", "states", "trades", "attribution"}.issubset(proof["identical_tables"])
        check_pin(path / "receipt.json", proof["control" if arm == "A2.0" else "candidate"])
        record = read_json(path / "receipt.json")
        for name, h in record["files"].items():
            check_pin(path / name, h)
        nav = pd.read_parquet(path / "daily_nav.parquet")
        assert nav.total_value.iat[0] == 1_000_000
        navs.append(nav)
        b = pd.read_parquet(path / "checked_buys.parquet")
        x = fills.loc[fills.arm.eq(arm) & fills.scope.eq(scope)]
        keys = ["date", "stock", "ranking_date", "shares", "amount", "cost", "actual_input_rank"]
        pd.testing.assert_frame_equal(
            b[keys].reset_index(drop=True), x[keys].reset_index(drop=True), check_exact=True
        )
    return navs


def accounts() -> dict:
    metrics_table = pd.read_csv(
        OUT / "window_metrics.csv", dtype={"window": str, "start": str, "end": str}
    ).set_index(["window", "arm"])
    pairs = pd.read_csv(OUT / "paired_windows.csv", dtype={"window": str}).set_index("window")
    fills = pd.read_parquet(OUT / "actual_buys.parquet")
    lots = pd.read_parquet(OUT / "lot_pnl.parquet")
    cash = read_json(OUT / "cash_comparison.json")
    intervals = {}
    for scope in ["rolling", *map(str, range(2019, 2027))]:
        navs = signed_navs(scope, fills)
        for name, start, end in windows(
            scope, navs[0].trade_date.iat[0], navs[0].trade_date.iat[-1]
        ):
            segment = [x.loc[x.trade_date.between(start, end)] for x in navs]
            sim = matched_cash(*segment)
            assert sim == cash[name]
            for arm, nav in zip(ARMS, segment, strict=True):
                m = metrics(nav)
                saved = metrics_table.loc[name, arm]
                assert start == saved.start and end == saved.end
                for key in (
                    "return",
                    "natural_cagr",
                    "cagr",
                    "mdd",
                    "fees",
                    "profit",
                    "end_equity",
                    "mean_exposure",
                ):
                    np.testing.assert_allclose(saved[key], m[key], rtol=1e-13, atol=1e-11)
                pnl = lots.loc[lots.window.eq(name) & lots.arm.eq(arm), "net"].sum()
                np.testing.assert_allclose(pnl, m["profit"], rtol=0, atol=1e-6)
            base, new = (metrics_table.loc[(name, arm), :] for arm in ARMS)
            pair = pairs.loc[name]
            for key in ("return", "natural_cagr", "cagr", "fees", "end_equity", "mean_exposure"):
                np.testing.assert_allclose(
                    pair[key + "_change"], new[key] - base[key], rtol=1e-12, atol=1e-8
                )
            np.testing.assert_allclose(pair.mdd_narrow, base.mdd - new.mdd, atol=1e-12)
            if name == "main":
                intervals = paired_intervals(*segment)
    verdict = read_json(OUT / "verdict.json")
    assert intervals == verdict["intervals"]
    by = pairs.to_dict("index")
    for key, result in decide(
        by["main"], by["stress"], [by[str(y)] for y in range(2019, 2027)], intervals
    ).items():
        assert result == verdict[key]
    focus = pd.read_csv(
        OUT / "weak_batches.csv", dtype={"scope": str, "ranking_date": str, "end": str}
    )
    for row in focus.itertuples():
        window = "stress" if row.scope == "rolling" else row.scope
        assert row.ranking_date in FOCUS[row.scope][0] and row.end == FOCUS[row.scope][1]
        selection = lots.loc[
            lots.window.eq(window) & lots.arm.eq(row.arm) & lots.ranking_date.eq(row.ranking_date)
        ]
        np.testing.assert_allclose(
            [row.net, row.buy], [selection.net.sum(), selection.buy.sum()], rtol=1e-13, atol=1e-7
        )
        assert row.lots == len(selection)
    assert len(focus) == 10 and len(pairs) == 11
    return {
        "accounts": 18,
        "window_pairs": len(pairs),
        "weak_batch_pairs": len(focus) // 2,
        "all_buy_rows": len(fills),
        "lot_window_rows": len(lots),
        "historical_candidate": verdict["historical_candidate"],
    }


def run() -> None:
    freeze()
    before = OUT / "verification.json"
    if before.is_file():
        prior = read_json(before)
        for name, h in prior["methods"].items():
            check_pin(Path(__file__).parent / name, h)
        for name, h in prior["outputs"].items():
            check_pin(OUT / name, h)
    fin = eligibility()
    score = scores(fin)
    result = accounts()
    files = [
        "days.json",
        "scores.json",
        "accounts_A2.0.json",
        "accounts_A2.5.json",
        "window_metrics.csv",
        "paired_windows.csv",
        "cash_comparison.json",
        "verdict.json",
        "rank_days.parquet",
        "actual_buys.parquet",
        "rank_and_fill_names.parquet",
        "lot_pnl.parquet",
        "weak_batches.csv",
        "weak_batch_funding.csv",
        "weak_names.csv",
        "weak_account_slices.csv",
        "pnl_by_finance.csv",
        "continuous_paths.png",
    ]
    save(
        before,
        {
            "freeze": sha(OUT / "freeze.json"),
            "structured_source_contract": sha(
                ROOT / "docs/experiments/a_full_source_rebuild_structured_continuation_20261124.md"
            ),
            "days": len(fin),
            "financial_stock_days": sum(map(len, fin.values())),
            **score,
            **result,
            "outputs": {n: sha(OUT / n) for n in files},
            "methods": {p.name: sha(p) for p in Path(__file__).parent.glob("a25_*.py")},
        },
    )
    print(
        f"独立核验通过，{len(fin)} 个日期，{score['common_seed_values']:,} 个共同种子分数，18 本账",
        flush=True,
    )


if __name__ == "__main__":
    run()
