"""A2.6 九对百万元账户配对评估、20 日块自举（seed=42）与预登记裁决。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a24_metrics import matched_cash, metrics, natural, rank_days, trades_in
from scripts.v2_p7.a24_readout import comparison, indices, windows
from scripts.v2_p7.a26_common import (
    BLOCK_DAYS,
    BOOTSTRAP_REPEATS,
    BOOTSTRAP_SEED,
    OUT,
    check_pin,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a26_matrices import routes

ARMS = ("A2.0", "A2.6")


def paired_block_bootstrap(
    a: pd.DataFrame,
    b: pd.DataFrame,
    *,
    block_days: int = BLOCK_DAYS,
    repeats: int = BOOTSTRAP_REPEATS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """对同日期净值执行循环块自举，输出自然日年化差与最大回撤收窄的 p05/p50/p95。"""
    np.testing.assert_array_equal(a["trade_date"], b["trade_date"])
    left, right = str(a["trade_date"].iat[0]), str(a["trade_date"].iat[-1])
    equity = np.column_stack([x["total_value"].to_numpy(dtype=float) for x in (a, b)])
    assert np.isfinite(equity).all() and (equity > 0).all()
    factors = equity[1:] / equity[:-1]
    n = len(factors)
    n_blocks = int(np.ceil(n / block_days))
    starts = np.random.default_rng(seed).integers(0, n, (repeats, n_blocks))
    draws = []
    for i in range(0, repeats, 100):
        chunk = starts[i:i + 100]
        idx = ((chunk[:, :, None] + np.arange(block_days)) % n).reshape(len(chunk), -1)[:, :n]
        nav = factors[idx].cumprod(axis=1)
        final = nav[:, -1, :]
        dd = (1.0 - nav / np.maximum.accumulate(np.maximum(nav, 1.0), axis=1)).max(axis=1)
        annual = final ** (252.0 / n) - 1.0
        calendar = np.array([[natural(1.0, float(v), left, right) for v in pair] for pair in final])
        draws.append(
            np.column_stack(
                [annual[:, 1] - annual[:, 0], calendar[:, 1] - calendar[:, 0], dd[:, 0] - dd[:, 1]]
            )
        )
    stats = np.concatenate(draws)
    return {
        field: {
            "p05": float(np.quantile(stats[:, j], 0.05)),
            "p50": float(np.quantile(stats[:, j], 0.50)),
            "p95": float(np.quantile(stats[:, j], 0.95)),
        }
        for j, field in enumerate(("cagr_change", "natural_cagr_change", "mdd_narrow"))
    }


def decide_a26(
    main: dict,
    annual: list[dict],
    main_ci: dict,
    ext_ci: dict,
    main_cash: dict,
    main_a26_return: float,
) -> dict:
    """严格按 E1 协议第 4.1 节冻结判据裁决 A2.6。"""
    assert len(annual) == 8
    cond_ret = main["natural_cagr_change"] >= 0.0075 and main["mdd_narrow"] >= -0.005
    cond_mdd = main["natural_cagr_change"] >= 0.0 and main["mdd_narrow"] >= 0.015
    gate1 = bool(cond_ret or cond_mdd)

    sig_lower = max(
        main_ci["natural_cagr_change"]["p05"],
        main_ci["mdd_narrow"]["p05"],
        ext_ci["natural_cagr_change"]["p05"],
        ext_ci["mdd_narrow"]["p05"],
    )
    gate2 = bool(sig_lower > 0.0)

    improved_fixed = int(sum(v["return_change"] >= 0.0 for v in annual))
    gate3 = bool(improved_fixed >= 5)

    cash_ok = bool(main_cash.get("available"))
    selection_gap = (
        float(main_a26_return - main_cash["return"]) if cash_ok else None
    )
    gate4 = bool(cash_ok and selection_gap is not None and selection_gap > 0.0)

    gates = {
        "gate1_main_return_or_mdd": gate1,
        "gate2_bootstrap_p05_gt_0": gate2,
        "gate3_fixed_annual_ge_5": gate3,
        "gate4_matched_cash_selection_positive": gate4,
    }
    adopted = all(gates.values())
    return {
        "gates": gates,
        "gate1_detail": {"return_branch": bool(cond_ret), "mdd_branch": bool(cond_mdd)},
        "gate2_max_p05": float(sig_lower),
        "nonnegative_fixed": improved_fixed,
        "main_selection_return_gap": selection_gap,
        "adopted": adopted,
        "decision": "ADOPT_A26" if adopted else "KEEP_A20",
    }


def _rank_comparisons() -> pd.DataFrame:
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


def _plot_accounts(ledgers: list[pd.DataFrame], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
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
            d = pd.to_datetime(frame["trade_date"], format="%Y%m%d")
            nav = frame["total_value"] / 10000.0
            axes[0].plot(d, nav, color=color, label=label, lw=1.4)
            axes[1].plot(d, (nav / nav.cummax() - 1.0) * 100.0, color=color, lw=1.2)
        axes[0].set(title="A2.6 vs A2.0 百万元连续账户（已扣费）", ylabel="账户权益（万元）")
        axes[1].set(ylabel="距各自高点（%）")
        for ax in axes:
            ax.axvspan(
                pd.Timestamp("2023-05-08"), pd.Timestamp("2024-02-05"), color="#555d68", alpha=0.10
            )
            ax.axvline(pd.Timestamp("2025-12-12"), color="#777777", ls="--", lw=1)
            ax.grid(axis="y", alpha=0.2)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[1].xaxis.set_major_locator(mdates.YearLocator())
        axes[0].legend(frameon=False)
        fig.savefig(path, dpi=160)
        plt.close(fig)


def run() -> dict:
    """读取 9 对百万元账户并落盘全部评估 CSV/JSON 与 verification.json。"""
    freeze()
    manifests = {arm: read_json(OUT / f"accounts_{arm}.json") for arm in ARMS}
    index, index_proof = indices()
    ranks = _rank_comparisons()
    details, pairs, weak_slices = [], [], []
    cash, intervals = {}, {}
    account_validations = {}

    for scope in original.SCOPES:
        area = OUT / "accounts" / scope
        navs, buys = [], []
        for arm, where in (("A2.0", original.baseline(scope)), ("A2.6", area / "candidate")):
            marker = area / f"{arm}.json"
            check_pin(marker, manifests[arm][scope])
            rec = read_json(marker)
            check_pin(where / "receipt.json", rec["control" if arm == "A2.0" else "candidate"])
            ledger = original.verify_closed(where)
            val = read_json(where / "validation.json")
            non_pos = [v for v in val["violations"] if v["check"] != "maximum_20_positions"]
            assert not non_pos
            account_validations[f"{scope}/{arm}"] = {
                "valid": bool(val["valid"]),
                "accounting_valid": True,
                "max_positions": int(val["max_positions"]),
                "max_20_violation_days": len(val["violations"]),
            }
            nav = pd.read_parquet(where / "daily_nav.parquet")
            assert nav["trade_date"].tolist() == original.days(
                ledger["stats"]["left"], ledger["stats"]["right"]
            )
            assert nav["total_value"].iat[0] == original.CASH
            navs.append(nav)
            buys.append(
                pd.read_parquet(where / "checked_buys.parquet", columns=["date", "stock", "shares"])
            )
        np.testing.assert_array_equal(navs[0]["trade_date"], navs[1]["trade_date"])
        if scope == "rolling":
            _plot_accounts(navs, OUT / "continuous_paths.png")

        weak_bounds = {"rolling": ("20231229", "20240205"), "2026": ("20260930", "20261029")}
        if scope in weak_bounds:
            begin, finish = weak_bounds[scope]
            for arm, nav in zip(ARMS, navs, strict=True):
                part = nav.loc[nav["trade_date"].between(begin, finish)]
                weak_slices.append(
                    {"scope": scope, "arm": arm, "start": begin, "end": finish, **metrics(part)}
                )

        for name, left, right in windows(
            scope, navs[0]["trade_date"].iat[0], navs[0]["trade_date"].iat[-1]
        ):
            daily = [x.loc[x["trade_date"].between(left, right)] for x in navs]
            assert all(
                x["trade_date"].iat[0] == left and x["trade_date"].iat[-1] == right for x in daily
            )
            stats = [metrics(x) for x in daily]
            cash[name] = matched_cash(*daily)
            details.extend(
                {"window": name, "arm": arm, "start": left, "end": right, **s}
                for arm, s in zip(ARMS, stats, strict=True)
            )
            pairs.append(comparison(name, scope, left, right, stats, index, ranks, buys))
            if name in ("main", "extended"):
                intervals[name] = paired_block_bootstrap(*daily)

    detail_df = pd.DataFrame(details)
    detail_df.to_csv(OUT / "window_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs).to_csv(OUT / "paired_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weak_slices).to_csv(
        OUT / "weak_account_slices.csv", index=False, encoding="utf-8-sig"
    )
    save(OUT / "cash_comparison.json", cash)

    lookup = {r["window"]: r for r in pairs}
    annual = [lookup[str(y)] for y in range(2019, 2027)]
    main_a26_ret = next(
        d["return"] for d in details if d["window"] == "main" and d["arm"] == "A2.6"
    )
    ruling = decide_a26(
        lookup["main"], annual, intervals["main"], intervals["extended"], cash["main"], main_a26_ret
    )
    verdict = {
        "freeze": sha(OUT / "freeze.json"),
        "index": index_proof,
        "block_days": BLOCK_DAYS,
        "replicates": BOOTSTRAP_REPEATS,
        "seed": BOOTSTRAP_SEED,
        "intervals": intervals,
        **ruling,
        "files": {
            n: sha(OUT / n)
            for n in (
                "window_metrics.csv",
                "paired_windows.csv",
                "weak_account_slices.csv",
                "rank_days.parquet",
                "continuous_paths.png",
                "cash_comparison.json",
                "feature_gain_share.csv",
            )
        },
    }
    save(OUT / "verdict.json", verdict)

    verification = {
        "freeze_sha256": sha(OUT / "freeze.json"),
        "added_features_sha256": sha(OUT / "added_features.json"),
        "training_sha256": sha(OUT / "training.json"),
        "scores_sha256": sha(OUT / "scores.json"),
        "accounts_a20_sha256": sha(OUT / "accounts_A2.0.json"),
        "accounts_a26_sha256": sha(OUT / "accounts_A2.6.json"),
        "verdict_sha256": sha(OUT / "verdict.json"),
        "all_accounts_valid": all(v["valid"] for v in account_validations.values()),
        "all_accounting_valid": all(v["accounting_valid"] for v in account_validations.values()),
        "account_validations": account_validations,
        "trades_helper_loaded": callable(trades_in),
    }
    save(OUT / "verification.json", verification)
    print(f"评估与裁决已封存：{ruling['decision']}（gates={ruling['gates']}）", flush=True)
    return verdict


if __name__ == "__main__":
    run()
