"""生成 A2.0 市值上限的配对读数、仓位对照、账本核验和回撤图。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7.a20_size_concentration_audit import verify_buy_amounts
from scripts.v2_p7.a20_size_concentration_run import (
    EIGHT,
    FREEZE_SHA,
    OUTPUT,
    ROOT,
    RUN,
    SCOPES,
    baseline,
    check_freeze,
)
from scripts.v2_p7.a20_size_concentration_stats import cash_path, compound_attribution, verdict
from scripts.v2_p7.a_v2_baseline_report import dates_of_drawdown
from scripts.v2_p7.cashflow_sleeve_split.metrics import bootstrap_diff, chain_metrics

from accounts_ledger import verify_closed
from accounts_readout import BLOCK, REPETITIONS, SEED, cumulative_interval, indices
from accounts_scores import CLOCK, read_json, sha
from native_books import put

sys.path.append(str(EIGHT))
from ledger_reconcile import equity_bridge

MAIN_END = "20251212"
STRESS = ("20230508", "20240205")


def read_scope(scope: str) -> tuple:
    folder = RUN / scope
    pair = read_json(folder / "pair_receipt.json")
    assert pair["freeze_sha256"] == FREEZE_SHA and len(pair["exact_tables"]) == 10
    for name, digest in pair["code"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    for name, digest in pair["files"].items():
        assert sha(folder / name) == digest
    books = {"base": baseline(scope), "cap": folder / "capped"}
    frames, fills, proofs = {}, {}, {}
    for arm, path in books.items():
        assert (
            sha(path / "receipt.json")
            == pair[{"base": "baseline_sha256", "cap": "capped_sha256"}[arm]]
        )
        receipt = verify_closed(path)
        stats = receipt["stats"]
        daily, _, proof = equity_bridge(path, stats["left"], stats["right"])
        assert proof["max_daily_equity_change_error_yuan"] < 1e-5
        frames[arm] = daily.reset_index()
        fills[arm] = pd.read_parquet(path / "checked_buys.parquet")
        proofs[arm] = {**proof, "score_boards": receipt["input"]["score_boards"]}
    assert proofs["base"]["score_boards"] == proofs["cap"]["score_boards"]
    frames["cash"] = cash_path(frames["base"], frames["cap"])
    frames["cash"].to_parquet(folder / "cash_attribution.parquet", index=False)
    marks = pd.read_parquet(folder / "closing_size.parquet")
    orders = pd.read_parquet(folder / "buy_decisions.parquet")
    proofs["order_audit"] = verify_buy_amounts(
        ROOT, books["cap"], orders, dict(zip(CLOCK[1:], CLOCK[:-1], strict=True))
    )
    return frames, fills, marks, orders, proofs


def metrics(frame: pd.DataFrame) -> dict:
    frame = frame.reset_index(drop=True)
    stats = chain_metrics(frame, "同窗配对")
    peak = dates_of_drawdown(frame.nav, frame.trade_date)
    exposure = frame.market_value / frame.total_value
    return dict(
        start=frame.total_value.iloc[0],
        end=frame.total_value.iloc[-1],
        total_return=stats["total_return"],
        cagr=stats["cagr"],
        mdd=-stats["max_drawdown"],
        intervals=stats["trading_days"],
        fees=frame.fees.iloc[1:].sum(),
        mean_stock_weight=exposure.iloc[1:].mean(),
        mean_opening_weight=exposure.iloc[:-1].mean(),
        **peak,
    )


def portfolio_readout(marks: pd.DataFrame, buys: pd.DataFrame) -> dict:
    ratio = (marks.known_band + marks.unknown) / marks.total_value
    investing = marks.market_value.gt(1e-7)
    weighted_rank = np.average(buys.actual_input_rank, weights=buys.amount) if len(buys) else np.nan
    return dict(
        mean_band_equity=(marks.known_band / marks.total_value).mean(),
        mean_band_in_stocks=(
            marks.loc[investing, "known_band"] / marks.loc[investing, "market_value"]
        ).mean(),
        mean_unknown_equity=(marks.unknown / marks.total_value).mean(),
        max_conservative_weight=ratio.max(),
        over_cap_closes=int(ratio.gt(0.70).sum()),
        mean_names=marks.positions.mean(),
        buys=len(buys),
        replacements=int(buys.stock.ne(buys.planned_stock).sum()),
        below_top20=int(buys.actual_input_rank.gt(20).sum()),
        below_top20_amount_fraction=buys.loc[buys.actual_input_rank.gt(20), "amount"].sum()
        / buys.amount.sum(),
        amount_weighted_rank=weighted_rank,
        cross_day_buys=int(buys.days_after_original_signal.gt(1).sum()),
    )


def window_readout(
    window: str,
    left: str,
    right: str,
    frames: dict,
    fills: dict,
    marks: pd.DataFrame,
    orders: pd.DataFrame,
    sse: pd.Series,
) -> tuple:
    cuts = {a: f.loc[f.trade_date.between(left, right)] for a, f in frames.items()}
    books = {arm: metrics(view) for arm, view in cuts.items()}
    assert {b["intervals"] for b in books.values()} == {len(cuts["base"]) - 1}
    b, c, x = (books[a] for a in ("base", "cap", "cash"))
    identity = dict(window=window, left=left, right=right, intervals=b["intervals"])
    for arm in ("base", "cap"):
        positions = marks.loc[
            marks.arm.eq(arm) & marks.trade_date.gt(left) & marks.trade_date.le(right)
        ]
        filled = fills[arm].loc[fills[arm].date.gt(left) & fills[arm].date.le(right)]
        books[arm].update(portfolio_readout(positions, filled))
    tested = orders.loc[orders.day.gt(left) & orders.day.le(right)]
    rejects = tested.loc[tested.decision.eq("cap")]
    books["cap"].update(
        cap_rejections=len(rejects),
        cap_rejection_days=rejects.day.nunique(),
        unknown_rejections=int(tested.decision.eq("unknown").sum()),
    )
    limits = bootstrap_diff(
        cuts["base"], cuts["cap"], block=BLOCK, repetitions=REPETITIONS, seed=SEED, anchor_nav=1.0
    )
    bounds = cumulative_interval(cuts["base"].nav.to_numpy(), cuts["cap"].nav.to_numpy())
    weights = {a: v.market_value.to_numpy() / v.total_value.to_numpy() for a, v in cuts.items()}
    closing_diff = (weights["cap"] - weights["base"])[1:]
    pair = dict(
        **identity,
        sse_return=sse.at[right] / sse.at[left] - 1,
        cagr_diff=c["cagr"] - b["cagr"],
        mdd_narrow=b["mdd"] - c["mdd"],
        return_diff=c["total_return"] - b["total_return"],
        ending_difference=c["end"] - b["end"],
        stock_weight_diff=c["mean_stock_weight"] - b["mean_stock_weight"],
        mean_absolute_weight_diff=np.abs(closing_diff).mean(),
        lower_stock_closes=int((closing_diff < -1e-12).sum()),
        mdd_narrow_p5=-limits["mdd_loss_diff"]["p95"],
        mdd_narrow_p95=-limits["mdd_loss_diff"]["p5"],
        cagr_diff_p5=limits["cagr_diff"]["p5"],
        cagr_diff_p95=limits["cagr_diff"]["p95"],
        return_diff_p5=bounds["p5"],
        return_diff_p95=bounds["p95"],
        return_cash=x["total_return"] - b["total_return"],
        return_mix=c["total_return"] - x["total_return"],
        cagr_cash=x["cagr"] - b["cagr"],
        cagr_mix=c["cagr"] - x["cagr"],
        mdd_narrow_cash=b["mdd"] - x["mdd"],
        mdd_narrow_mix=x["mdd"] - c["mdd"],
        **compound_attribution(cuts["cash"]),
    )
    np.testing.assert_allclose(pair["stock_weight_contribution"], pair["return_cash"], atol=1e-12)
    np.testing.assert_allclose(
        pair["stock_composition_and_trading"] + pair["fee_rate_contribution"],
        pair["return_mix"],
        atol=1e-12,
    )
    np.testing.assert_allclose(c["mean_opening_weight"], x["mean_opening_weight"], atol=1e-14)
    return [{**identity, "arm": a, **result} for a, result in books.items()], pair


def draw(curves: dict, pairs: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False}
    )
    fig, (ax, annual) = plt.subplots(
        2, 1, figsize=(10.3, 6.6), height_ratios=(1.4, 1.0), layout="constrained"
    )
    for arm, label, color, style in (
        ("base", "原组合", "#1b455d", "-"),
        ("cash", "同仓位现金对照", "#818181", "--"),
        ("cap", "70% 上限", "#b34724", "-"),
    ):
        f = curves[arm].loc[curves[arm].trade_date.le(MAIN_END)]
        ax.plot(
            pd.to_datetime(f.trade_date),
            f.nav / f.nav.cummax() - 1,
            color=color,
            label=label,
            ls=style,
            lw=1.2,
        )
    ax.axvspan(*map(pd.Timestamp, STRESS), color="#deb578", alpha=0.23, label="原账历史最大回撤段")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("连续账户从各自历史高点的回撤", loc="left", weight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=9, ncol=2)
    years = pairs.loc[pairs.window.isin(SCOPES[1:])]
    idx = np.arange(len(years))
    annual.bar(idx - 0.18, years.return_diff * 100, 0.36, label="累计净收益变化", color="#376d85")
    annual.bar(idx + 0.18, years.mdd_narrow * 100, 0.36, label="最大回撤收窄", color="#cf814c")
    annual.set_xticks(idx, years.window)
    annual.set_ylabel("百分点")
    annual.set_title("固定模型十个月账户 · 正值表示改善", loc="left", weight="bold")
    annual.legend(loc="best", fontsize=9)
    for panel in (ax, annual):
        panel.axhline(0, color="#777777", lw=0.7)
        panel.grid(axis="y", alpha=0.2)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(RUN / "paired_drawdowns.png", dpi=155)
    plt.close(fig)


def main() -> None:
    check_freeze()
    sse = indices()[0]["000001.SH"]
    accounts, pairs, audit, raw_pins, cash_files = [], [], {}, {}, {}
    rolling = None
    for scope in SCOPES:
        frames, fills, marks, orders, audit[scope] = read_scope(scope)
        left, right = frames["base"].trade_date.iloc[[0, -1]]
        if scope == "rolling":
            rolling = frames
            windows = [("main", left, MAIN_END), ("extended", left, right), ("stress", *STRESS)]
        else:
            windows = [(scope, left, right)]
        for name, first, last in windows:
            rows, diffs = window_readout(name, first, last, frames, fills, marks, orders, sse)
            accounts.extend(rows)
            pairs.append(diffs)
        for day, digest in read_json(RUN / scope / "raw_size_sha256.json").items():
            assert raw_pins.setdefault(day, digest) == digest
        cash_files[scope] = sha(RUN / scope / "cash_attribution.parquet")
        print(f"{scope} 持股、费用、分红与每日净值核对通过", flush=True)
    for day, expected in raw_pins.items():
        path = ROOT / "data/raw/daily_basic" / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"
        assert sha(path) == expected
    metrics_table = pd.DataFrame(accounts)
    paired_table = pd.DataFrame(pairs)
    assert list(paired_table.window) == ["main", "extended", "stress", *SCOPES[1:]]
    assert list(paired_table.intervals.iloc[:3]) == [1710, 1920, 186]
    stress = metrics_table.loc[metrics_table.window.eq("main") & metrics_table.arm.eq("base")].iloc[
        0
    ]
    assert (stress.peak, stress.bottom) == STRESS
    results = verdict(paired_table)
    metrics_table.to_csv(RUN / "accounts.csv", index=False)
    paired_table.to_csv(RUN / "paired.csv", index=False)
    put(RUN / "decision.json", {"adopt": all(g["passed"] for g in results), "gates": results})
    draw(rolling, paired_table)
    first = read_json(OUTPUT / "2026/capped/receipt.json")["files"]
    second = read_json(RUN / "2026/capped/receipt.json")["files"]
    assert first == second
    put(
        RUN / "verification.json",
        dict(
            freeze_sha256=FREEZE_SHA,
            scopes=audit,
            cash_paths=cash_files,
            pairs={s: sha(RUN / s / "pair_receipt.json") for s in SCOPES},
            raw_dates=len(raw_pins),
            fits=0,
            original_tables=10 * len(SCOPES),
            first_run_identical_2026_files=len(first),
            bootstrap=dict(block=BLOCK, draws=REPETITIONS, seed=SEED),
            files={
                name: sha(RUN / name)
                for name in ("accounts.csv", "paired.csv", "decision.json", "paired_drawdowns.png")
            },
            readout_code={
                p.name: sha(p)
                for p in (
                    Path(__file__),
                    Path(__file__).with_name("a20_size_concentration_stats.py"),
                    Path(__file__).with_name("a20_size_concentration_audit.py"),
                )
            },
        ),
    )


if __name__ == "__main__":
    main()
