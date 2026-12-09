"""画出同本金连续账户的净值和各自从历史高点的回撤。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter


def plot_accounts(books: list[pd.DataFrame], target: Path) -> None:
    dates = pd.to_datetime(books[0].trade_date, format="%Y%m%d")
    with plt.rc_context(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.size": 10,
        }
    ):
        fig, axes = plt.subplots(
            2, 1, figsize=(10, 5.8), sharex=True, height_ratios=[1.5, 1], layout="constrained"
        )
        for name, book, color in zip(("A2.0", "A2.4"), books, ("#365d89", "#b45518"), strict=True):
            equity = book.total_value / 10000
            axes[0].plot(dates, equity, label=name, color=color, linewidth=1.4)
            axes[1].plot(dates, 100 * (equity / equity.cummax() - 1), color=color, linewidth=1)
        axes[0].set(ylabel="账户权益（万元）", title="100 万元连续账户 · 扣除交易费用")
        axes[1].set(ylabel="距历史高点（%）")
        axes[0].legend(frameon=False, loc="upper left", ncols=2)
        for ax in axes:
            ax.grid(axis="y", alpha=0.23)
            ax.axvspan(
                pd.Timestamp("2023-05-08"), pd.Timestamp("2024-02-05"), color="#9097a1", alpha=0.15
            )
            ax.axvline(pd.Timestamp("2025-12-12"), color="#69717c", linestyle="--", linewidth=1)
            ax.margins(x=0.006)
        axes[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        axes[1].xaxis.set_major_locator(mdates.YearLocator())
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        fig.savefig(target, dpi=155)
        plt.close(fig)
