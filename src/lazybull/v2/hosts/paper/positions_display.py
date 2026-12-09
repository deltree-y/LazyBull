# -*- coding: utf-8 -*-
"""v2 纸面持仓概览表格渲染（纯展示层：只读持仓与行情，不参与决策、不写盘）。

列：代码 / 股数 / 现价 / 涨跌幅 / 涨跌额 / 市值 / 权重。
涨跌幅与涨跌额以当日 ``clean/daily`` 的 ``pre_close`` 为基准；拿不到昨收时
（例如只取到发布打价、当日分区缺失）降级为 ``-``，不做任何兜底推算。
"""

from __future__ import annotations

from typing import List, Mapping

from src.lazybull.common.print_table import display_width, format_row
from src.lazybull.paper.models import AccountState

# 表格列定义：(表头, 显示宽度, 对齐)
_COLUMNS = (
    ("代码", 10, "left"),
    ("股数", 9, "right"),
    ("现价", 8, "right"),
    ("涨跌幅", 9, "right"),
    ("涨跌额", 9, "right"),
    ("市值", 14, "right"),
    ("权重", 8, "right"),
)


def _change_texts(code: str, price: float, pre_closes: Mapping[str, float]) -> tuple[str, str]:
    """现价与昨收 → (涨跌幅, 涨跌额) 文本；缺昨收降级为 ``-``。"""
    pre_close = pre_closes.get(code)
    if pre_close is None or pre_close <= 0:
        return "-", "-"
    delta = float(price) - float(pre_close)
    return f"{delta / pre_close:+.2%}", f"{delta:+.2f}"


def format_positions_overview(
    *,
    trade_date: str,
    account: AccountState,
    prices: Mapping[str, float],
    pre_closes: Mapping[str, float],
    total_value: float,
    view_note: str = "v2 只读",
) -> str:
    """持仓概览文本：标题 + 汇总行 + 等宽表格（按显示宽度对齐）。"""
    lines: List[str] = [
        f"持仓概览（{trade_date}，{view_note}）",
        f"现金: {account.cash:,.2f}  总资产: {total_value:,.2f}  持仓数: {len(account.positions)}",
    ]
    if not account.positions:
        lines.append("当前无持仓")
        return "\n".join(lines)

    widths = [width for _, width, _ in _COLUMNS]
    aligns = [align for _, _, align in _COLUMNS]
    header = format_row([title for title, _, _ in _COLUMNS], widths, aligns)
    lines.extend([header, "-" * display_width(header)])
    for code, position in sorted(account.positions.items()):
        price = prices.get(code)
        shown_price = position.buy_price if price is None else float(price)
        value = position.shares * shown_price
        weight = value / total_value if total_value > 0 else 0.0
        pct_text, delta_text = (
            ("-", "-") if price is None else _change_texts(code, shown_price, pre_closes)
        )
        lines.append(
            format_row(
                [
                    code,
                    f"{position.shares:,}",
                    f"{shown_price:,.2f}",
                    pct_text,
                    delta_text,
                    f"{value:,.2f}",
                    f"{weight:.2%}",
                ],
                widths,
                aligns,
            ).rstrip()
        )
    return "\n".join(lines)
