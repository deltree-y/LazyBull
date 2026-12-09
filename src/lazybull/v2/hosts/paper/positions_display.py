# -*- coding: utf-8 -*-
"""v2 纸面持仓概览表格渲染（纯展示层：只读持仓与行情，不参与决策、不写盘）。

列：代码 / 名称 / 行业 / 股数 / 现价 / 涨跌幅 / 涨跌额 / 市值 / 权重，
按涨跌幅降序排列（无昨收、无法计算涨跌幅的行排在最后，同值保持代码升序）。

行业口径与模型一致：由调用方按 ``industry.shenwan_level`` 选择申万一级/二级/三级，
并把级别写进表头（如「行业(申万二级)」）。名称与行业缺失时显示 ``-``。
涨跌幅与涨跌额以当日 ``clean/daily`` 的 ``pre_close`` 为基准；拿不到昨收时降级为
``-``，不做任何兜底推算。
"""

from __future__ import annotations

from typing import List, Mapping, Optional, Tuple

from src.lazybull.common.print_table import display_width, format_row
from src.lazybull.paper.models import AccountState

# 表格列定义：(表头, 显示宽度, 对齐)；行业列表头由调用方的级别标签替换
_COLUMNS = (
    ("代码", 10, "left"),
    ("名称", 12, "left"),
    ("行业", 14, "left"),
    ("股数", 9, "right"),
    ("现价", 8, "right"),
    ("涨跌幅", 9, "right"),
    ("涨跌额", 9, "right"),
    ("市值", 14, "right"),
    ("权重", 8, "right"),
)
_INDUSTRY_COLUMN_INDEX = 2


def _fit(text: str, width: int) -> str:
    """按显示宽度截断（超宽补省略号），避免长名称/行业把整行推歪。"""
    if display_width(text) <= width:
        return text
    kept: List[str] = []
    used = 0
    for char in text:
        char_width = display_width(char)
        if used + char_width > width - 1:
            break
        kept.append(char)
        used += char_width
    return "".join(kept) + "…"


def _change(
    code: str, price: float, pre_closes: Mapping[str, float]
) -> Tuple[Optional[float], str, str]:
    """现价与昨收 → (涨跌幅数值, 涨跌幅文本, 涨跌额文本)；缺昨收时数值为 None。"""
    pre_close = pre_closes.get(code)
    if pre_close is None or pre_close <= 0:
        return None, "-", "-"
    delta = float(price) - float(pre_close)
    return float(delta / pre_close), f"{delta / pre_close:+.2%}", f"{delta:+.2f}"


def format_positions_overview(
    *,
    trade_date: str,
    account: AccountState,
    prices: Mapping[str, float],
    pre_closes: Mapping[str, float],
    total_value: float,
    stock_names: Optional[Mapping[str, str]] = None,
    industries: Optional[Mapping[str, str]] = None,
    industry_label: str = "申万二级",
    view_note: str = "v2 只读",
) -> str:
    """持仓概览文本：标题 + 汇总行 + 等宽表格（按涨跌幅降序、显示宽度对齐）。"""
    lines: List[str] = [
        f"持仓概览（{trade_date}，{view_note}）",
        f"现金: {account.cash:,.2f}  总资产: {total_value:,.2f}  持仓数: {len(account.positions)}",
    ]
    if not account.positions:
        lines.append("当前无持仓")
        return "\n".join(lines)

    names = stock_names or {}
    industry_names = industries or {}
    headers = [title for title, _, _ in _COLUMNS]
    headers[_INDUSTRY_COLUMN_INDEX] = f"行业({industry_label})"
    widths = [max(width, display_width(header)) for (_, width, _), header in zip(_COLUMNS, headers)]
    aligns = [align for _, _, align in _COLUMNS]
    header = format_row(headers, widths, aligns)
    lines.extend([header, "-" * display_width(header)])

    rows: List[Tuple[Optional[float], str, List[str]]] = []
    for code, position in sorted(account.positions.items()):
        price = prices.get(code)
        shown_price = position.buy_price if price is None else float(price)
        value = position.shares * shown_price
        weight = value / total_value if total_value > 0 else 0.0
        if price is None:
            pct, pct_text, delta_text = None, "-", "-"
        else:
            pct, pct_text, delta_text = _change(code, shown_price, pre_closes)
        rows.append(
            (
                pct,
                code,
                [
                    code,
                    _fit(names.get(code, "-"), widths[1]),
                    _fit(industry_names.get(code, "-"), widths[2]),
                    f"{position.shares:,}",
                    f"{shown_price:,.2f}",
                    pct_text,
                    delta_text,
                    f"{value:,.2f}",
                    f"{weight:.2%}",
                ],
            )
        )
    # 涨跌幅降序；无涨跌幅排最后。sorted 稳定 ⇒ 同值保持代码升序。
    rows.sort(key=lambda row: (row[0] is None, -(row[0] or 0.0)))
    for _, _, cells in rows:
        lines.append(format_row(cells, widths, aligns).rstrip())
    return "\n".join(lines)
