"""钉钉持仓概览与同期中证 A100 对照。"""

from __future__ import annotations

import math
from html import escape
from typing import Mapping

from loguru import logger

from src.lazybull.common.print_table import format_row
from src.lazybull.data.tushare_client import TushareClient
from src.lazybull.paper.models import AccountState
from src.lazybull.v2.hosts.paper.positions_display import _change, _fit

_INDEX_CODE = "000903.SH"
_HEADERS = ("代码", "名称", "手数", "持仓收益")
_WIDTHS = (9, 12, 6, 8)
_ALIGNS = ("left", "left", "right", "right")


def _load_index_point(client: TushareClient, day: str) -> tuple[float, float]:
    """单指数单日分页读到空，核对唯一精确日期和两个有效点位。"""
    frame = client._query_with_pagination(
        "index_daily",
        fields="ts_code,trade_date,pre_close,close",
        page_limit=100,
        max_pages=3,
        ts_code=_INDEX_CODE,
        trade_date=day,
    )
    if len(frame) != 1:
        raise ValueError(f"{_INDEX_CODE} {day} 预期 1 条日线，实际 {len(frame)} 条")
    row = frame.iloc[0]
    if row["ts_code"] != _INDEX_CODE or str(row["trade_date"]) != day:
        raise ValueError(f"{_INDEX_CODE} {day} 指数日线标识不符")
    previous, close = float(row["pre_close"]), float(row["close"])
    if not all(math.isfinite(point) and point > 0 for point in (previous, close)):
        raise ValueError(f"{_INDEX_CODE} {day} 指数点位无效")
    return previous, close


def _benchmark_return(start_date: str | None, day: str) -> float | None:
    """从账户起始日的昨收算到查询日收盘，与初始资金的计量时点一致。"""
    if not start_date or start_date > day:
        return None
    try:
        client = TushareClient(verbose=False, official_https=True, max_retries=1)
        previous, close = _load_index_point(client, start_date)
        if day != start_date:
            _, close = _load_index_point(client, day)
        return close / previous - 1
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "中证 A100 基准获取失败（{} 至 {}，{}）", start_date, day, type(exc).__name__
        )
        return None


def _format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2%}"


def _small_row(cells: tuple[str, ...]) -> str:
    """保留空白对齐，并用钉钉常见的小字号标签呈现。"""
    line = format_row(cells, _WIDTHS, _ALIGNS)
    padded = escape(line).replace("*", "&#42;").replace(" ", "\u00a0")
    return f'<font size="2">{padded}</font>'


def _position_rows(
    account: AccountState, prices: Mapping[str, float], names: Mapping[str, str]
) -> list[str]:
    rows = []
    for code, position in sorted(account.positions.items()):
        price = prices.get(code)
        pnl, _ = _change(position.buy_price, price) if price is not None else (None, None)
        name = " ".join(names.get(code, "—").split())
        shares = f"{position.shares / 100:,.2f}".rstrip("0").rstrip(".")
        cells = (code, _fit(name, _WIDTHS[1]), shares, _format_pct(pnl))
        rows.append((pnl, cells))
    rows.sort(key=lambda row: (row[0] is None, -(row[0] or 0.0)))
    return [_small_row(cells) for _, cells in rows]


def format_mobile_overview(
    *,
    day: str,
    account: AccountState,
    prices: Mapping[str, float],
    stock_names: Mapping[str, str],
    total_value: float,
    initial_capital: float,
    start_date: str | None,
) -> str:
    """一只证券一行；账户收益和指数使用同一比较区间。"""
    account_return = total_value / initial_capital - 1 if initial_capital > 0 else None
    benchmark = _benchmark_return(start_date, day) if account_return is not None else None
    period = f"（{start_date} 至 {day}）" if start_date and start_date <= day else ""
    sections = [
        f"**持仓概览 · {day}**",
        f"总资产 {total_value:,.0f} 元 · 现金 {account.cash:,.0f} 元 · {len(account.positions)} 只",
        f"**累计收益{period}**  \n"
        f"账户 {_format_pct(account_return)} · 中证A100 {_format_pct(benchmark)}",
    ]
    if account.positions:
        rows = [_small_row(_HEADERS), *_position_rows(account, prices, stock_names)]
        sections.append("  \n".join(rows))
    else:
        sections.append("当前无持仓")
    return "\n\n".join(sections)
