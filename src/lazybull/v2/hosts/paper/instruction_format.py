# -*- coding: utf-8 -*-
"""纸面「下一交易日指令」表格渲染（单一实现，终端与日驱动推送共用）。

纯展示层：只读指令行与 T0 日线，输出等宽文本表格；**不参与任何决策、不写盘**。
价格仅用于估算展示——``T0收盘`` 取当日 ``clean/daily`` 或 ``raw/fund_daily`` 的 ``close``（缺失回退
``pre_close``，与持仓快照同口径）；``T1涨停/跌停`` 以 T0 收盘价乘板块涨跌幅限制
四舍五入到分得到（**参考价，非交易所权威值**）；合计金额按 T0 收盘价估算，
T1 实际成交价以引擎记账为准。

板块限制口径：主板 10%、创业板（300/301）20%、科创板（688/689）20%、
北交所（4/8/920）30%、ST 5%。缺失价格时降级为 ``-`` 且不计入合计，
不做任何兜底推算。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
from loguru import logger

from src.lazybull.data.fund_market_sync import load_etf_names

# 涨跌幅限制比例（仅展示用；T0 收盘价 × 该比例 ⇒ T1 涨/跌停参考价）
LIMIT_RATIO_MAIN = 0.10
LIMIT_RATIO_ST = 0.05
LIMIT_RATIO_GEM = 0.20  # 创业板 300/301
LIMIT_RATIO_STAR = 0.20  # 科创板 688/689
LIMIT_RATIO_BJ = 0.30  # 北交所 4xx/8xx/920

# 原因列在表格末尾，按显示宽度截断，避免长原因把行撑爆
REASON_MAX_WIDTH = 32

# 指令原因中携带的权重文本（旧链路兼容：target_weight 为 0 时回退解析）
_REASON_WEIGHT_PATTERN = re.compile(r"权重[=:]([\d.]+)")

# 表格列定义：(表头, 显示宽度, 对齐)
_COLUMNS_BUY: Tuple[Tuple[str, int, str], ...] = (
    ("序号", 4, "right"),
    ("股票名称(代码)", 22, "left"),
    ("买入量", 9, "right"),
    ("权重", 7, "right"),
    ("T0收盘", 9, "right"),
    ("T1涨停", 9, "right"),
    ("预计金额", 12, "right"),
)
_COLUMNS_SELL: Tuple[Tuple[str, int, str], ...] = (
    ("序号", 4, "right"),
    ("股票名称(代码)", 22, "left"),
    ("卖出量", 9, "right"),
    ("权重", 7, "right"),
    ("T0收盘", 9, "right"),
    ("T1跌停", 9, "right"),
    ("预计回收", 12, "right"),
)


@dataclass(frozen=True)
class InstructionRow:
    """指令展示行（名称/价格已解析；缺失以 None 表示）。"""

    ts_code: str
    name: str
    action: str
    shares: int
    target_weight: float
    reason: str
    close_price: Optional[float]
    limit_price: Optional[float]


def limit_ratio_for(ts_code: str, is_st: bool = False) -> float:
    """按板块推断涨跌幅限制比例（ST 优先 5%）。"""
    code = str(ts_code).split(".")[0].strip()
    if is_st:
        return LIMIT_RATIO_ST
    if code.startswith(("300", "301")):
        return LIMIT_RATIO_GEM
    if code.startswith(("688", "689")):
        return LIMIT_RATIO_STAR
    if code.startswith(("4", "8", "920")):
        return LIMIT_RATIO_BJ
    return LIMIT_RATIO_MAIN


def build_instruction_rows(
    items: Sequence[Any],
    *,
    action: str,
    stock_names: Optional[Mapping[str, str]] = None,
    daily_frame: Optional[pd.DataFrame] = None,
) -> List[InstructionRow]:
    """指令对象/投影行 → 展示行（items 支持 dataclass 与 dict 两形态）。"""
    closes, st_flags = _daily_maps(daily_frame)
    names = stock_names or {}
    rows: List[InstructionRow] = []
    for item in items:
        ts_code = str(_field(item, "ts_code", "") or "")
        shares = int(_field(item, "shares", 0) or 0)
        reason = str(_field(item, "reason", "") or "")
        weight = float(_field(item, "target_weight", 0.0) or 0.0)
        if weight <= 0:
            weight = _weight_from_reason(reason)
        close_price = closes.get(ts_code)
        limit_price: Optional[float] = None
        if close_price is not None:
            ratio = limit_ratio_for(ts_code, st_flags.get(ts_code, False))
            factor = 1.0 + ratio if action == "buy" else 1.0 - ratio
            limit_price = _round_price(close_price * factor)
        rows.append(
            InstructionRow(
                ts_code=ts_code,
                name=str(names.get(ts_code, "") or ""),
                action=action,
                shares=shares,
                target_weight=weight,
                reason=reason,
                close_price=close_price,
                limit_price=limit_price,
            )
        )
    return rows


def format_instruction_table(rows: Sequence[InstructionRow], action: str) -> List[str]:
    """渲染单侧（买/卖）指令表格 + 合计行。"""
    is_buy = action == "buy"
    columns = _COLUMNS_BUY if is_buy else _COLUMNS_SELL

    header = _render([column[0] for column in columns], columns) + "  原因"
    lines: List[str] = [header, "-" * _display_width(header)]

    total_amount = 0.0
    missing_price = 0
    for index, row in enumerate(rows, 1):
        weight_text = f"{row.target_weight:.2%}" if row.target_weight > 0 else "-"
        close_text = _format_price(row.close_price)
        limit_text = _format_price(row.limit_price)
        if row.close_price is None:
            amount_text = "-"
            missing_price += 1
        else:
            amount = row.shares * row.close_price
            amount_text = f"{amount:,.0f}"
            total_amount += amount
        label = f"{row.name}({row.ts_code})" if row.name else row.ts_code
        cells = [
            str(index),
            label,
            f"{row.shares:,}",
            weight_text,
            close_text,
            limit_text,
            amount_text,
        ]
        reason = _truncate_display(row.reason.strip(), REASON_MAX_WIDTH)
        line = _render(cells, columns)
        if reason:
            line = f"{line}  {reason}"
        lines.append(line.rstrip())

    action_text = "合计支出" if is_buy else "合计回收"
    tail = f"{action_text}: 约 {total_amount:,.0f} 元（按 T0 收盘价估算）"
    if missing_price:
        tail += f"；{missing_price} 只缺 T0 收盘价未计入"
    lines.append(tail)
    return lines


def format_instruction_frame_lines(
    instructions_date: Optional[str],
    frame: Optional[pd.DataFrame],
    *,
    t0_date: str,
    loader: Any = None,
) -> List[str]:
    """指令投影帧 → 表格文本行（宿主推送入口；本地终端走 ``build_instruction_rows``）。"""
    if instructions_date is None:
        return ["下一交易日指令: 无后续交易日"]
    if frame is None or len(frame) == 0:
        return [f"下一交易日指令 ({instructions_date})", "无待执行买卖指令"]

    records = frame.to_dict("records")
    sell_rows = [row for row in records if row.get("action") == "sell"]
    buy_rows = [row for row in records if row.get("action") == "buy"]
    lines = [
        f"下一交易日指令 ({instructions_date})",
        f"卖{len(sell_rows)}笔 买{len(buy_rows)}笔",
    ]
    stock_names = _loader_stock_names(loader)
    daily_frame = _loader_daily_frame(loader, t0_date)
    if sell_rows:
        lines.append("")
        lines.append("卖出-")
        lines.extend(
            format_instruction_table(
                build_instruction_rows(
                    sell_rows, action="sell", stock_names=stock_names, daily_frame=daily_frame
                ),
                "sell",
            )
        )
    if buy_rows:
        lines.append("")
        lines.append("买入-")
        lines.extend(
            format_instruction_table(
                build_instruction_rows(
                    buy_rows, action="buy", stock_names=stock_names, daily_frame=daily_frame
                ),
                "buy",
            )
        )
    return lines


def _loader_stock_names(loader: Any) -> Dict[str, str]:
    """股票名称映射（缺失/异常降级为空映射，不阻断推送）。"""
    if loader is None:
        return {}
    stock_names = {}
    etf_names = {}
    try:
        stock_names = loader.build_stock_names_dict()
    except Exception as exc:  # noqa: BLE001 - 展示层降级
        logger.warning(f"指令展示股票名称加载失败: {exc}")
    root = getattr(getattr(loader, "storage", None), "root_path", None)
    if root is not None:
        try:
            etf_names = load_etf_names(Path(root))
        except (OSError, ValueError) as exc:
            logger.warning(f"指令展示 ETF 名称加载失败: {exc}")
    return {**etf_names, **stock_names}


def load_display_fund_daily(root: Path, trade_date: str) -> pd.DataFrame:
    """按日读取年度场内基金日线分区的展示列。"""
    day = str(trade_date).replace("-", "")[:8]
    path = root / "raw" / "fund_daily" / f"{day[:4]}-12-31.parquet"
    columns = ["ts_code", "close", "pre_close"]
    if not path.is_file():
        return pd.DataFrame(columns=columns)
    return pd.read_parquet(path, columns=columns, filters=[("trade_date", "==", day)])


def _loader_daily_frame(loader: Any, t0_date: str) -> Optional[pd.DataFrame]:
    """T0 行情（缺失/异常降级为 None，价格列显示 ``-``）。"""
    if loader is None:
        return None
    daily = None
    try:
        daily = loader.load_clean_daily_by_date(t0_date)
    except Exception as exc:  # noqa: BLE001 - 展示层降级
        logger.warning(f"指令展示加载 T0({t0_date}) 行情失败: {exc}")
    root = getattr(getattr(loader, "storage", None), "root_path", None)
    if root is None:
        return daily
    try:
        funds = load_display_fund_daily(Path(root), t0_date)
    except (OSError, ValueError) as exc:
        logger.warning(f"指令展示加载 T0({t0_date}) ETF 行情失败: {exc}")
        return daily
    if funds.empty:
        return daily
    funds = funds.assign(is_st=0)
    if daily is None or daily.empty:
        return funds
    fund_only = funds.loc[~funds["ts_code"].isin(daily["ts_code"])]
    return pd.concat([daily, fund_only], ignore_index=True)


def _field(item: Any, key: str, default: Any = None) -> Any:
    """统一读取 dataclass 属性与 dict 键。"""
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _weight_from_reason(reason: str) -> float:
    """旧链路：目标权重写在原因文本里时回退解析。"""
    match = _REASON_WEIGHT_PATTERN.search(reason)
    return float(match.group(1)) if match else 0.0


def _daily_maps(
    daily_frame: Optional[pd.DataFrame],
) -> Tuple[Dict[str, float], Dict[str, bool]]:
    """T0 日线 → (收盘价映射, ST 标记映射)；缺失列/非法值静默跳过。"""
    closes: Dict[str, float] = {}
    st_flags: Dict[str, bool] = {}
    if daily_frame is None or len(daily_frame) == 0:
        return closes, st_flags
    for record in daily_frame.to_dict("records"):
        ts_code = str(record.get("ts_code") or "")
        if not ts_code:
            continue
        price = pd.to_numeric(record.get("close"), errors="coerce")
        if pd.isna(price) or float(price) <= 0:
            price = pd.to_numeric(record.get("pre_close"), errors="coerce")
        if pd.notna(price) and float(price) > 0:
            closes[ts_code] = float(price)
        st_value = pd.to_numeric(record.get("is_st"), errors="coerce")
        st_flags[ts_code] = bool(pd.notna(st_value) and float(st_value) > 0)
    return closes, st_flags


def _round_price(value: float) -> float:
    """价格四舍五入到分（交易所口径，避免银行家舍入）。"""
    return float(Decimal(repr(float(value))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _format_price(value: Optional[float]) -> str:
    """价格展示：两位小数 + 千分位；缺失降级为 ``-``。"""
    return "-" if value is None else f"{value:,.2f}"


def _display_width(text: str) -> int:
    """终端显示宽度（东亚宽字符按 2 计）。"""
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return width


def _truncate_display(text: str, max_width: int) -> str:
    """按显示宽度截断（超宽补省略号）。"""
    if _display_width(text) <= max_width:
        return text
    kept: List[str] = []
    width = 0
    for char in text:
        char_width = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if width + char_width > max_width - 1:
            break
        kept.append(char)
        width += char_width
    return "".join(kept) + "…"


def _pad(text: str, width: int, align: str) -> str:
    """按显示宽度左右填充。"""
    gap = max(0, width - _display_width(text))
    return " " * gap + text if align == "right" else text + " " * gap


def _render(cells: Sequence[str], columns: Sequence[Tuple[str, int, str]]) -> str:
    """单元格 → 一行等宽文本。"""
    parts = [
        _pad(_truncate_display(str(text), width), width, align)
        for text, (_, width, align) in zip(cells, columns)
    ]
    return "  ".join(parts).rstrip()
