# -*- coding: utf-8 -*-
"""纸面「下一交易日指令」表格渲染测试（单一实现：终端与推送共用）。"""

import tempfile
from types import SimpleNamespace

import pandas as pd
import pytest

from src.lazybull.paper import PaperStorage
from src.lazybull.paper.models import TradeInstruction
from src.lazybull.v2.hosts.paper.instruction_format import (
    build_instruction_rows,
    format_instruction_table,
    limit_ratio_for,
)


@pytest.fixture
def temp_paper_storage():
    """临时纸面交易存储。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield PaperStorage(tmpdir)


def _daily_frame(records):
    return pd.DataFrame(records)


def test_limit_ratio_by_board_and_st():
    """涨跌幅限制按板块推断，ST 优先 5%。"""
    assert limit_ratio_for("601005.SH") == 0.10
    assert limit_ratio_for("002075.SZ") == 0.10
    assert limit_ratio_for("300750.SZ") == 0.20
    assert limit_ratio_for("301001.SZ") == 0.20
    assert limit_ratio_for("688981.SH") == 0.20
    assert limit_ratio_for("830799.BJ") == 0.30
    assert limit_ratio_for("920001.BJ") == 0.30
    assert limit_ratio_for("601005.SH", is_st=True) == 0.05


def test_buy_table_has_name_price_limit_and_total():
    """买入表格：名称/量/权重/T0 收盘/T1 涨停/金额 + 合计支出。"""
    frame = _daily_frame(
        [
            {"ts_code": "002075.SZ", "close": 3.18, "pre_close": 3.15, "is_st": 0},
            {"ts_code": "601005.SH", "close": 1.14, "pre_close": 1.13, "is_st": 0},
        ]
    )
    items = [
        TradeInstruction(
            ts_code="002075.SZ",
            action="buy",
            shares=23100,
            price_type="close",
            reason="信号生成",
            source_date="20261102",
            target_weight=0.0758,
        ),
        TradeInstruction(
            ts_code="601005.SH",
            action="buy",
            shares=86900,
            price_type="close",
            reason="信号生成",
            source_date="20261102",
            target_weight=0.10,
        ),
    ]
    rows = build_instruction_rows(
        items,
        action="buy",
        stock_names={"002075.SZ": "沙钢股份", "601005.SH": "重庆钢铁"},
        daily_frame=frame,
    )
    lines = format_instruction_table(rows, "buy")
    text = "\n".join(lines)

    assert "股票名称(代码)" in text
    assert "T1涨停" in text
    assert "沙钢股份(002075.SZ)" in text
    assert "重庆钢铁(601005.SH)" in text
    assert "7.58%" in text
    assert "3.18" in text
    # 3.18 × 1.10 = 3.498 ⇒ 四舍五入到分 = 3.50
    assert "3.50" in text
    assert "73,458" in text  # 23,100 × 3.18
    assert "99,066" in text  # 86,900 × 1.14
    assert "合计支出: 约 172,524 元（按 T0 收盘价估算）" in text


def test_sell_table_has_limit_down_and_total():
    """卖出表格：T1 跌停 + 预计回收 + 合计回收。"""
    frame = _daily_frame([{"ts_code": "600780.SH", "close": 5.70, "is_st": 0}])
    items = [
        TradeInstruction(
            ts_code="600780.SH",
            action="sell",
            shares=11400,
            price_type="close",
            reason="持有期到期卖出",
            source_date="20261102",
        )
    ]
    rows = build_instruction_rows(
        items, action="sell", stock_names={"600780.SH": "通宝能源"}, daily_frame=frame
    )
    text = "\n".join(format_instruction_table(rows, "sell"))

    assert "T1跌停" in text
    assert "预计回收" in text
    assert "通宝能源(600780.SH)" in text
    assert "5.13" in text  # 5.70 × 0.90 = 5.13
    assert "64,980" in text  # 11,400 × 5.70
    assert "合计回收: 约 64,980 元（按 T0 收盘价估算）" in text
    assert "持有期到期卖出" in text


def test_missing_price_degrades_without_backfill():
    """缺 T0 收盘价：价格/金额列降级为 "-"，不计入合计并显式提示。"""
    rows = build_instruction_rows(
        [{"ts_code": "999999.SZ", "shares": 100, "reason": "测试缺失"}],
        action="sell",
        stock_names={},
        daily_frame=_daily_frame([{"ts_code": "600780.SH", "close": 5.70}]),
    )
    text = "\n".join(format_instruction_table(rows, "sell"))

    assert "999999.SZ" in text
    assert "合计回收: 约 0 元" in text
    assert "1 只缺 T0 收盘价未计入" in text


def test_weight_falls_back_to_reason_text():
    """target_weight 缺省时回退解析原因中的权重文本。"""
    rows = build_instruction_rows(
        [{"ts_code": "600780.SH", "shares": 100, "reason": "加仓买入 权重=0.08"}],
        action="buy",
        daily_frame=None,
    )
    assert rows[0].target_weight == pytest.approx(0.08)
    assert "8.00%" in "\n".join(format_instruction_table(rows, "buy"))


def test_st_uses_five_percent_limit():
    """ST 股票按 5% 计算涨跌停参考价。"""
    frame = _daily_frame([{"ts_code": "000001.SZ", "close": 10.00, "is_st": 1}])
    rows = build_instruction_rows(
        [{"ts_code": "000001.SZ", "shares": 100, "reason": "信号生成"}],
        action="buy",
        stock_names={"000001.SZ": "ST测试"},
        daily_frame=frame,
    )
    assert rows[0].limit_price == pytest.approx(10.50)


def test_format_next_day_instructions_end_to_end(temp_paper_storage, monkeypatch):
    """端到端：指令经真实格式函数输出表格（名称/T0 行情来自数据加载器）。"""
    from src.lazybull.v2.hosts.paper import reporting as reporting_module

    instructions = [
        TradeInstruction(
            ts_code="603115.SH",
            action="sell",
            shares=100,
            price_type="close",
            reason="减仓调整",
            source_date="20260202",
            target_weight=0.15,
        ),
        TradeInstruction(
            ts_code="600519.SH",
            action="buy",
            shares=200,
            price_type="close",
            reason="补位槽位-补位槽位-加仓买入（无可用空槽）（无可用空槽）",
            source_date="20260202",
            target_weight=0.20,
        ),
    ]
    temp_paper_storage.save_instructions("20260203", instructions)

    class _FakeLoader:
        def __init__(self, storage, verbose=False):
            self.storage = storage

        def build_stock_names_dict(self):
            return {"603115.SH": "三维通信", "600519.SH": "贵州茅台"}

        def load_clean_daily_by_date(self, trade_date):
            return _daily_frame(
                [
                    {"ts_code": "603115.SH", "close": 10.00, "is_st": 0},
                    {"ts_code": "600519.SH", "close": 1500.00, "is_st": 0},
                ]
            )

    monkeypatch.setattr(reporting_module, "DataLoader", _FakeLoader)

    runner = SimpleNamespace(
        paper_storage=temp_paper_storage,
        _correct_trade_date=lambda trade_date: trade_date,
        _get_next_trade_date=lambda trade_date: "20260203",
        storage=object(),
    )

    text = reporting_module.format_next_day_instructions("20260202", runner=runner)

    assert "下一交易日指令 (20260203)" in text
    assert "卖1笔 买1笔" in text
    assert "三维通信(603115.SH)" in text
    assert "贵州茅台(600519.SH)" in text
    assert "9.00" in text  # 卖出跌停 10.00 × 0.90
    assert "1,650.00" in text  # 买入涨停 1500 × 1.10
    assert "300,000" in text  # 200 × 1500
    assert "合计支出: 约 300,000 元（按 T0 收盘价估算）" in text
    assert "合计回收: 约 1,000 元（按 T0 收盘价估算）" in text
