# -*- coding: utf-8 -*-
"""D5 诊断定向单元测试（纯 mock / 合成数据，严禁联网）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.diag_d5_liquidity_and_etf import (
    COMMISSION_RATE,
    ETF_LOT_SIZE,
    ETF_STAMP_TAX,
    MIN_COMMISSION,
    SLIPPAGE_RATE,
    build_etf_frame,
    calc_etf_buy,
    calc_etf_sell,
    compute_vr10,
    fetch_etf_with_yearly_check,
    fetch_tushare_paginated,
    rolling_empirical_percentile,
)


class _MockTushareClient:
    """模拟多页返回、跨页重复行或主键冲突的假 TuShare 客户端。"""

    def __init__(self, rows: pd.DataFrame, page_size: int = 2, overlap_last: bool = False):
        self._rows = rows.copy()
        self._page_size = page_size
        self._overlap_last = overlap_last
        self.calls = []

    def query(
        self,
        api_name: str,
        ts_code: str,
        start_date: str,
        end_date: str,
        limit: int = 2000,
        offset: int = 0,
    ) -> pd.DataFrame:
        self.calls.append((api_name, ts_code, start_date, end_date, limit, offset))
        sub = self._rows[
            (self._rows["ts_code"] == ts_code)
            & (self._rows["trade_date"] >= start_date)
            & (self._rows["trade_date"] <= end_date)
        ].reset_index(drop=True)
        if offset >= len(sub):
            return pd.DataFrame()
        eff_size = min(limit, self._page_size)
        chunk = sub.iloc[offset:offset + eff_size].copy()
        if self._overlap_last and offset > 0 and not chunk.empty:
            # 模拟跨页重复行（与上一页最后一行完全一致）
            dup_row = sub.iloc[offset - 1:offset].copy()
            chunk = pd.concat([dup_row, chunk], ignore_index=True)
        return chunk


def test_tushare_pagination_dedupe_and_yearly_check():
    """测试多页翻页至空页、跨页重复行精确去重以及年度交叉校验。"""
    df = pd.DataFrame(
        {
            "ts_code": ["511010.SH"] * 5,
            "trade_date": ["20191230", "20191231", "20200102", "20200103", "20200106"],
            "open": [100.0, 100.1, 100.2, 100.3, 100.4],
            "close": [100.1, 100.2, 100.3, 100.4, 100.5],
        }
    )
    client = _MockTushareClient(df, page_size=2, overlap_last=True)
    res, meta = fetch_tushare_paginated(
        client, "fund_daily", "511010.SH", "20190101", "20201231", limit=2
    )
    assert len(res) == 5
    assert meta["unique_rows"] == 5
    assert meta["dedup_removed"] >= 1
    assert meta["pages_fetched"] >= 3
    # 验证最后一次调用返回空表
    assert client.calls[-1][5] >= 5

    # 年度交叉校验通过
    client_y = _MockTushareClient(df, page_size=2, overlap_last=False)
    res_y, meta_y = fetch_etf_with_yearly_check(
        client_y, "fund_daily", "511010.SH", "20190101", "20201231", limit=2
    )
    assert meta_y["yearly_check_passed"] is True
    assert len(res_y) == 5


def test_tushare_pagination_primary_key_conflict_raises():
    """测试主键 (ts_code, trade_date) 内容冲突时必须显式报错。"""
    conflict_df = pd.DataFrame(
        {
            "ts_code": ["511010.SH", "511010.SH"],
            "trade_date": ["20200102", "20200102"],
            "open": [100.0, 101.0],
            "close": [100.5, 101.5],
        }
    )
    client = _MockTushareClient(conflict_df, page_size=10)
    with pytest.raises(ValueError, match="主键"):
        fetch_tushare_paginated(
            client, "fund_daily", "511010.SH", "20200101", "20201231", limit=10
        )


def test_build_etf_frame_validates_adj_and_cliff():
    """测试复权计算与异常除权断崖检测。"""
    daily = pd.DataFrame(
        {
            "ts_code": ["511010.SH"] * 3,
            "trade_date": ["20181123", "20200102", "20261029"],
            "open": [100.0, 101.0, 102.0],
            "high": [100.5, 101.5, 102.5],
            "low": [99.5, 100.5, 101.5],
            "close": [100.0, 101.0, 102.0],
        }
    )
    adj = pd.DataFrame(
        {
            "ts_code": ["511010.SH"] * 3,
            "trade_date": ["20181123", "20200102", "20261029"],
            "adj_factor": [1.0, 1.01, 1.02],
        }
    )
    out = build_etf_frame(daily, adj)
    assert np.isclose(out.loc[1, "close_adj"], 101.0 * 1.01)

    # 制造异常断崖（>20% 单日涨跌幅）应报错
    adj_bad = adj.copy()
    adj_bad.loc[1, "adj_factor"] = 1.5
    with pytest.raises(ValueError, match="断崖"):
        build_etf_frame(daily, adj_bad)


def test_etf_cost_no_stamp_tax_min_commission_and_lot_size():
    """测试 ETF 成本免征卖出印花税、遵守 5 元最低佣金与 100 份整手约束。"""
    assert ETF_STAMP_TAX == 0.0

    # 小额买入：测试 100 份整手与 5 元最低佣金
    shares, adj_shares, fee_buy, cash_left = calc_etf_buy(
        budget=1050.0, open_price=4.0, adj_factor=2.0
    )
    assert shares % ETF_LOT_SIZE == 0
    assert shares == 200  # 200 * 4.002 + 5 = 805.4 <= 1050; 300 * 4.002 > 1050
    assert np.isclose(adj_shares, 200 / 2.0)
    expected_buy_slip = 200 * 4.0 * SLIPPAGE_RATE
    assert np.isclose(fee_buy, MIN_COMMISSION + expected_buy_slip)
    assert cash_left > 0.0

    # 大额买入：佣金按费率计算超过 5 元
    shares_big, adj_big, fee_big, left_big = calc_etf_buy(
        budget=100_000.0, open_price=5.0, adj_factor=1.0
    )
    assert shares_big % ETF_LOT_SIZE == 0
    gross_big = shares_big * 5.0 * (1.0 + SLIPPAGE_RATE)
    expected_comm = gross_big * COMMISSION_RATE
    assert expected_comm > MIN_COMMISSION
    assert np.isclose(fee_big, expected_comm + shares_big * 5.0 * SLIPPAGE_RATE)
    assert left_big >= 0.0

    # 卖出：免征印花税，仅扣佣金（最低 5 元）与滑点
    proceeds_small, fee_sell_small = calc_etf_sell(
        adj_shares=adj_shares, open_price=4.0, adj_factor=2.0
    )
    exec_gross_small = 200 * 4.0 * (1.0 - SLIPPAGE_RATE)
    assert np.isclose(proceeds_small, exec_gross_small - MIN_COMMISSION)
    assert np.isclose(fee_sell_small, MIN_COMMISSION + 200 * 4.0 * SLIPPAGE_RATE)

    proceeds_big, fee_sell_big = calc_etf_sell(
        adj_shares=adj_big, open_price=5.0, adj_factor=1.0
    )
    exec_gross_sell = shares_big * 5.0 * (1.0 - SLIPPAGE_RATE)
    comm_sell = exec_gross_sell * COMMISSION_RATE
    assert np.isclose(proceeds_big, exec_gross_sell - comm_sell)
    assert np.isclose(fee_sell_big, comm_sell + shares_big * 5.0 * SLIPPAGE_RATE)


def test_vr10_and_rolling_percentile_strictly_no_future_leakage():
    """测试 VR_10 方差比数学性质与 252 日滚动分位严格只用 [T-252, T-1] 历史。"""
    # 完全同步收益：VR_10 应严格等于 1.0
    base = np.array([0.01, -0.02, 0.015, -0.01, 0.005, -0.03, 0.02, -0.005, 0.01, -0.015])
    sync_mat = np.column_stack([base, base, base, base])
    assert np.isclose(compute_vr10(sync_mat), 1.0)

    # 严格反相两股：等权均值恒为 0，VR_10 应严格等于 0.0
    anti_mat = np.column_stack([base, -base])
    assert np.isclose(compute_vr10(anti_mat), 0.0)

    # 252 日滚动分位无前视泄漏检验：篡改 T+1 之后的未来值，T 及之前结果必须逐位一致
    rng = np.random.default_rng(123)
    series_a = rng.normal(0.0, 1.0, size=320)
    series_b = series_a.copy()
    cut = 280
    series_b[cut + 1:] = 999.0  # 极端篡改未来全部数据

    q_a = rolling_empirical_percentile(series_a, window=252)
    q_b = rolling_empirical_percentile(series_b, window=252)

    assert np.all(np.isnan(q_a[:252]))
    assert np.array_equal(q_a[252:cut + 1], q_b[252:cut + 1])

    # 精确手工核对 T=252：只用 [0, 251]，不含 T=252 自身
    expected_252 = float(np.mean(series_a[:252] <= series_a[252]))
    assert np.isclose(q_a[252], expected_252)
