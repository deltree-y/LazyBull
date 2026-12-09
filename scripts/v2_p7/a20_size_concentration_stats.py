"""A2.0 预登记的同仓位现金对照、收益归因与经济门槛。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cash_path(base: pd.DataFrame, capped: pd.DataFrame) -> pd.DataFrame:
    """日初以约束账的股票权重持有原股篮子，单列原单位权益的交易费。"""
    np.testing.assert_array_equal(base.trade_date, capped.trade_date)
    b = base.total_value.to_numpy(dtype=float)
    c = capped.total_value.to_numpy(dtype=float)
    m = base.market_value.to_numpy(dtype=float)
    target = capped.market_value.to_numpy(dtype=float) / c
    assert np.isfinite(target).all() and (target >= -1e-12).all() and (target <= 1 + 1e-12).all()
    rf_b = base.fees.to_numpy()[1:] / b[:-1]
    rf_c = capped.fees.to_numpy()[1:] / c[:-1]
    gross_pnl = np.diff(b) + base.fees.to_numpy()[1:]
    flat = np.abs(m[:-1]) <= 1e-7
    if np.any(flat & ((target[:-1] > 1e-10) | (np.abs(gross_pnl) > 1e-6))):
        raise ValueError("原账无期初股票，无法识别当日股票篮子回报")
    stock_return = np.divide(gross_pnl, m[:-1], out=np.zeros(len(gross_pnl)), where=~flat)
    original_r = np.diff(b) / b[:-1]
    np.testing.assert_allclose(m[:-1] / b[:-1] * stock_return - rf_b, original_r, atol=1e-13)
    control_r = target[:-1] * stock_return - rf_b
    capped_r = np.diff(c) / c[:-1]
    weight_effect = (target[:-1] - m[:-1] / b[:-1]) * stock_return
    composition = capped_r + rf_c - target[:-1] * stock_return
    fee_effect = rf_b - rf_c
    np.testing.assert_allclose(control_r - original_r, weight_effect, atol=1e-13)
    np.testing.assert_allclose(capped_r - control_r, composition + fee_effect, atol=1e-13)
    equity = np.r_[b[0], b[0] * np.cumprod(1 + control_r)]
    assert (equity > 0).all()
    return pd.DataFrame(
        dict(
            trade_date=base.trade_date.to_numpy(),
            nav=equity / equity[0],
            total_value=equity,
            market_value=target * equity,
            cash_equivalent=equity * (1 - target),
            weight=target,
            fees=np.r_[0.0, equity[:-1] * rf_b],
            stock_unit_return=np.r_[0.0, stock_return],
            base_return=np.r_[0.0, original_r],
            cap_return=np.r_[0.0, capped_r],
            cash_return=np.r_[0.0, control_r],
            weight_effect=np.r_[0.0, weight_effect],
            composition_effect=np.r_[0.0, composition],
            fee_effect=np.r_[0.0, fee_effect],
        )
    )


def compound_attribution(window: pd.DataFrame) -> dict[str, float]:
    """用当期起始资产和随后对照增长，将日收益率差结转至窗口末，精确加回累计差。"""
    frame = window.iloc[1:]

    def linked(leading: pd.Series, following: pd.Series, component: pd.Series) -> float:
        a = leading.to_numpy()
        b = following.to_numpy()
        before = np.r_[1.0, np.cumprod(1 + a[:-1])]
        after = np.r_[np.cumprod((1 + b[:0:-1]))[::-1], 1.0]
        return float((before * component.to_numpy() * after).sum())

    weight = linked(frame.cash_return, frame.base_return, frame.weight_effect)
    mix = linked(frame.cap_return, frame.cash_return, frame.composition_effect)
    fee = linked(frame.cap_return, frame.cash_return, frame.fee_effect)
    difference = np.prod(1 + frame.cap_return) - np.prod(1 + frame.base_return)
    np.testing.assert_allclose(weight + mix + fee, difference, rtol=1e-10, atol=1e-12)
    return dict(
        stock_weight_contribution=weight,
        stock_composition_and_trading=mix,
        fee_rate_contribution=fee,
    )


def verdict(pairs: pd.DataFrame) -> list[dict]:
    """报出全部门槛，严格比较未舍入读数，即便首项失败也计算余项。"""
    rows = pairs.set_index("window")
    main, stress = rows.loc["main"], rows.loc["stress"]
    years = rows.loc[[str(i) for i in range(2019, 2027)]]
    rising = years.loc[years.sse_return.gt(0), "return_diff"]
    return [
        dict(
            measure="main_mdd",
            actual=main.mdd_narrow,
            threshold=0.03,
            passed=bool(main.mdd_narrow >= 0.03),
        ),
        dict(
            measure="main_mdd_lower90",
            actual=main.mdd_narrow_p5,
            threshold=0.0,
            passed=bool(main.mdd_narrow_p5 > 0),
        ),
        dict(
            measure="main_cagr",
            actual=main.cagr_diff,
            threshold=-0.01,
            passed=bool(main.cagr_diff >= -0.01),
        ),
        dict(
            measure="stress_return",
            actual=stress.return_diff,
            threshold=0.02,
            passed=bool(stress.return_diff >= 0.02),
        ),
        dict(
            measure="stress_over_cash",
            actual=stress.return_mix,
            threshold=0.0,
            passed=bool(stress.return_mix > 0),
        ),
        dict(
            measure="fixed_mdd_count",
            actual=int(years.mdd_narrow.gt(0).sum()),
            threshold=4,
            passed=bool(years.mdd_narrow.gt(0).sum() >= 4),
        ),
        dict(
            measure="rising_mean",
            actual=float(rising.mean()),
            threshold=-0.03,
            passed=bool(rising.mean() >= -0.03),
        ),
        dict(
            measure="rising_worst",
            actual=float(rising.min()),
            threshold=-0.08,
            passed=bool(rising.min() >= -0.08),
        ),
    ]
