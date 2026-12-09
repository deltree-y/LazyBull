"""技术指标因子模块

提供常见技术指标的计算：RSI、KDJ、MACD、布林带等
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from typing import List
import logging

logger = logging.getLogger(__name__)

# KDJ 对停牌/缺行 NaN 段的前向填充上限（交易日）：短期缺口保持停牌前 RSV，
# 长期停牌不填充（回退 fillna(50) 重置），避免指标长期僵化后在复牌日跳变
_KDJ_RSV_FFILL_LIMIT = 3


def calculate_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算RSI（相对强弱指标）
    
    Args:
        df: DataFrame，需包含 ts_code, trade_date, close_adj
        window: RSI 窗口，默认14
        
    Returns:
        DataFrame，包含 ts_code, trade_date, rsi_{window}
    """
    if False:   #原始实现：逐行计算，效率较低
        col_name = f'rsi_{window}'
        df_calc = df[['ts_code', 'trade_date', 'close_adj']].copy()
        df_calc.sort_values(['ts_code', 'trade_date'], inplace=True)
        
        # 1. 分组计算 Diff
        delta = df_calc.groupby('ts_code')['close_adj'].diff()
        
        # 2. 计算 Gain/Loss
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        
        # 3. 使用 transform 自动对齐索引，避免 join 报错
        avg_gain = gain.groupby(df_calc['ts_code']).rolling(window=window, min_periods=window).mean().reset_index(level=0, drop=True)
        avg_loss = loss.groupby(df_calc['ts_code']).rolling(window=window, min_periods=window).mean().reset_index(level=0, drop=True)
        
        # 4. 计算 RSI
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df_calc[col_name] = 100 - (100 / (1 + rs))
        
        result = df_calc[['ts_code', 'trade_date', col_name]]
        return result
    else:   #优化实现：全局排序 + 向量化计算，效率更高
        col_name = f'rsi_{window}'
        # 1. 排序并提取 values，转为 Numpy 运算避开索引开销
        # 使用 .copy() 避免对原始 DataFrame 原地添加临时列 g/l，防止意外污染调用方数据
        df = df.sort_values(['ts_code', 'trade_date']).copy()
        close = df['close_adj'].values
        codes = df['ts_code'].values
        
        # 2. 计算全局差值
        delta = np.zeros_like(close)
        delta[1:] = np.diff(close)
        
        # 3. 处理股票切换处的 delta (不同股票之间不应计算差值)
        # 如果当前行的 ts_code 不等于前一行的，将 delta 设为 0
        mask_new_code = (codes[1:] != codes[:-1])
        delta[1:][mask_new_code] = 0
        
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        
        # 4. 使用快速滑动平均 (使用 uniform filter 的向量化实现)
        # 这里用 pandas 的 rolling 但不带分组，速度会快很多
        # 或者为了极致性能，我们可以利用卷积/累加和
        def fast_rolling_mean(arr, window):
            # 我们可以利用 cumsum 实现快速滑动平均，或者直接调用无分组的 pandas
            return pd.Series(arr).rolling(window=window, min_periods=window).mean().values

        # 注意：为了处理不同股票的边界，这里仍然需要按组处理，
        # 但我们通过将 gain/loss 直接放回 DataFrame 一次性处理来优化
        df['g'] = gain
        df['l'] = loss
        
        # 优化点：合并 groupby 减少重复分组开销
        grouped = df.groupby('ts_code', sort=False)
        # 使用 engine='cython' 或直接在 Series 上调用
        avg_gain = grouped['g'].transform(lambda x: x.rolling(window).mean())
        avg_loss = grouped['l'].transform(lambda x: x.rolling(window).mean())
        
        # 5. 计算 RSI
        # 这里的 np.where 相当于原来的 replace(0, np.nan) 但更高效
        rs = np.where(avg_loss == 0, np.nan, avg_gain / avg_loss)
        df[col_name] = 100 - (100 / (1 + rs))
        
        return df[['ts_code', 'trade_date', col_name]]

def calculate_kdj(df: pd.DataFrame, n: int = 9, m1: int = 3, m2: int = 3) -> pd.DataFrame:
    """计算KDJ指标
    
    Args:
        df: DataFrame，需包含 ts_code, trade_date, high_adj, low_adj, close_adj
        n: KDJ 的 N 参数，默认9
        m1: K 的平滑参数，默认3
        m2: D 的平滑参数，默认3
        
    Returns:
        DataFrame，包含 ts_code, trade_date, kdj_k, kdj_d, kdj_j
    """
    # 1. 预处理：只取必要列并排序，确保计算逻辑正确
    # 使用 reset_index 确保我们有一个干净的单层索引用于最后合并
    df_calc = df[['ts_code', 'trade_date', 'high_adj', 'low_adj', 'close_adj']].copy()
    df_calc.sort_values(['ts_code', 'trade_date'], inplace=True)
    
    # 2. 向量化计算 N 日内最高价和最低价
    # 使用 groupby().rolling() 计算后，用 reset_index(level=0, drop=True) 剔除掉多余的 ts_code 索引层级
    # 这样剩下的索引就和 df_calc 的索引完全一致，可以直接赋值
    gp = df_calc.groupby('ts_code', group_keys=False)
    
    low_n = gp['low_adj'].rolling(window=n, min_periods=n).min().reset_index(level=0, drop=True)
    high_n = gp['high_adj'].rolling(window=n, min_periods=n).max().reset_index(level=0, drop=True)

    # RSV 窗口有效性：low_n/high_n 均非 NaN 才认为窗口内有效观测足够；
    # 停牌/上市初期等窗口不足时，最终 KDJ 输出掩码为 NaN（避免伪信号）
    window_valid = low_n.notna() & high_n.notna()
    
    # 3. 计算 RSV
    denom = (high_n - low_n).replace(0, np.nan)
    rsv = 100 * (df_calc['close_adj'] - low_n) / denom
    
    # 填充 RSV 的 NaN：
    #   - 先在每只股票内部做前向填充（ffill limit），短期停牌（<= _KDJ_RSV_FFILL_LIMIT 日）
    #     保持停牌前 RSV，避免长期停牌指标僵化后在复牌日跳变
    #   - 再用 50 填充剩余 NaN（长期停牌后重置、或股票历史起始阶段窗口不足），
    #     符合传统 KDJ 初始值为 50 的约定
    df_calc['rsv_tmp'] = (
        rsv.groupby(df_calc['ts_code'])
           .transform(lambda x: x.ffill(limit=_KDJ_RSV_FFILL_LIMIT).fillna(50.0))
    )
    
    # 4. 计算 K, D, J (使用 transform 避免索引冲突)
    # transform 会保持与原 df_calc 相同的索引结构，彻底解决 join 失败问题
    df_calc['kdj_k'] = df_calc.groupby('ts_code')['rsv_tmp'].transform(
        lambda x: x.ewm(com=m1 - 1, adjust=False).mean()
    )
    
    df_calc['kdj_d'] = df_calc.groupby('ts_code')['kdj_k'].transform(
        lambda x: x.ewm(com=m2 - 1, adjust=False).mean()
    )
    
    df_calc['kdj_j'] = 3 * df_calc['kdj_k'] - 2 * df_calc['kdj_d']

    # 窗口有效观测不足的行掩码为 NaN：内部状态可以重置（ffill/fillna 仅用于 EWM 演化），
    # 但最终输出不给"看似有效"的数值，与 volatility 等因子保持一致的缺失语义（审计评审意见2）
    df_calc.loc[~window_valid, ['kdj_k', 'kdj_d', 'kdj_j']] = np.nan
    
    # 5. 按照原要求构造返回结果
    result = df_calc[['ts_code', 'trade_date', 'kdj_k', 'kdj_d', 'kdj_j']].copy()
    
    return result


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """计算MACD指标
    
    Args:
        df: DataFrame，需包含 ts_code, trade_date, close_adj
        fast: 快线周期，默认12
        slow: 慢线周期，默认26
        signal: 信号线周期，默认9
        
    Returns:
        DataFrame，包含 ts_code, trade_date, macd_dif, macd_dea, macd_hist
    """
    
    # 1. 预处理：只取必要列并全局排序（只需排序一次）
    df_calc = df[['ts_code', 'trade_date', 'close_adj']].copy()
    df_calc.sort_values(['ts_code', 'trade_date'], inplace=True)
    
    # 定义分组对象
    gp = df_calc.groupby('ts_code')['close_adj']
    
    # 2. 向量化计算快慢 EMA
    # transform(lambda x: ...) 会保持索引与 df_calc 一致，直接赋值不会报错
    ema_fast = gp.transform(lambda x: x.ewm(span=fast, adjust=False).mean())
    ema_slow = gp.transform(lambda x: x.ewm(span=slow, adjust=False).mean())
    
    # 3. 计算 DIF
    df_calc['macd_dif'] = ema_fast - ema_slow
    
    # 4. 计算 DEA (DIF 的信号线)
    # 针对 DIF 再次进行分组平滑
    df_calc['macd_dea'] = df_calc.groupby('ts_code')['macd_dif'].transform(
        lambda x: x.ewm(span=signal, adjust=False).mean()
    )
    
    # 5. 计算 MACD 柱状图
    df_calc['macd_hist'] = (df_calc['macd_dif'] - df_calc['macd_dea']) * 2
    
    # 6. 整理返回结果，变量名仍为 result
    result = df_calc[['ts_code', 'trade_date', 'macd_dif', 'macd_dea', 'macd_hist']].copy()
    
    return result


def calculate_bollinger_bands(df: pd.DataFrame, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """计算布林带指标
    
    Args:
        df: DataFrame，需包含 ts_code, trade_date, close_adj
        window: 移动平均窗口，默认20
        num_std: 标准差倍数，默认2.0
        
    Returns:
        DataFrame，包含 ts_code, trade_date, bb_middle, bb_upper, bb_lower, bb_width, bb_pct
    """
    
    # 1. 预处理：排序并提取核心数据，减少内存负担
    df_calc = df[['ts_code', 'trade_date', 'close_adj']].copy()
    df_calc.sort_values(['ts_code', 'trade_date'], inplace=True)
    
    # 2. 向量化分组滚动计算
    # 使用 reset_index(level=0, drop=True) 剔除 groupby 产生的额外索引层，解决 Join 报错
    gp = df_calc.groupby('ts_code')['close_adj']
    
    # 计算中轨（SMA）
    df_calc['bb_middle'] = gp.rolling(window=window, min_periods=window).mean().reset_index(level=0, drop=True)
    
    # 计算标准差
    rolling_std = gp.rolling(window=window, min_periods=window).std().reset_index(level=0, drop=True)
    
    # 3. 计算上下轨
    df_calc['bb_upper'] = df_calc['bb_middle'] + num_std * rolling_std
    df_calc['bb_lower'] = df_calc['bb_middle'] - num_std * rolling_std
    
    # 4. 计算带宽（Width）和 %B 指标
    # 提前处理分母为 0 的情况
    diff_upper_lower = (df_calc['bb_upper'] - df_calc['bb_lower']).replace(0, np.nan)
    
    df_calc['bb_width'] = diff_upper_lower / df_calc['bb_middle'].replace(0, np.nan)
    df_calc['bb_pct'] = (df_calc['close_adj'] - df_calc['bb_lower']) / diff_upper_lower
    
    # 5. 整理返回结果，变量名为 result
    result = df_calc[['ts_code', 'trade_date', 'bb_middle', 'bb_upper', 'bb_lower', 'bb_width', 'bb_pct']].copy()
    
    return result


MACD_STATE_VERSION = "macd_12_26_9_adjust_false_ignore_na_false_v1"


def price_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _advance(mean: np.ndarray, weight: np.ndarray, values: np.ndarray, span: int) -> None:
    alpha = 2.0 / (span + 1)
    initialized = np.isfinite(mean)
    observed = np.isfinite(values)
    weight[initialized] *= 1.0 - alpha
    both = initialized & observed
    mean[both] = (weight[both] * mean[both] + alpha * values[both]) / (weight[both] + alpha)
    mean[observed & ~initialized] = values[observed & ~initialized]
    weight[observed] = 1.0


class MacdState:
    """稳定证券键、三个均值及权重。按开市日身份检查追加与重复输入。"""

    def __init__(self, calendar: list[str], calendar_origin: str) -> None:
        self.calendar = calendar
        self.calendar_origin = calendar_origin
        self.n_days = 0
        self.prefix = price_digest(f"{MACD_STATE_VERSION}:{calendar_origin}".encode())
        self.last_input: str | None = None
        self.registry: dict[str, int] = {}
        self.means = np.full((3, 16384), np.nan, dtype="float64")
        self.weights = np.ones_like(self.means)

    def step(self, day: str, price: pd.Series, fingerprint: str) -> pd.Series:
        if self.n_days and day == self.calendar[self.n_days - 1]:
            if self.last_input != fingerprint:
                raise ValueError(f"{day} 原件已变更，须从变更日前的有效检查点重放")
            return self._on_codes(price.index)
        if self.n_days == len(self.calendar) or day != self.calendar[self.n_days]:
            raise ValueError(f"MACD 开市日顺序不符：{day}，已推进 {self.n_days} 日")
        if not price.index.is_unique:
            raise ValueError(f"{day} MACD 输入证券键重复")
        for code in price.index:
            self.registry.setdefault(code, len(self.registry))
        count = len(self.registry)
        if count > self.means.shape[1]:
            extra = max(count, self.means.shape[1])
            self.means = np.pad(self.means, ((0, 0), (0, extra)), constant_values=np.nan)
            self.weights = np.pad(self.weights, ((0, 0), (0, extra)), constant_values=1.0)
        daily = np.full(count, np.nan)
        ids = [self.registry[code] for code in price.index]
        daily[ids] = price.to_numpy(dtype="float64")
        mean = self.means[:, :count]
        weights = self.weights[:, :count]
        _advance(mean[0], weights[0], daily, 12)
        _advance(mean[1], weights[1], daily, 26)
        _advance(mean[2], weights[2], mean[0] - mean[1], 9)
        self.n_days += 1
        self.last_input = fingerprint
        self.prefix = price_digest(f"{self.prefix}:{fingerprint}".encode())
        return self._on_codes(price.index)

    def _on_codes(self, codes: pd.Index) -> pd.Series:
        ids = [self.registry[code] for code in codes]
        fast, slow, signal = self.means[:, ids]
        return pd.Series(2.0 * (fast - slow - signal), index=codes, name="macd_hist")

    def save(self, path: Path) -> None:
        if not self.n_days:
            raise ValueError("空状态无检查点")
        keys = list(self.registry)
        meta = {
            "version": MACD_STATE_VERSION,
            "calendar_origin": self.calendar_origin,
            "calendar_prefix_sha256": price_digest(",".join(self.calendar[: self.n_days]).encode()),
            "n_days": self.n_days,
            "last_day": self.calendar[self.n_days - 1],
            "last_input": self.last_input,
            "prefix": self.prefix,
        }
        temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                metadata=json.dumps(meta),
                codes=np.asarray(keys, dtype=str),
                means=self.means[:, : len(keys)],
                weights=self.weights[:, : len(keys)],
            )
        temporary.replace(path)

    @classmethod
    def load(
        cls, path: Path, calendar: list[str], calendar_origin: str, expected_prefix: str
    ) -> MacdState:
        state = cls(calendar, calendar_origin)
        with np.load(path, allow_pickle=False) as record:
            meta = json.loads(str(record["metadata"]))
            n_days = meta["n_days"]
            if (
                meta["version"] != MACD_STATE_VERSION
                or meta.get("calendar_origin", meta.get("calendar_sha")) != calendar_origin
                or not 0 < n_days <= len(calendar)
                or calendar[n_days - 1] != meta["last_day"]
                or meta["prefix"] != expected_prefix
            ):
                raise ValueError(f"MACD 检查点算法、日历或输入前缀无效：{path}")
            calendar_digest = price_digest(",".join(calendar[:n_days]).encode())
            if meta.get("calendar_prefix_sha256", calendar_digest) != calendar_digest:
                raise ValueError(f"MACD 检查点开市日历前缀变化：{path}")
            keys = record["codes"].tolist()
            means, weights = record["means"], record["weights"]
            if (
                len(set(keys)) != len(keys)
                or means.shape != (3, len(keys))
                or weights.shape != means.shape
            ):
                raise ValueError(f"MACD 检查点证券键或均值权重形状无效：{path}")
        capacity = max(len(keys), state.means.shape[1])
        state.means = np.pad(means, ((0, 0), (0, capacity - len(keys))), constant_values=np.nan)
        state.weights = np.pad(weights, ((0, 0), (0, capacity - len(keys))), constant_values=1.0)
        state.registry = dict(zip(keys, range(len(keys)), strict=True))
        state.n_days, state.last_input, state.prefix = n_days, meta["last_input"], meta["prefix"]
        return state
