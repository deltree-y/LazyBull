"""风控公告类数据加载 Mixin（pledge_stat / share_float / block_trade）。

与 `DataLoader` 组合使用（`loader.py` 的 `class DataLoader(AnnouncementRiskLoaderMixin)`），
避免向已较大的 loader.py 继续追加方法，保持"新增功能对应新增文件"。

各数据集分区存储约定：
  - pledge_stat : 季分区（end_date），对齐 fina_indicator
  - share_float : 年分区（ann_date），对齐 report_rc（PIT 按公告日）
  - block_trade : 日分区（trade_date），对齐 margin_detail
"""

from bisect import bisect_left
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Optional, TypeVar

import pandas as pd

from ..common.date_utils import normalize_series_to_yyyymmdd

#: PIT 前向填充类公告数据的加载起点（质押专用，单一来源）。
#:
#: 质押为**季频**，T 日的取值可能来自数千天前的公告（实测
#: 2024-07 的质押率来自 2023-06-30、`pledge_freshness_days` 可达 2590 天）。
#: 调用方若只按"批次预热窗口"（如 start_date − 7 个月）传 start_date，会一个
#: 季度分区都取不到 → 质押列整列消失（handler 在 lookup 为空时不产出列，
#: 导致 cs_train 各日期 schema 不一致）、`pledge_high_flag`/`pledge_delta`
#: 被静默零填充。凡需要 PIT 前向填充语义的调用都必须从此常量起（上界仍传
#: end_date，避免未来分区泄露）。
ANNOUNCEMENT_PIT_LOOKBACK_START = "20100101"


class AnnouncementRiskLoaderMixin:
    """为 DataLoader 提供质押/解禁/大宗三类原始数据加载方法。"""

    # ── pledge_stat：季分区 ─────────────────────────────────

    def load_pledge_stat(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """加载股权质押统计（按 end_date 季分区）。

        Args:
            start_date: 开始日期 YYYYMMDD（可选）
            end_date: 结束日期 YYYYMMDD（可选）

        Returns:
            质押统计 DataFrame（ts_code, end_date, pledge_ratio 等），无数据返回 None
        """
        df = (
            self.storage.load_raw_by_date_range("pledge_stat", start_date, end_date)
            if start_date and end_date
            else self.storage.load_raw("pledge_stat")
        )
        if df is None:
            return None
        if "end_date" in df.columns:
            df["end_date"] = normalize_series_to_yyyymmdd(df["end_date"])
        return df

    # ── share_float：年分区（PIT 按 ann_date）────────────────

    def load_share_float(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """加载限售解禁数据（按 ann_date 年分区）。

        按公告日（ann_date）过滤，保证 PIT：T 日仅能看到 ann_date <= T 的解禁公告，
        float_date 为未来解禁日（用于计算 days_to_unlock）。

        Args:
            start_date: 开始日期 YYYYMMDD（可选）
            end_date: 结束日期 YYYYMMDD（可选）

        Returns:
            限售解禁 DataFrame（ts_code, ann_date, float_date, float_share, float_ratio 等）
        """
        df = (
            self.storage.load_raw_by_date_range("share_float", start_date, end_date)
            if start_date and end_date
            else self.storage.load_raw("share_float")
        )
        if df is None:
            return None
        for col in ("ann_date", "float_date"):
            if col in df.columns:
                df[col] = normalize_series_to_yyyymmdd(df[col])
        return df

    # ── block_trade：日分区 ──────────────────────────────────

    def load_block_trade(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """加载大宗交易数据（按 trade_date 日分区）。

        Args:
            start_date: 开始日期 YYYYMMDD（可选）
            end_date: 结束日期 YYYYMMDD（可选）

        Returns:
            大宗交易 DataFrame（trade_date, ts_code, price, vol, amount 等）
        """
        df = (
            self.storage.load_raw_by_date_range("block_trade", start_date, end_date)
            if start_date and end_date
            else self.storage.load_raw("block_trade")
        )
        if df is None:
            return None
        if "trade_date" in df.columns:
            df["trade_date"] = normalize_series_to_yyyymmdd(df["trade_date"])
        return df


def load_report_versions(root: Path, family: str, fields: list[str]) -> pd.DataFrame:
    """合并结构化财报原始分区，同日修订由上层按公告版本选择。"""
    paths = sorted((root / "raw" / family).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"缺结构化报表原件 {root / 'raw' / family}")
    return pd.concat([pd.read_parquet(path, columns=fields) for path in paths], ignore_index=True)


_ReportState = TypeVar("_ReportState")


def _complete_observed_cashflow(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """仅在观察日之后补齐供应商同版空字段。相异的非空值仍由修订规则隔离。"""
    rows = pd.concat(parts, ignore_index=True)
    keys = [
        "ts_code", "end_date", "ann_date", "f_ann_date", "report_type", "comp_type", "update_flag"
    ]
    if not set(keys).issubset(rows):
        return rows
    first_observed = len(parts[0])
    for field in ("free_cashflow", "net_profit"):
        if field not in rows:
            continue
        seen = rows.iloc[first_observed:].dropna(subset=[field])
        if seen.empty:
            continue
        unique = seen.groupby(keys, dropna=False)[field].agg(["first", "nunique"])
        fills = unique.loc[unique["nunique"].eq(1), "first"]
        missing = rows[field].isna()
        index = pd.MultiIndex.from_frame(rows.loc[missing, keys])
        rows.loc[missing, field] = fills.reindex(index).to_numpy()
    return rows


def report_state_by_observation(
    root: Path, family: str, fields: list[str], prepare: Callable[[pd.DataFrame], _ReportState]
) -> Callable[[str], _ReportState]:
    """首次见证的旧版仅进入观察日之后的信号。官方披露日期继续参与报告期与年龄计算。"""
    folder = root / "raw" / family / "observed_revisions"
    days = sorted(p.name for p in folder.glob("[0-9]" * 8) if p.is_dir())

    @lru_cache(maxsize=1)
    def snapshot(count: int) -> _ReportState:
        parts = [load_report_versions(root, family, fields)]
        for observed in days[:count]:
            for path in sorted((folder / observed).glob("*.parquet")):
                parts.append(pd.read_parquet(path, columns=fields))
        if len(parts) == 1:
            return prepare(parts[0])
        # 同一个供应商版本可以在多次复查中出现；同批相异版本仍交给原修订规则。
        rows = (
            _complete_observed_cashflow(parts)
            if family == "cashflow"
            else pd.concat(parts, ignore_index=True)
        )
        return prepare(rows.drop_duplicates(ignore_index=True))

    def at(day: str) -> _ReportState:
        return snapshot(bisect_left(days, day))

    return at
