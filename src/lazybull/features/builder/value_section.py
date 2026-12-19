"""A2.0 训练、回测和纸面共享的信号日输入，先计算完整截面，再按用途选行。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from loguru import logger

from src.lazybull.factors.cyq_perf import CYQ_PERF_COLS
from src.lazybull.v2.common.freshness import EVENT_FRESHNESS_TO_VALUE_COLUMNS

from ...data.market_history import MarketSources, day_path, market_calendar
from ...data.prelabel_history import historical_rows
from ...data.sw_views import anchored_feature, check_frozen_features, native_view
from ...factors.fundamental import FinancialSources
from ...universe.base import IndustryUniverse
from ..neutralization import project_finance
from ..runtime_disclosures import build_disclosures
from .market_section import COLUMNS, market_day, market_features


def _read_fields(path: Path, day: str, columns: Sequence[str]) -> pd.DataFrame:
    fields = set(pq.read_schema(path).names)
    selected = [col for col in columns if col in fields]
    frame = pd.read_parquet(path, columns=["trade_date", "ts_code", *selected])
    if not frame.trade_date.eq(day).all():
        raise ValueError(f"A2.0 基础输入分区日期错误 {path}")
    if frame.ts_code.duplicated().any():
        raise ValueError(f"A2.0 基础输入分区证券键重复 {path}")
    return frame.drop(columns="trade_date").set_index("ts_code")


def _raw_fields(root: Path, day: str, columns: Sequence[str]) -> pd.DataFrame:
    from ...v2.store.panel_builder import build_value_base

    return _read_fields(build_value_base(root, day), day, columns)


def _supplement(
    root: Path, day: str, train: Path, base: pd.DataFrame, missing: pd.Index
) -> pd.DataFrame:
    restored = historical_rows(root, day, train, missing, base.columns.tolist())
    if restored is not None:
        return restored
    extra = _raw_fields(root, day, base.columns.tolist())
    common = base.index.intersection(extra.index)
    left = base.loc[common]
    right = extra.reindex(index=common, columns=left.columns)
    same = left.eq(right) | (left.isna() & right.isna())
    verified = same.all() & left.notna().any()
    logger.debug(
        "{} 原件重算补齐 {} 个历史缺席证券，可逐值核对 {}/{} 个基础列，"
        "其余列待同日市场、财务和公告因子装配或保留缺失",
        day, len(missing), int(verified.sum()), len(verified),
    )
    return extra.reindex(index=missing, columns=verified.index[verified])


def _baseline_fields(
    root: Path, day: str, quote: pd.DataFrame, columns: Sequence[str]
) -> pd.DataFrame:
    """沿原模型读取未修改列；缺行先取已核验的母表，或用同日原件按原配方重算。"""
    train = root / "features/cs_train" / f"{day}.parquet"
    infer = root / "features/cs_infer" / f"{day}.parquet"
    paths = [path for path in (train, infer) if path.is_file()]
    if paths and (view := native_view(root, day)) is not None and view.changed:
        anchor = anchored_feature(root, day)
        if check_frozen_features(root, view, allow_infer=anchor is not None):
            paths = [anchor if path == infer else path for path in paths]
    blocks = [_read_fields(path, day, columns) for path in paths]
    if not blocks:
        blocks.append(_raw_fields(root, day, columns))
    elif paths == [train]:
        missing = quote.index.difference(blocks[0].index, sort=False)
        if len(missing):
            blocks.append(_supplement(root, day, train, blocks[0], missing))
    combined = pd.concat(blocks)
    base = combined.loc[~combined.index.duplicated(keep="first")].reindex(quote.index)
    if len(blocks) == 2:
        # 已冻结的训练行（含其真实空值）逐列优先；推理独有列可用于同股。
        unique = blocks[1].columns.difference(blocks[0].columns, sort=False)
        base[unique] = blocks[1][unique].reindex(quote.index)
    absent_chip = set(columns).intersection(CYQ_PERF_COLS).difference(base)
    if absent_chip:
        first = min((root / "raw/cyq_perf").glob("????-??-??.parquet"), default=None)
        if first and day < first.stem.replace("-", ""):
            # 原早期训练分区先于筹码原件覆盖；各折按实际成熟样本筛选这些候选列。
            base[list(sorted(absent_chip))] = float("nan")
    return base


def _replace_fields(frame: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    """原中间表存储精度属于模型输入契约，替换值按原列精度写入。"""
    aligned = updates.reindex(frame.index)
    dtypes = {
        c: frame[c].dtype for c in aligned if c in frame and pd.api.types.is_float_dtype(frame[c])
    }
    return pd.concat(
        [frame.drop(columns=aligned.columns, errors="ignore"), aligned.astype(dtypes)], axis=1
    )


class ValueSectionMixin:
    """单次训练或回放共享日历与时点来源；按开市日顺序调用可持续推进 MACD。"""

    def _bind_value_sources(self, data_root: str | Path) -> None:
        root = Path(data_root)
        self._value_calendar = market_calendar(root)
        self._prices = MarketSources(root, self._value_calendar)
        clock = pd.DatetimeIndex(pd.to_datetime(self._value_calendar, format="%Y%m%d"))
        self._industry = IndustryUniverse(root, clock)
        self._finance = FinancialSources(root, clock)
        self._value_root = root

    def build_value_inputs(
        self, data_root: Path | str, day: str, columns: Sequence[str], *,
        include_ineligible: bool = False,
    ) -> pd.DataFrame:
        """返回未衰减日截面；训练用完整行域，交易端显式取 eligible。"""
        root = Path(data_root)
        day = pd.Timestamp(day).strftime("%Y%m%d")
        if not day_path(root, "clean/daily", day).is_file():
            raise FileNotFoundError(f"缺 {day} 清洗行情分区 {root / 'clean/daily'}")
        if getattr(self, "_value_root", None) != root or day not in self._prices.positions:
            self._bind_value_sources(root)
        if day not in self._prices.positions:
            raise ValueError(f"A2.0 非 SSE 开市日 {day}")
        wanted = list(dict.fromkeys(columns))
        if any(
            c in {"trade_date", "ts_code", "_label", "_weight"} or c.startswith("y_")
            for c in wanted
        ):
            raise ValueError("A2.0 模型列清单包含行键、训练权重或未来标签")
        ages = [
            age
            for age, values in EVENT_FRESHNESS_TO_VALUE_COLUMNS.items()
            if set(wanted).intersection(values)
        ]
        fields = list(dict.fromkeys([*wanted, *ages]))
        quote = self._prices.day(
            "clean/daily",
            day,
            [
                "is_st",
                "is_suspended",
                "tradable",
                "is_limit_up",
                "is_limit_down",
                "list_days",
                "close",
                "open",
                "close_adj",
                "open_adj",
            ],
        ).set_index("ts_code")
        base = _baseline_fields(self._value_root, day, quote, fields)
        market = market_day(day, self._prices.macd(day), self._prices).reindex(quote.index)
        groups = self._industry.groups(day, quote.index)
        gates = self._industry.eligibility(day, quote, market, groups)
        representations = market_features(market, groups)
        raw_finance = self._finance.raw_at(day, quote.index, market.total_mv)
        financial = project_finance(raw_finance, quote, market.total_mv, groups)
        frame = _replace_fields(base, representations[COLUMNS])
        frame = _replace_fields(frame, financial)
        frame = _replace_fields(frame, quote)
        frame = _replace_fields(frame, groups[["sw_industry_code", "sw_l1_code"]])
        frame = _replace_fields(frame, gates)

        disclosures = build_disclosures(root, day, frame, self._value_calendar)
        frame = _replace_fields(frame, disclosures)
        missing = set(fields).difference(frame)
        if missing:
            raise ValueError(f"A2.0 {day} 缺少必需输入列 {sorted(missing)}")
        selected = frame if include_ineligible else frame.loc[frame.eligible]
        return selected.copy().reset_index()
