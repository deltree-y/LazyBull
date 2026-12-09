"""按成熟日提供价值袖的分区与训练矩阵，供既有 V2Trainer 和折外评估读取。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.lazybull.v2.common.freshness import (
    EVENT_FRESHNESS_TO_VALUE_COLUMNS,
    apply_event_freshness_decay,
)
from src.lazybull.v2.common.model_registry import model_file_digest as sha256
from src.lazybull.v2.common.model_schema import (
    SELECTION_FILTER_COLUMNS,
    summarize_daily_missing_rates,
)
from src.lazybull.v2.train.core.labels import transform_labels_cs_zscore
from src.lazybull.v2.train.core.split import split_val_for_selection_protocol_by_date
from src.lazybull.v2.train.data_adapter import AdapterWatermarks, PreparedWindow, TrainingFrame

KEYS = ["trade_date", "ts_code"]
LABEL = "neu_y_ret_20"


def quote_path(data_root: Path, day: str) -> Path:
    return data_root / "clean/daily" / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"


def read_endpoint(data_root: Path, day: str, field: str) -> pd.Series:
    frame = pd.read_parquet(quote_path(data_root, day), columns=["trade_date", "ts_code", field])
    if frame.empty or not frame.trade_date.eq(day).all():
        raise ValueError(f"{day} 的 {field} 复权行情为空或日期不符")
    if frame.ts_code.duplicated().any():
        raise ValueError(f"{day} 的 {field} 复权行情证券重复")
    return frame.set_index("ts_code")[field]


def training_day(
    frame: pd.DataFrame,
    close_at_entry: pd.Series,
    open_at_exit: pd.Series,
    columns: list[str],
    neutralize: Callable,
) -> pd.DataFrame:
    """T+1 收盘买到 T+21 开盘卖；在信号日全市场去均值，再筛选训练域。"""
    if frame.ts_code.duplicated().any():
        raise ValueError("训练母表证券重复")
    mother = frame.set_index("ts_code")
    entry = close_at_entry.reindex(mother.index)
    exit_price = open_at_exit.reindex(mother.index)
    valid = np.isfinite(entry) & np.isfinite(exit_price) & entry.gt(1e-6)
    targets = mother[["tradable", "sw_industry_code", "sw_l1_code"]].copy()
    targets["raw_return"] = (exit_price / entry.where(valid) - 1).where(valid)
    targets = neutralize(
        targets, ["raw_return"], "sw_industry_code", "sw_l1_code", "__missing_l1__"
    )
    permitted = mother.market.eq("主板") & mother.tradable.eq(1) & valid
    permitted &= mother[["is_st", "is_suspended", "is_limit_up"]].eq(0).all(axis=1)
    rows = mother.loc[permitted].copy()
    rows[LABEL] = targets.loc[rows.index, "neu_raw_return"]
    if rows.empty or not np.isfinite(rows[LABEL]).all():
        raise ValueError(f"{frame.trade_date.iat[0]} 主板训练样本为空或行业标签异常")
    ages = [
        k for k, values in EVENT_FRESHNESS_TO_VALUE_COLUMNS.items() if set(values) & set(columns)
    ]
    missing = set(ages) - set(rows)
    if missing:
        raise ValueError(f"{frame.trade_date.iat[0]} 缺事件衰减天数 {sorted(missing)}")

    # 保留门禁基线所用的三个选股过滤列；价格、行业字符串和资格标记不进入模型。
    selected = list(
        dict.fromkeys([*KEYS, *columns, *ages, LABEL, "total_mv", "amount_ma20", "sw_l1_code"])
    )
    return rows.reset_index()[selected].reset_index(drop=True)


class ColumnQualityAccumulator:
    def __init__(self, candidates: list[str]) -> None:
        self.columns = candidates
        self.tracked = list(dict.fromkeys([*candidates, *SELECTION_FILTER_COLUMNS]))
        self.rates: dict[str, list[float]] = {col: [] for col in self.tracked}
        self.counts = pd.Series(0, index=candidates, dtype="int64")
        self.low = np.full(len(candidates), np.nan)
        self.high = self.low.copy()
        self.rows: dict[str, int] = {}

    def observe(self, day: str, data: pd.DataFrame) -> None:
        if day in self.rows or data.empty:
            raise ValueError(f"{day} 训练门重复或行数为空")
        values = data[self.columns]
        missing = data[self.tracked].isna().sum()
        self.counts += missing[self.columns]
        self.low = np.fmin(self.low, values.min().to_numpy(dtype=float))
        self.high = np.fmax(self.high, values.max().to_numpy(dtype=float))
        self.rows[day] = len(data)
        for col, rate in (missing / len(data)).items():
            self.rates[col].append(float(rate))

    def selected(self, limit: float) -> list[str]:
        """与 v2 _apply_feature_quality_gates 同口径，数值列 min=max 等价于唯一有效值。"""
        missing = self.counts / sum(self.rows.values())
        reject = set(missing.index[(missing > limit) | missing.eq(1)])
        reject.update(col for col, single in zip(self.columns, self.low == self.high) if single)
        linked = {
            c[:-3] if c.endswith("_sz") else c + "_sz" for c in reject if c.startswith("zscore_")
        }
        keep = [c for c in self.columns if c not in reject | linked]
        if not keep:
            raise ValueError("A2.0 训练质量门剔除了所有候选列")
        return keep

    def stats(self, columns: list[str]) -> dict:
        n = sum(self.rows.values())
        basis = {
            "coverage_n_samples": n,
            "n_samples_after_filter": n,
            "n_dropped_label_nan": 0,
            "actual_data_end": max(self.rows),
            "n_trade_days": len(self.rows),
            "frame": "train_daily_rate_distribution_pre_split",
            "denominator": "label_available_rows",
            "row_domain": "train_filtered_main_board",
            "rate_scope": "per_trade_date_cross_section",
        }
        relevant = dict.fromkeys([*columns, *SELECTION_FILTER_COLUMNS])
        return {
            "feature_missing_rate_distribution": summarize_daily_missing_rates(
                {c: self.rates[c] for c in relevant}
            ),
            "feature_missing_rate_stat_basis": basis,
        }


class ValueTrainingFrames:
    """单次新批次独占自己的目录。缓存同日完整母表，训练与推理共用未经衰减的源。"""

    def __init__(
        self,
        data_root: Path,
        cache: Path,
        calendar: Sequence[str],
        columns: Sequence[str],
        build: Callable[..., pd.DataFrame],
        neutralize: Callable,
        *,
        version: str = "A2.0",
        industry_clock: str = "maintenance",
        macd_start: str = "20050104",
    ) -> None:
        self.data_root = data_root
        self.cache = cache
        self.calendar = tuple(calendar)
        self.indices = {day: i for i, day in enumerate(calendar)}
        self.columns = list(columns)
        self.build = build
        self.neutralize = neutralize
        self.version = version
        self.industry_clock = industry_clock
        self.macd_start = macd_start
        self.sources: dict[str, str] = {}
        self.training: dict[str, str] = {}
        for name in ("features", "supervised"):
            (cache / name).mkdir(parents=True, exist_ok=True)
        for name, pins in (("features", self.sources), ("supervised", self.training)):
            for receipt in (cache / name).glob("*.sha256"):
                pins[receipt.stem] = receipt.read_text(encoding="ascii").strip()

    def _write(self, kind: str, day: str, frame: pd.DataFrame, pins: dict[str, str]) -> None:
        path = self.cache / kind / f"{day}.parquet"
        tmp = path.with_suffix(".partial")
        frame.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(path)
        pins[day] = sha256(path)
        tmp.write_text(pins[day], encoding="ascii")
        tmp.replace(path.with_suffix(".sha256"))

    def _read(self, kind: str, day: str, pins: dict[str, str]) -> pd.DataFrame:
        path = self.cache / kind / f"{day}.parquet"
        if sha256(path) != pins[day]:
            raise ValueError(f"{kind} {day} 的批内冻结分区已变化 {path}")
        return pd.read_parquet(path)

    def mother(self, day: str) -> pd.DataFrame:
        if day in self.sources:
            return self._read("features", day, self.sources)
        frame = self.build(day, self.columns, include_ineligible=True)
        if frame.empty or not frame.trade_date.eq(day).all() or frame.ts_code.duplicated().any():
            raise ValueError(f"{day} 完整母表为空、日期不符或股票重复")
        self._write("features", day, frame, self.sources)
        return frame

    def supervised(self, day: str, cutoff: str) -> pd.DataFrame:
        i = self.indices[day]
        maturity = self.calendar[i + 21]
        if maturity > cutoff:
            raise ValueError(f"{day} 标签 {maturity} 晚于模型截止 {cutoff}")
        if day in self.training:
            return self._read("supervised", day, self.training)
        entry = read_endpoint(self.data_root, self.calendar[i + 1], "close_adj")
        exit_price = read_endpoint(self.data_root, maturity, "open_adj")
        rows = training_day(self.mother(day), entry, exit_price, self.columns, self.neutralize)
        self._write("supervised", day, rows, self.training)
        return rows

    def eligible(self, day: str) -> pd.DataFrame:
        """复用同批训练/评估读取过的母表，输出当日交易域。"""
        frame = self.mother(day)
        return frame.loc[frame.eligible]

    def matrix(
        self, days: tuple[str, ...], columns: list[str], counts: dict[str, int]
    ) -> pd.DataFrame:
        """预分配实际送入 XGBoost 的 float32 矩阵，逐日核验并填入原行序。"""
        size = sum(counts[d] for d in days)
        array = np.empty((size, len(columns)), dtype=np.float32)
        keys = []
        offset = 0
        for day in days:
            table = self._read("supervised", day, self.training)
            end = offset + len(table)
            table, _ = apply_event_freshness_decay(table, self._ages(), 120.0)
            array[offset:end] = table[columns].to_numpy(dtype=np.float32)
            keys.append(table[KEYS + [LABEL]])
            offset = end
        return pd.concat(
            [pd.concat(keys, ignore_index=True), pd.DataFrame(array, columns=columns)], axis=1
        )

    def _ages(self) -> list[str]:
        return [
            age
            for age, values in EVENT_FRESHNESS_TO_VALUE_COLUMNS.items()
            if set(values).intersection(self.columns)
        ]

    def consumed_files(self) -> list[dict]:
        """向 WF 数据态交付逐日母表和成熟监督分区，运行结束统一复核。"""
        files = []
        for kind, pins in (("features", self.sources), ("supervised", self.training)):
            for day, digest in pins.items():
                path = self.cache / kind / f"{day}.parquet"
                files.append(
                    {
                        "path": path.relative_to(self.data_root).as_posix(),
                        "sha256": digest,
                        "size": path.stat().st_size,
                    }
                )
        return files

    def prepared(
        self,
        start: str,
        train_end: str,
        val_start: str,
        end: str,
        missing_limit: float,
    ) -> PreparedWindow:
        """日期缝由编排器确定；从原自然收益分别构成拟合、早停和未见校准。"""
        days = tuple(d for d in self.calendar if start <= d <= end)
        valid = pd.DataFrame({"trade_date": [d for d in days if d >= val_start]})
        es_days, cal_days, _, stats = split_val_for_selection_protocol_by_date(valid, 21)
        if es_days.empty or cal_days.empty:
            raise ValueError(f"{start}~{end} 没有独立早停或校准段")
        fit_days = tuple(d for d in days if d <= train_end)
        es_dates, cal_dates = tuple(es_days.trade_date), tuple(cal_days.trade_date)
        gate = ColumnQualityAccumulator(self.columns)
        for day in days[: days.index(cal_dates[-1]) + 1]:
            rows = self.supervised(day, end)
            decayed, _ = apply_event_freshness_decay(rows, self._ages(), 120.0)
            gate.observe(day, decayed)
        columns = gate.selected(missing_limit)
        fit = self.matrix(fit_days, columns, gate.rows)
        es = self.matrix(es_dates, columns, gate.rows)
        cal = self.matrix(cal_dates, columns, gate.rows)
        fit_keys = transform_labels_cs_zscore(fit[KEYS + [LABEL]], LABEL, 0.01)
        es_keys = transform_labels_cs_zscore(es[KEYS + [LABEL]], LABEL, 0.01)
        stats.update(
            gate.stats(columns),
            train_end_date=fit_days[-1],
            val_start_date=es_dates[0],
            val_end_date=es_dates[-1],
            val_es_samples=len(es),
            val_calib_samples=len(cal),
            samples_after_filter=sum(gate.rows.values()),
            last_label_maturity=self.calendar[self.indices[cal_dates[-1]] + 21],
        )
        return PreparedWindow(
            (
                fit[columns],
                fit_keys[LABEL].astype("float32"),
                es[columns],
                es_keys[LABEL].astype("float32"),
                columns,
                fit_keys,
                es_keys,
                stats,
                cal,
                len(gate.rows),
                sum(gate.rows.values()),
                LABEL,
            )
        )

    def evaluation(self, start: str, end: str) -> TrainingFrame:
        """折外评估可读截止前已成熟的标签，末 21 日仍参加真实账户交易。"""
        days = [d for d in self.calendar[:-21] if start <= d <= end]
        frames = [self.supervised(d, self.calendar[-1]) for d in days]
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[*KEYS, LABEL])
        return TrainingFrame(
            table,
            len(days),
            "value",
            LABEL,
            tuple(self.columns),
            AdapterWatermarks(self.calendar[-1], {}, {}, None),
            (),
            None,
            None,
        )
