"""A2.6 新增 6 列隔夜与日内收益分解特征的母截面构建与校验。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

from scripts.v2_p7.a26_common import (
    ADDED_COLUMNS,
    BASE,
    FEATURE_END,
    FEATURE_START,
    NEW_RAW,
    NEW_SZ,
    NEW_Z,
    OUT,
    ROOT,
    WORK,
    check_pin,
    enter_methods,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a_v2_step0_r3_inputs import parquet_atomic
from src.lazybull.factors.hierarchical_industry_neutralization import hierarchical_zscore
from src.lazybull.features.neutralization import apply_size_neutralization

enter_methods()
from industry import IndustrySources  # noqa: E402

KEYS = ["trade_date", "ts_code"]


def clean_partition(dataset: str, day: str) -> Path:
    """按 YYYY-MM-DD.parquet 规范解析 clean 层分区路径。"""
    return ROOT / "data/clean" / dataset / f"{day[:4]}-{day[4:6]}-{day[6:8]}.parquet"


def load_open_dates(start: str, end: str) -> list[str]:
    """从 clean/trade_cal 读取沪深开市日严格升序序列。"""
    cal = pd.read_parquet(ROOT / "data/clean/trade_cal.parquet")
    opened = cal.loc[cal["is_open"].astype(int).eq(1), "cal_date"].astype(str)
    dates = sorted(opened.unique())
    return [d for d in dates if start <= d <= end]


def compute_daily_decomp(
    open_adj: pd.DataFrame,
    close_adj: pd.DataFrame,
    is_suspended: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按严格相邻开市日计算单日隔夜收益与日内收益，停牌或缺失严格置 NaN。"""
    prev_close = close_adj.shift(1)
    valid = (
        is_suspended.eq(0)
        & open_adj.gt(0)
        & close_adj.gt(0)
        & prev_close.gt(0)
    )
    r_ov = (open_adj / prev_close - 1.0).where(valid)
    r_intra = (close_adj / open_adj - 1.0).where(valid)
    return r_ov, r_intra


def compute_rolling_raw(
    r_ov: pd.DataFrame, r_intra: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """按 10/20 个开市日窗口合成 3 个基础微观结构量（仅含当日及之前）。"""
    log_ov = np.log1p(r_ov)
    log_intra = np.log1p(r_intra)
    ov_20 = np.expm1(log_ov.rolling(20, min_periods=16).sum())
    intra_20 = np.expm1(log_intra.rolling(20, min_periods=16).sum())
    intra_10 = np.expm1(log_intra.rolling(10, min_periods=8).sum())
    intra_minus_ov_20 = intra_20 - ov_20
    return {
        "intra_minus_ov_20": intra_minus_ov_20,
        "intra_ret_10": intra_10,
        "ov_ret_20": ov_20,
    }


def standardize_mother_section(
    raw_day: pd.DataFrame,
    daily_day: pd.DataFrame,
    basic_day: pd.DataFrame,
    industry_day: pd.DataFrame,
) -> pd.DataFrame:
    """在当日完整母截面上执行行业分层 Z-Score 与市值分组中性化，返回 6 列。"""
    index = daily_day.index
    section = pd.DataFrame(index=index)
    section["tradable"] = daily_day["tradable"].to_numpy()
    total_mv = basic_day["total_mv"].reindex(index)
    section["log_total_mv"] = np.log1p(total_mv.where(total_mv.ge(0)))
    for col in NEW_RAW:
        section[col] = raw_day[col].reindex(index)
    ind = industry_day[["sw_industry_code", "sw_l1_code"]].reindex(index)
    section["sw_industry_code"] = ind["sw_industry_code"]
    section["sw_l1_code"] = ind["sw_l1_code"]
    keys = ("sw_industry_code", "sw_l1_code", "__no_upper_level__")
    z = hierarchical_zscore(section, NEW_RAW, *keys)
    sz = apply_size_neutralization(z[["tradable", "log_total_mv", *NEW_Z]]).reindex(columns=NEW_SZ)
    out = z[NEW_Z].join(sz, validate="one_to_one")[ADDED_COLUMNS].astype("float64")
    arr = out.to_numpy(dtype=float)
    if np.isinf(arr).any():
        raise ValueError("母截面标准化后出现无穷值")
    return out


def _collect_daily_panels(days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取全部开市日 clean/daily 的 open_adj、close_adj、is_suspended 宽表。"""
    opens, closes, susps = {}, {}, {}
    cols = ["ts_code", "open_adj", "close_adj", "is_suspended"]
    for day in days:
        p = clean_partition("daily", day)
        df = pd.read_parquet(p, columns=cols).set_index("ts_code")
        assert df.index.is_unique
        opens[day] = df["open_adj"].astype("float64")
        closes[day] = df["close_adj"].astype("float64")
        susps[day] = df["is_suspended"].astype("int8")
    open_df = pd.DataFrame(opens).T.sort_index()
    close_df = pd.DataFrame(closes).T.sort_index()
    susp_df = pd.DataFrame(susps).T.sort_index()
    return open_df, close_df, susp_df


def _verify_industry_hashes(industry: IndustrySources) -> None:
    expected = read_json(BASE / "history_sources.json")["industry"]
    if industry.hashes != expected:
        raise ValueError(f"行业源文件指纹与 A2.0 不一致: {industry.hashes} != {expected}")


def _year_complete(year: str, year_days: list[str]) -> dict | None:
    folder = WORK / "added_features"
    rec_path = folder / f"{year}.json"
    pq_path = folder / f"{year}.parquet"
    if not rec_path.is_file() or not pq_path.is_file():
        return None
    rec = read_json(rec_path)
    if rec.get("days") != year_days or rec.get("columns") != ADDED_COLUMNS:
        return None
    check_pin(pq_path, rec["sha256"])
    return rec


def _build_year_shard(
    year: str,
    year_days: list[str],
    raw_panels: dict[str, pd.DataFrame],
    industry: IndustrySources,
) -> dict:
    parts = []
    for day in year_days:
        daily = pd.read_parquet(
            clean_partition("daily", day), columns=["ts_code", "tradable"]
        ).set_index("ts_code")
        assert daily.index.is_unique
        basic_p = clean_partition("daily_basic", day)
        if basic_p.is_file():
            basic = pd.read_parquet(basic_p, columns=["ts_code", "total_mv"]).set_index("ts_code")
            assert basic.index.is_unique
        else:
            basic = pd.DataFrame({"total_mv": np.nan}, index=daily.index)
        raw_day = pd.DataFrame(
            {col: raw_panels[col].loc[day] for col in NEW_RAW}
        )
        ind_day = industry.at(day, daily.index, "maintenance")
        std_day = standardize_mother_section(raw_day, daily, basic, ind_day)
        std_day.insert(0, "ts_code", std_day.index.astype(str))
        std_day.insert(0, "trade_date", day)
        parts.append(std_day.reset_index(drop=True))
    year_df = pd.concat(parts, ignore_index=True)
    year_df = year_df[[*KEYS, *ADDED_COLUMNS]]
    pq_path = WORK / "added_features" / f"{year}.parquet"
    pq_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_atomic(year_df, pq_path)
    rec = {
        "year": year,
        "days": year_days,
        "rows": int(len(year_df)),
        "columns": list(ADDED_COLUMNS),
        "non_null": {c: int(year_df[c].notna().sum()) for c in ADDED_COLUMNS},
        "sha256": sha(pq_path),
    }
    save(pq_path.with_suffix(".json"), rec)
    print(f"新增 6 列年份 {year} 完成：{len(year_days)} 日 / {len(year_df)} 行", flush=True)
    return rec


def build_added_features() -> dict:
    """构建全历史（2012-09-01 至 2026-10-30）新增 6 列特征，支持按年断点续传。"""
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_var] = "1"
    logger.remove()
    freeze()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    days = load_open_dates(FEATURE_START, FEATURE_END)
    by_year: dict[str, list[str]] = {}
    for d in days:
        by_year.setdefault(d[:4], []).append(d)

    pending_years = [y for y, ds in by_year.items() if _year_complete(y, ds) is None]
    receipts: dict[str, dict] = {}
    if pending_years:
        industry = IndustrySources()
        _verify_industry_hashes(industry)
        print(f"读取 {len(days)} 个开市日行情并计算隔夜/日内滚动分解...", flush=True)
        open_df, close_df, susp_df = _collect_daily_panels(days)
        r_ov, r_intra = compute_daily_decomp(open_df, close_df, susp_df)
        raw_panels = compute_rolling_raw(r_ov, r_intra)
        for year, year_days in by_year.items():
            done = _year_complete(year, year_days)
            if done is not None:
                receipts[year] = done
            else:
                receipts[year] = _build_year_shard(year, year_days, raw_panels, industry)
    else:
        for year, year_days in by_year.items():
            done = _year_complete(year, year_days)
            assert done is not None
            receipts[year] = done

    summary = {
        "freeze": sha(OUT / "freeze.json"),
        "start": FEATURE_START,
        "end": FEATURE_END,
        "days": len(days),
        "columns": list(ADDED_COLUMNS),
        "years": {y: {"rows": r["rows"], "sha256": r["sha256"]} for y, r in receipts.items()},
    }
    save(OUT / "added_features.json", summary)
    print(f"全历史新增 6 列构建完成，共 {len(days)} 个交易日", flush=True)
    return summary


class AddedFeatureStore:
    """按年缓存并验签的新增 6 列特征读取器。"""

    def __init__(self) -> None:
        self.meta = read_json(OUT / "added_features.json")
        self._year_cache: dict[str, pd.DataFrame] = {}
        self._day_cache: dict[str, pd.DataFrame] = {}

    def _load_year(self, year: str) -> pd.DataFrame:
        if year not in self._year_cache:
            path = WORK / "added_features" / f"{year}.parquet"
            check_pin(path, self.meta["years"][year]["sha256"])
            self._year_cache[year] = pd.read_parquet(path)
        return self._year_cache[year]

    def for_dates(self, dates: list[str]) -> pd.DataFrame:
        """返回指定日期集合的 (trade_date, ts_code, *ADDED_COLUMNS) 表。"""
        years = sorted({str(d)[:4] for d in dates})
        date_set = set(str(d) for d in dates)
        parts = []
        for year in years:
            df = self._load_year(year)
            parts.append(df.loc[df["trade_date"].isin(date_set)])
        return pd.concat(parts, ignore_index=True)

    def for_day(self, day: str) -> pd.DataFrame:
        """返回单日以 ts_code 为索引的 6 列特征表。"""
        if day not in self._day_cache:
            df = self._load_year(day[:4])
            sub = df.loc[df["trade_date"].eq(day), ["ts_code", *ADDED_COLUMNS]]
            idx_df = sub.set_index("ts_code")
            assert idx_df.index.is_unique
            self._day_cache[day] = idx_df
        return self._day_cache[day]


if __name__ == "__main__":
    build_added_features()
