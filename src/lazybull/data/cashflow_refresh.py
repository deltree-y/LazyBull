"""纸面日更的自由现金流缺口复查，沿用旧期版本的首次观察时钟。"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests
from loguru import logger

from .structured_sync import _save_observed_rows
from .tushare_client import CASHFLOW_DEFAULT_FIELDS, TushareClient

FCF_COLUMNS = ("zscore_fcf_yield", "zscore_fcf_yield_sz")
logger = logger.bind(module="cashflow_refresh")


def _empty_fcf(path: Path) -> bool:
    fields = set(pq.read_schema(path).names).intersection(FCF_COLUMNS)
    return bool(fields) and pd.read_parquet(path, columns=sorted(fields)).isna().all().any()


def _observation_day() -> str:
    return pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y%m%d")


def _needs_probe(root: Path, day: str, industry: dict) -> bool:
    ref = industry.get("base_feature_ref")
    candidates = [
        root / "features" / area / f"{day}.parquet" for area in ("a20_base", "cs_infer", "cs_train")
    ]
    if ref:
        candidates = [root / ref["path"]]
    if any(_empty_fcf(p) for p in candidates if p.is_file()):
        return True
    # 合资格行域可能全空，即使完整截面尚有少量有效值。损坏的派生缓存交给装配层重算。
    cached = root / "features/a20_inputs" / f"{day}.parquet"
    try:
        return cached.is_file() and _empty_fcf(cached)
    except (OSError, ValueError) as exc:
        logger.warning("无法核验 {} 缓存的 FCF 覆盖，主动复查 {}", day, type(exc).__name__)
        return True


def _periods(folder: Path, day: str) -> list[Path]:
    """按已披露的报告期找 TTM 三项，排除只有未来公告的分区。"""
    files = sorted(folder.glob("????-??-??.parquet"), reverse=True)
    for path in files:
        period = path.stem.replace("-", "")
        if period >= day:
            continue
        dates = pd.read_parquet(path, columns=["ann_date", "f_ann_date"])
        if not dates.f_ann_date.fillna(dates.ann_date).lt(day).any():
            continue
        if period.endswith("1231"):
            return [path]
        year = int(period[:4]) - 1
        previous = [folder / f"{year}{path.name[4:]}", folder / f"{year}-12-31.parquet"]
        return [path, *(p for p in previous if p.is_file())]
    return []


def _probe(path: Path, client: TushareClient) -> int:
    period = path.stem.replace("-", "")
    schema = pq.read_schema(path)
    fields = list(dict.fromkeys([*schema.names, *CASHFLOW_DEFAULT_FIELDS.split(",")]))
    frame = client._query_with_pagination(
        "cashflow_vip", fields=fields, page_limit=3000, period=period
    )
    observed = _observation_day()
    correct_period = frame.end_date.eq(period).fillna(False).all() if not frame.empty else False
    if not correct_period or frame.ts_code.isna().any():
        raise ValueError(f"现金流 {period} 返回空表或证券、报告期错误")
    release = frame.f_ann_date.fillna(frame.ann_date)
    if not release.str.fullmatch("[0-9]{8}").fillna(False).all():
        raise ValueError(f"现金流 {period} 缺少有效披露日期")
    known = pd.read_parquet(path, columns=["ts_code", "ann_date", "f_ann_date"])
    expected = known.loc[known.f_ann_date.fillna(known.ann_date).le(observed), "ts_code"]
    if not set(expected).issubset(frame.ts_code):
        raise ValueError(f"现金流 {period} 复查未覆盖已有证券")
    valid = frame.loc[release.le(observed) & frame.free_cashflow.notna()]
    if valid.empty:
        return 0
    if "free_cashflow" not in schema.names:
        raise ValueError(f"现金流 {period} 原件缺少 free_cashflow 字段")
    return _save_observed_rows(path, valid[schema.names], observed, schema)


def refresh_empty_cashflow(
    root: Path, day: str, client: TushareClient | None, industry: dict
) -> None:
    """已有回执或日更水位领先时也复查。锁由 ensure_value_day 持有。"""
    if not _needs_probe(root, day, industry):
        return
    for path in _periods(root / "raw/cashflow", day):
        try:
            if client is None:
                client = TushareClient(official_https=True)
            added = _probe(path, client)
        except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "FCF 补录复查失败 {} {}（{}），沿用已核验数据，下次重试",
                day,
                path.stem,
                type(exc).__name__,
            )
            return
        logger.info(
            "FCF 补录复查 {} 报告期 {}，新增观察 {} 行，观察日后可用", day, path.stem, added
        )
