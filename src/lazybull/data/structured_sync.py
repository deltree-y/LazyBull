"""A2.0 日更用正式结构化资料，按原字段分页，公告原版本追加保存。"""

from hashlib import file_digest
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

from src.lazybull.data.sw_industry_pit import build_code_table, fetch_history_raw

from .fund_market_sync import etf_partition_identities, sync_etf_market  # noqa: F401
from .market_history import align_adjusted_prices, day_path

MACD_FAMILIES = ("daily", "adj_factor")
MARKET = (
    "daily",
    "daily_basic",
    "adj_factor",
    "stk_limit",
    "suspend",
    "stock_st",
    "moneyflow",
    "cyq_perf",
    "margin_detail",
    "moneyflow_hsgt",
    "top_list",
)
EVENT_APIS = {
    "fina_indicator": "fina_indicator_vip",
    "cashflow": "cashflow_vip",
    "income": "income_vip",
    "forecast": "forecast_vip",
    "express": "express_vip",
    "fund_portfolio": "fund_portfolio",
    "stk_holdernumber": "stk_holdernumber",
    "report_rc": "report_rc",
}
EMPTY_ALLOWED = {"suspend", "top_list", "moneyflow_hsgt"}
UNIQUE_STOCK = {
    "daily", "daily_basic", "moneyflow", "adj_factor", "stk_limit", "margin_detail", "cyq_perf"
}


def _schema_path(raw: Path, family: str) -> Path:
    path = raw / f"{family}.parquet"
    if path.is_file():
        return path
    latest = max((raw / family).glob("????-??-??.parquet"), default=None)
    if latest is None:
        raise FileNotFoundError(f"A2.0 未初始化 {family} 的历史结构化原件 {raw}")
    return latest


def save_table(path: Path, frame: pd.DataFrame, schema: pa.Schema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        table = pa.Table.from_pandas(frame, schema=schema.remove_metadata(), preserve_index=False)
        pq.write_table(table, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _typed_schema(schema: pa.Schema, frame: pd.DataFrame) -> pa.Schema:
    """整列为空的原件会被落成 null 类型；由本批首个真实取值确定该列类型。

    raw 原件里常见的空列（如 `suspend_timing` 多数交易日整列为空）写出的 Parquet
    列类型是 null；若后续批次出现真实字符串/数值，直接按 null 类型 cast 会抛
    `Unsupported cast from large_string to null`。这里只提升 schema 仍为 null 且
    本批观测到非空取值的列，未观测到真实值的列保持原样。
    """
    if not any(pa.types.is_null(field.type) for field in schema):
        return schema
    inferred = pa.Schema.from_pandas(frame, preserve_index=False)
    observed = {
        name: inferred.field(name).type
        for name in inferred.names
        if not pa.types.is_null(inferred.field(name).type)
    }
    fields = [
        (
            field.with_type(observed[field.name])
            if pa.types.is_null(field.type) and field.name in observed
            else field
        )
        for field in schema
    ]
    return pa.schema(fields, metadata=schema.metadata)


def append_versions(path: Path, frame: pd.DataFrame, schema: pa.Schema) -> int:
    """仅追加原分区尚无的完整行，同一证券/报告期的多公告、多版本共存。"""
    old = pd.read_parquet(path) if path.exists() else frame.iloc[:0]
    # 历史季报某列全空时 Parquet 类型可以为 null；首个真实披露值确定该列类型。
    known = pq.read_schema(path) if path.exists() else schema
    incoming = _typed_schema(schema, frame)
    target = pa.unify_schemas([known.remove_metadata(), incoming], promote_options="permissive")
    typed = pa.Table.from_pandas(frame, schema=incoming, preserve_index=False)
    new = typed.to_pandas().drop_duplicates(ignore_index=True)
    joined = pd.concat([old, new], ignore_index=True)
    extra = joined.iloc[len(old) :].loc[~joined.duplicated().iloc[len(old) :]]
    if len(extra):
        save_table(path, pd.concat([old, extra], ignore_index=True), target)
    return len(extra)


def _validate_market_coverage(
    root: Path, day: str, frames: dict[str, pd.DataFrame], macd_only: bool
) -> None:
    from .ensure import _daily_basic_confirms_daily

    def partition(family: str, fields: list[str]) -> pd.DataFrame:
        if family in frames:
            return frames[family][fields]
        return pd.read_parquet(day_path(root, f"raw/{family}", day), columns=fields)

    prices = partition("daily", ["ts_code", "close"])
    if "daily_basic" in frames and not _daily_basic_confirms_daily(prices, frames["daily_basic"]):
        raise ValueError(f"A2.0 {day} 日线与每日指标的完整证券域不符")
    factors = partition("adj_factor", ["ts_code", "adj_factor"])
    if macd_only:
        aligned = align_adjusted_prices(prices, factors)
        valid = np.isfinite(aligned.close_adj)
        if not valid.any():
            raise ValueError(f"A2.0 {day} 行情与复权因子没有可用的复权收盘价")
        if not valid.all():
            missing = aligned.index[~valid]
            logger.warning(
                "{} 历史 MACD 有 {}/{} 只报价证券缺有效复权价（示例 {}），按缺失观测推进",
                day, len(missing), len(prices), list(missing[:5]),
            )
        return
    missing = pd.Index(prices.ts_code).difference(factors.ts_code)
    if len(missing):
        raise ValueError(f"A2.0 {day} 复权因子缺 {len(missing)} 只有交易的证券：{list(missing[:5])}")


def sync_market(
    root: Path, client: Any, day: str, families: tuple[str, ...] = MARKET
) -> dict[str, int]:
    """分页补齐原始日表；单独回补 MACD 两族时按训练口径保留个股源缺失。"""
    counts = {}
    frames = {}
    pending = {}
    for family in families:
        path = day_path(root, f"raw/{family}", day)
        confirmed_empty = path.parent / "confirmed_empty" / f"{day}.json"
        if path.exists():
            frame = pd.read_parquet(path)
        elif family == "moneyflow_hsgt" and confirmed_empty.is_file():
            counts[family] = 0
            continue
        else:
            schema = pq.read_schema(_schema_path(root / "raw", family))
            api = "suspend_d" if family == "suspend" else family
            frame = client._query_with_pagination(
                api, fields=schema.names, page_limit=3000, trade_date=day
            )
            # 最新分区整列为空时该列类型可能是 null，须按本日真实取值确定类型。
            pending[family] = (path, _typed_schema(schema, frame), frame)
        if not frame.trade_date.eq(day).fillna(False).all() or (
            frame.empty and family not in EMPTY_ALLOWED
        ):
            raise ValueError(f"A2.0 {family} {day} 的交易日或行数不符")
        if family in UNIQUE_STOCK and (frame.ts_code.isna().any() or not frame.ts_code.is_unique):
            raise ValueError(f"A2.0 {family} {day} 的证券主键冲突")
        if family in {"daily", "daily_basic", "adj_factor"}:
            frames[family] = frame
        counts[family] = len(frame)
    _validate_market_coverage(root, day, frames, set(families) == set(MACD_FAMILIES))
    # 旧前缀按分区是否存在判定下次补数；先校验两侧，再发布已通过的原件。
    for family, (path, schema, frame) in pending.items():
        if family == "moneyflow_hsgt" and frame.empty:
            confirmed_empty = path.parent / "confirmed_empty" / f"{day}.json"
            confirmed_empty.parent.mkdir(parents=True, exist_ok=True)
            confirmed_empty.write_text(f'{{"trade_date":"{day}","rows":0}}', encoding="utf-8")
        else:
            save_table(path, frame, schema)
    return counts


def history_gaps(root: Path, calendar: list[str], day: str) -> tuple[list[str], list[str]]:
    """列举全前缀 MACD 原件缺日，以及近期基础特征和 Kelly 估值窗口的缺日。"""
    from .market_history import PRICE_LOOKBACK_DAYS

    stop = calendar.index(day)
    window = max(0, stop + 1 - PRICE_LOOKBACK_DAYS)
    older, recent = set(), set()
    areas = [f"raw/{name}" for name in MARKET] + [
        "clean/daily",
        "clean/daily_basic",
        "clean/moneyflow",
    ]
    for area in areas:
        files = {p.stem.replace("-", "") for p in (root / area).glob("????-??-??.parquet")}
        if area == "raw/moneyflow_hsgt":
            files.update(p.stem for p in (root / area / "confirmed_empty").glob("????????.json"))
        recent.update(set(calendar[window:stop]) - files)
        if area in {"raw/daily", "raw/adj_factor"}:
            older.update(set(calendar[:window]) - files)
    return sorted(older), sorted(recent)


def daily_identities(root: Path, day: str) -> dict[str, str | None]:
    """固定当日原件及基础输入，跨日追加的公告由其正式披露时钟控制。"""
    paths = [day_path(root, f"raw/{name}", day) for name in MARKET]
    paths.extend(
        day_path(root, f"clean/{name}", day) for name in ("daily", "daily_basic", "moneyflow")
    )
    base = [
        root / f"features/{area}/{day}.parquet" for area in ("cs_train", "cs_infer", "a20_base")
    ]
    paths.extend(p for p in base if p.exists())
    result = {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if not path.exists():
            if path.parent.name != "moneyflow_hsgt":
                raise FileNotFoundError(f"{day} 缺少已准备的资料 {path}")
            result[relative] = None
            continue
        with path.open("rb") as stream:
            result[relative] = file_digest(stream, "sha256").hexdigest()
    return result


def sync_event(root: Path, client: Any, family: str, first: str, day: str) -> int:
    raw = root / "raw"
    sample = _schema_path(raw, family)
    schema = pq.read_schema(sample)
    date_column = "report_date" if family == "report_rc" else "ann_date"
    total = 0
    for stamp in pd.date_range(first, day).strftime("%Y%m%d"):
        filters = {date_column: stamp}
        frame = client._query_with_pagination(
            EVENT_APIS[family], fields=schema.names, page_limit=3000, **filters
        )
        if frame.empty:
            continue
        if not frame[date_column].eq(stamp).all() or frame.ts_code.isna().any():
            raise ValueError(f"{family} 原件日期或证券键不符 {stamp}")
        if family == "stk_holdernumber":
            total += append_versions(sample, frame, schema)
            continue
        periods = frame.report_date.str[:4] + "1231" if family == "report_rc" else frame.end_date
        if not periods.str.fullmatch(r"[0-9]{8}").fillna(False).all():
            raise ValueError(f"{family} 原件缺报告期 {stamp}")
        for period, rows in frame.groupby(periods):
            path = day_path(root, f"raw/{family}", period)
            total += append_versions(path, rows, schema)
    return total


def _save_observed_rows(path: Path, older: pd.DataFrame, observed: str, schema: pa.Schema) -> int:
    """同一源行只记录首次观察日；保留版本，冻结历史时钟不被补取时间穿越。"""
    archive = path.parent / "observed_revisions"
    prior = [path, *sorted(archive.glob(f"????????/{path.name}"))]
    recorded = [pd.read_parquet(item, columns=schema.names) for item in prior]
    known = pd.concat(recorded, ignore_index=True)
    joined = pd.concat([known, older], ignore_index=True)
    new = joined.iloc[len(known) :].loc[~joined.duplicated().iloc[len(known) :]]
    if not len(new):
        return 0
    evidence = archive / observed / path.name
    added = append_versions(evidence, new, schema)
    logger.warning(f"{path.stem} 有 {added} 行旧期源版本首次见于 {observed}：{evidence}")
    return added


def sync_statement_releases(
    storage: Any, client: Any, family: str, first: str, day: str, observed: str
) -> tuple[int, int]:
    """补原公告日未变、实际披露日更新的修订；近八季日查，久期遵循季检水位。"""
    mark = f"{family}_revision_full_refresh"
    last_full = storage.load_sync_watermark(mark)
    full = last_full is None or (pd.Timestamp(day) - pd.Timestamp(last_full)).days >= 90
    files = sorted((storage.raw_path / family).glob("????-??-??.parquet"))
    files = [path for path in files if path.stem.replace("-", "") <= day]
    total = late_count = 0
    for path in (files if full else files[-8:]):
        period = path.stem.replace("-", "")
        schema = pq.read_schema(path)
        frame = client._query_with_pagination(
            EVENT_APIS[family], fields=schema.names, page_limit=3000, period=period
        )
        if frame.empty or not frame.end_date.eq(period).all():
            raise ValueError(f"{family} 修订复查未取回完整报告期 {period}")
        released = frame.f_ann_date.fillna(frame.ann_date)
        late_count += _save_observed_rows(path, frame.loc[released.lt(first)], observed, schema)
        total += append_versions(path, frame.loc[released.between(first, day)], schema)
    if full:
        storage.save_sync_watermark(mark, day)
    return total, late_count


def sync_industry(root: Path, client: Any) -> dict[str, int | bool]:
    raw_path = root / "raw/sw_industry_history.parquet"
    incoming = fetch_history_raw()
    old = pd.read_parquet(raw_path)
    keys = ["code6", "in_date"]
    if not set(old[keys].itertuples(index=False, name=None)) <= set(
        incoming[keys].itertuples(index=False, name=None)
    ):
        raise ValueError("申万新版撤回了已有的生效区间，需要核实撤回维护时刻")
    event_count = append_versions(raw_path, incoming, pq.read_schema(raw_path))
    code_path = root / "clean/sw_industry_code_table.parquet"
    schema = pq.read_schema(code_path)
    groups = [
        client._query_with_pagination(
            "index_classify", fields=schema.names, page_limit=3000, src=src, level=level
        )
        for src in ("SW2014", "SW2021")
        for level in ("L1", "L2", "L3")
    ]
    if any(group.empty for group in groups):
        raise ValueError("申万正式行业码表缺少版本或层级")
    received = pd.concat(groups, ignore_index=True).drop_duplicates()
    if received.duplicated(["src", "industry_code", "level"]).any():
        raise ValueError("同批次申万码表含冲突的名称或指数映射")
    codes = build_code_table(groups)
    combined = pd.concat([pd.read_parquet(code_path), codes]).drop_duplicates()
    if combined.duplicated(["src", "industry_code", "level"]).any():
        raise ValueError("申万码表中已有行业出现无生效日期的更名或改码，需要核实版本")
    return {
        "industry_events": event_count,
        "tls_verified": bool(incoming.attrs["tls_verified"]),
        "industry_codes": append_versions(code_path, codes, schema),
    }


def event_start(storage: Any, family: str, day: str) -> str:
    """从连续成功水位续传；无水位的存量原件以最新公告为起点，始终核查目标日。"""
    watermark = storage.load_sync_watermark(family)
    if watermark is not None:
        return (pd.Timestamp(watermark) + pd.Timedelta(days=1)).strftime("%Y%m%d")
    column = "report_date" if family == "report_rc" else "ann_date"
    path = _schema_path(storage.raw_path, family)
    dates = pd.read_parquet(path, columns=[column])[column]
    known = dates[dates.le(day)].dropna()
    if known.empty:
        raise ValueError(f"{family} 缺 {day} 之前可信的原件水位")
    return min(day, (pd.Timestamp(known.max()) + pd.Timedelta(days=1)).strftime("%Y%m%d"))


def sync_listings(storage: Any, client: Any, day: str) -> None:
    """保留已归档的退市证券，补入新挂牌证券及清洗后基础资料。"""
    from .cleaner import DataCleaner

    quotes = pd.read_parquet(day_path(storage.root_path, "raw/daily", day), columns=["ts_code"])
    raw_path = storage.raw_path / "stock_basic.parquet"
    clean_path = storage.clean_path / "stock_basic.parquet"
    old = pd.read_parquet(raw_path)
    missing = set(quotes.ts_code) - set(old.ts_code)
    if missing:
        schema = pq.read_schema(raw_path)
        parts = [
            client._query_with_pagination(
                "stock_basic", fields=schema.names, page_limit=3000, list_status=status
            )
            for status in ("L", "D", "P")
        ]
        rows = pd.concat(parts, ignore_index=True)
        rows = rows.loc[rows.ts_code.isin(missing)]
        if set(rows.ts_code) != missing or not rows.ts_code.is_unique:
            raise ValueError(f"{day} 股票基本资料不能覆盖新增交易证券")
        append_versions(raw_path, rows, schema)
        old = pd.concat([old, rows], ignore_index=True)
    current = pd.read_parquet(clean_path, columns=["ts_code"])
    missing_clean = set(old.ts_code) - set(current.ts_code)
    if missing_clean:
        new = DataCleaner().clean_stock_basic(old.loc[old.ts_code.isin(missing_clean)])
        append_versions(clean_path, new, pq.read_schema(clean_path))


def extend_calendar(storage: Any, client: Any, day: str) -> None:
    """保留既有日历，滚动补充信号日后的排期交易日。"""
    from .cleaner import DataCleaner

    path = storage.raw_path / "trade_cal.parquet"
    raw = pd.read_parquet(path)
    end = pd.Timestamp(day) + pd.Timedelta(days=45)
    last = raw.loc[raw.exchange.eq("SSE"), "cal_date"].max()
    if raw.loc[raw.exchange.eq("SSE") & raw.is_open.eq(1), "cal_date"].gt(day).any():
        return
    start = pd.Timestamp(last) + pd.Timedelta(days=1)
    schema = pq.read_schema(path)
    rows = client._query_with_pagination(
        "trade_cal",
        fields=schema.names,
        page_limit=3000,
        exchange="SSE",
        start_date=start.strftime("%Y%m%d"),
        end_date=end.strftime("%Y%m%d"),
    )
    latest = rows.cal_date.max() if not rows.empty else None
    if latest is None or not rows.loc[rows.is_open.eq(1), "cal_date"].gt(day).any():
        raise ValueError(f"正式 SSE 日历尚未覆盖排期窗口 {day}")
    expected = pd.date_range(start, latest).strftime("%Y%m%d")
    if not rows.exchange.eq("SSE").all() or set(rows.cal_date) != set(expected):
        raise ValueError(f"正式 SSE 日历自然日序列不连续 {day}")
    append_versions(path, rows, schema)
    clean = DataCleaner().clean_trade_cal(rows)
    target = storage.clean_path / "trade_cal.parquet"
    append_versions(target, clean, pq.read_schema(target))
