"""LCD 证券代码、盘后持仓行情与指数报价。"""

from typing import Any

from scripts.respi.lcd35._context import Optional, datetime, np, pd, time, timedelta
from scripts.respi.lcd35.charting import (
    _emit_diag,
    _emit_diag_once,
    _normalize_cycle_price,
    _sanitize_intraday_pct,
)
from scripts.respi.lcd35.core import (
    A_SHARE_MORNING_OPEN,
    CSI800_INDEX_CODE,
    INTRADAY_INDEX_PCT_ABS_LIMIT,
    INTRADAY_STOCK_PCT_ABS_LIMIT,
    INTRADAY_WINDOW_END,
    REALTIME_REFRESH_INTERVAL,
    SHANGHAI_INDEX_CODE,
    SHENZHEN_INDEX_CODE,
    _coerce_float,
    _fetch_network_context,
    _get_cached_realtime_index_pcts,
    _get_target_cycle_data_date,
    _is_realtime_index_cache_stale,
    _is_realtime_quote_window,
    _is_trade_day,
    _refresh_realtime_index_pcts_async,
    _trace_diag,
)
from scripts.respi.lcd35.etf_and_smb_support import append_tushare_fund_daily, infer_cn_ts_code


def _normalize_cycle_trade_date(date_value: object) -> Optional[str]:
    """将周期图日期统一规范为 YYYYMMDD 字符串。"""
    text = str(date_value or "").strip().replace("-", "")
    if len(text) < 8:
        return None
    text = text[:8]
    return text if text.isdigit() else None


def _build_cycle_close_map(df: Optional[pd.DataFrame]) -> dict[str, float]:
    """从日线 DataFrame 提取 {trade_date: close} 映射，过滤脏值。"""
    if (
        df is None
        or df.empty
        or 'trade_date' not in df.columns
        or 'close' not in df.columns
    ):
        return {}

    close_map: dict[str, float] = {}
    for trade_date, close in zip(df['trade_date'].tolist(), df['close'].tolist()):
        trade_date_norm = _normalize_cycle_trade_date(trade_date)
        close_float = _coerce_float(close)
        if (
            trade_date_norm is None
            or close_float is None
            or not np.isfinite(close_float)
            or close_float <= 0
        ):
            continue
        close_map[trade_date_norm] = close_float
    return close_map


def _normalize_stock_codes(ts_codes: list[str]) -> set[str]:
    """将 ts_code 列表标准化为 6 位股票代码集合（过滤指数等非股票代码）。"""
    return {
        str(ts_code).split('.')[0].strip()
        for ts_code in ts_codes
        if str(ts_code).strip() and str(ts_code).split('.')[0].strip().isdigit()
    }


def _normalize_ts_code_key(ts_code: object) -> str:
    """将代码归一化为大写 ts_code（如 600000.SH），用于持仓与快照匹配。"""
    return infer_cn_ts_code(ts_code)


def _extract_stock_code6(value: object) -> str:
    """从多种代码口径中提取 6 位股票代码（如 sh600000、1.600000、600000.SH）。"""
    text = str(value or '').strip().upper()
    if not text:
        return ''

    if text.startswith(('SH', 'SZ', 'BJ')) and len(text) >= 8:
        candidate = text[2:8]
        if candidate.isdigit():
            return candidate

    if '.' in text:
        parts = [part.strip() for part in text.split('.') if part.strip()]
        for part in reversed(parts):
            if len(part) == 6 and part.isdigit():
                return part

    if len(text) == 6 and text.isdigit():
        return text

    if len(text) > 6:
        tail = text[-6:]
        if tail.isdigit():
            return tail

    return ''


def _should_prefer_daily_holdings_snapshot(now: Optional[datetime] = None) -> bool:
    """判断当前是否应优先使用收盘日线快照而非实时接口。"""
    current_dt = now or datetime.now()
    if not _is_trade_day(current_dt, allow_load=True):
        return True

    current_time = current_dt.time()
    return current_time < A_SHARE_MORNING_OPEN or current_time > INTRADAY_WINDOW_END


def _daily_price(value: object) -> Optional[float]:
    price = _coerce_float(value)
    return price if price is not None and np.isfinite(price) and price > 0 else None


def _holding_quote(code: str, price: float, previous: float, time: str = "") -> dict:
    return {
        "TS_CODE": code, "NAME": code.split(".")[0], "PRICE": price, "PRE_CLOSE": previous,
        "PCT_CHG": (price / previous - 1.0) * 100.0, "TIME": time,
    }


def _daily_position_quotes(positions: dict, daily: pd.DataFrame, published: dict, day: str) -> list:
    """同一业务日按已发布估值入屏，之后的交易日优先取新收盘，停牌沿用最后估值。"""
    ticks = daily.assign(_code=daily["ts_code"].map(_normalize_ts_code_key))
    ticks = ticks.drop_duplicates("_code", keep="last").set_index("_code")
    marks = published.get("mark_prices", {})
    if not marks and not any(_normalize_ts_code_key(code) in ticks.index for code in positions):
        return []
    quotes = []
    for code, position in positions.items():
        key = _normalize_ts_code_key(code)
        row = ticks.loc[key] if key in ticks.index else {}
        mark = _daily_price(marks.get(code))
        raw = _daily_price(row.get("close"))
        price = (mark or raw) if published.get("trade_date") == day else (raw or mark)
        if not published:
            price = price or _daily_price(getattr(position, "buy_price", None))
        if price is None:
            if published:
                return []
            continue
        previous = _daily_price(row.get("pre_close")) or price
        quotes.append(_holding_quote(code, price, previous, "15:00:00"))
    return quotes


def _complete_live_position_quotes(snapshot: dict, quotes: pd.DataFrame) -> pd.DataFrame:
    """保留盘中有效报价，停牌或无有效报价的持仓使用上次发布估值。"""
    marks = snapshot.get("published_account_day", {}).get("mark_prices", {})
    if not marks:
        return quotes
    result = quotes.copy()
    rows = {str(row["TS_CODE"]): index for index, row in result.iterrows()}
    missing = []
    for code, price in marks.items():
        if code not in rows:
            missing.append(_holding_quote(code, price, price))
            continue
        index = rows[code]
        row = result.loc[index]
        if not (_daily_price(row.get("PRICE")) or _daily_price(row.get("PRE_CLOSE"))):
            result.loc[index, ["PRICE", "PRE_CLOSE"]] = price
    return pd.concat([result, pd.DataFrame(missing)], ignore_index=True) if missing else result


def _check_published_close(snapshot: dict, summary: dict) -> None:
    """同日收盘摘要须与账户发布的总资产一致。"""
    from src.lazybull.v2.hosts.paper.nav_valuation import same_value

    published = snapshot.get("published_account_day", {})
    if not published or snapshot.get("quote_source") != "D":
        return
    if (snapshot.get("current_date") == published["trade_date"]
            and not same_value(summary["total_assets"], published.get("nav"))):
        raise ValueError(f"LCD 收盘总资产与账户发布金额不符 {published['trade_date']}")


def _holding_rank_price(snapshot: dict, price: object, previous: object) -> Optional[float]:
    """收盘排行沿用同一估值，盘中行情保留异常变动过滤。"""
    if snapshot.get("quote_source") == "D" and snapshot.get("published_account_day"):
        return _daily_price(price)
    return _normalize_cycle_price(price, previous, INTRADAY_STOCK_PCT_ABS_LIMIT)


def _daily_index_changes(client: Any, day: str) -> dict[str, float]:
    """以目标收盘和之前最近有效收盘计算三条指数日涨跌。"""
    start = (pd.Timestamp(day) - timedelta(days=7)).strftime("%Y%m%d")
    changes = {}
    for index in (SHANGHAI_INDEX_CODE, SHENZHEN_INDEX_CODE, CSI800_INDEX_CODE):
        daily = client.query(
            "index_daily", ts_code=index, start_date=start, end_date=day, fields="trade_date,close"
        )
        closes = _build_cycle_close_map(daily)
        if day not in closes:
            continue
        previous = max((date for date in closes if date < day), default=day)
        pct = (closes[day] / closes[previous] - 1.0) * 100.0
        verified = _sanitize_intraday_pct(pct, INTRADAY_INDEX_PCT_ABS_LIMIT)
        if verified is not None:
            changes[index] = verified
    return changes


def _fetch_daily_snapshot_from_tushare(
    positions: dict, target_trade_date: str, published: dict,
) -> Optional[dict]:
    """盘后分页取完整市场日线，并合并相同收盘日的指数变化。"""
    from src.lazybull.data.tushare_client import TushareClient

    if not positions or not target_trade_date:
        return None
    daily = None
    indices = {}
    try:
        with _fetch_network_context():
            client = TushareClient(verbose=False, official_https=True)
            daily = client.get_daily(trade_date=target_trade_date)
            daily = append_tushare_fund_daily(client, daily, positions, target_trade_date)
            if daily is not None and not daily.empty:
                indices = _daily_index_changes(client, target_trade_date)
    except Exception as exc:
        _emit_diag(f"日线行情读取失败: {type(exc).__name__}: {exc}")
    if daily is None or daily.empty:
        if published.get("trade_date") != target_trade_date:
            return None
        daily = pd.DataFrame(columns=["ts_code"])
    quotes = _daily_position_quotes(positions, daily, published, target_trade_date)
    if not quotes:
        return None
    return {
        "quotes": pd.DataFrame(quotes), "index_pct_map": indices, "trade_date": target_trade_date,
    }


def _build_post_close_daily_snapshot(
    snapshot: dict,
    now: Optional[datetime] = None,
) -> Optional[dict]:
    """当实时快照缺失时，尝试用目标交易日收盘数据补全持仓快照。"""
    if not isinstance(snapshot, dict):
        return None

    current_dt = now or datetime.now()
    if _is_realtime_quote_window(current_dt):
        return None

    positions = snapshot.get("positions", {})
    if not positions:
        return None

    target_trade_date = _get_target_cycle_data_date(current_dt, allow_load=True)
    if not target_trade_date:
        return None

    published = snapshot.get("published_account_day", {})
    if published.get("trade_date", "") > target_trade_date:
        return None
    fallback_payload = _fetch_daily_snapshot_from_tushare(positions, target_trade_date, published)
    if fallback_payload is None:
        return None

    merged_snapshot = dict(snapshot)
    merged_snapshot["quotes"] = fallback_payload["quotes"]
    merged_snapshot["index_pct_map"] = fallback_payload.get("index_pct_map", {})
    merged_snapshot["quote_source"] = "D"
    merged_snapshot["current_date"] = str(fallback_payload.get("trade_date", target_trade_date))
    return merged_snapshot


def _extract_pct_from_quote_row(row) -> Optional[float]:
    """从单条实时行情记录中提取当日涨跌幅。"""
    if row is None:
        return None
    pct_direct = _sanitize_intraday_pct(
        row.get('PCT_CHG', row.get('pct_chg')),
        INTRADAY_INDEX_PCT_ABS_LIMIT,
    )
    if pct_direct is not None:
        return pct_direct
    price = _coerce_float(row.get('PRICE', row.get('price')))
    pre_close = _coerce_float(row.get('PRE_CLOSE', row.get('pre_close')))
    if price is None or not np.isfinite(price) or price <= 0 or pre_close in (None, 0):
        return None
    return _sanitize_intraday_pct(
        (price / pre_close - 1) * 100,
        INTRADAY_INDEX_PCT_ABS_LIMIT,
    )


def _derive_pre_close_from_price_and_pct(price: object, pct_chg: object) -> Optional[float]:
    """根据现价与涨跌幅反推昨收。"""
    price_float = _coerce_float(price)
    pct_float = _sanitize_intraday_pct(pct_chg, INTRADAY_STOCK_PCT_ABS_LIMIT)
    if (
        price_float is None
        or not np.isfinite(price_float)
        or price_float <= 0
        or pct_float is None
    ):
        return None
    ratio = 1.0 + pct_float / 100.0
    if abs(ratio) < 1e-8:
        return None
    pre_close = price_float / ratio
    if not np.isfinite(pre_close) or pre_close <= 0:
        return None
    return pre_close


def _extract_index_pct_map_from_quote_df(rt_df) -> dict[str, float]:
    """从实时行情表中提取上证、深证与中证800当日涨跌幅。"""
    pct_map: dict[str, float] = {}
    if rt_df is None or rt_df.empty:
        return pct_map

    for _, row in rt_df.iterrows():
        ts_code = str(row.get('TS_CODE', row.get('ts_code', '')))
        if ts_code not in (SHANGHAI_INDEX_CODE, SHENZHEN_INDEX_CODE, CSI800_INDEX_CODE):
            continue
        pct = _extract_pct_from_quote_row(row)
        if pct is not None:
            pct_map[ts_code] = pct

    return pct_map


def _extract_index_pct_from_akshare(df, target_code: str) -> Optional[float]:
    """从 akshare 指数现货表中提取指定指数当日涨跌幅。"""
    if df is None or df.empty:
        _emit_diag_once(
            f"akshare_spot_empty::{target_code}",
            f"AKShare现货表为空，无法提取指数涨跌幅: {target_code}",
            stderr=False,
        )
        return None

    code_columns = ['代码', 'symbol', 'ts_code']
    matched = None
    target_aliases = {target_code}
    if target_code == SHANGHAI_INDEX_CODE:
        target_aliases.update({'000001', 'sh000001'})
    elif target_code == SHENZHEN_INDEX_CODE:
        target_aliases.update({'399001', 'sz399001'})
    elif target_code == CSI800_INDEX_CODE:
        target_aliases.update({'000906', 'sh000906'})
    for col in code_columns:
        if col not in df.columns:
            continue
        code_series = df[col].astype(str)
        mask = code_series.isin(target_aliases)
        if mask.any():
            matched = df.loc[mask].iloc[0]
            break

    if matched is None:
        _emit_diag_once(
            f"akshare_spot_code_missing::{target_code}",
            f"AKShare现货表未命中指数代码: {target_code} | 可用列: {list(df.columns)}",
            stderr=False,
        )
        return None

    pct = _coerce_float(matched.get('涨跌幅', matched.get('pct_chg')))
    if pct is not None:
        return _sanitize_intraday_pct(pct, INTRADAY_INDEX_PCT_ABS_LIMIT)

    price = _coerce_float(matched.get('最新价', matched.get('最新')))
    pre_close = _coerce_float(
        matched.get('昨收', matched.get('昨收盘', matched.get('pre_close')))
    )
    if price is None or not np.isfinite(price) or price <= 0 or pre_close in (None, 0):
        _emit_diag_once(
            f"akshare_spot_price_invalid::{target_code}",
            f"AKShare现货记录缺少有效价格/昨收，无法计算涨跌幅: {target_code}",
            stderr=False,
        )
        return None
    return _sanitize_intraday_pct(
        (price / pre_close - 1) * 100,
        INTRADAY_INDEX_PCT_ABS_LIMIT,
    )


def _fetch_realtime_index_pcts_from_akshare() -> dict[str, float]:
    """使用 AKShare 拉取实时指数涨跌幅。"""
    pct_map: dict[str, float] = {}
    fetch_started_at = time.monotonic()
    _trace_diag("指数抓取开始: source=AKShare")

    try:
        import akshare as ak  # type: ignore

        getter_name = 'stock_zh_index_spot_sina'
        getter = getattr(ak, getter_name, None)
        if getter is None:
            _emit_diag_once(
                f"akshare_spot_getter_missing::{getter_name}",
                f"AKShare实时接口不存在: {getter_name}",
                stderr=False,
            )
        else:
            try:
                _trace_diag(f"指数主接口调用: api={getter_name}")
                with _fetch_network_context():
                    df = getter()
                row_count = 0 if df is None else int(len(df))
                _trace_diag(f"指数主接口返回: api={getter_name}, rows={row_count}")
                for code in (SHANGHAI_INDEX_CODE, SHENZHEN_INDEX_CODE, CSI800_INDEX_CODE):
                    if code in pct_map:
                        continue
                    pct = _extract_index_pct_from_akshare(df, code)
                    if pct is not None:
                        pct_map[code] = pct
            except Exception as exc:
                _emit_diag_once(
                    f"akshare_spot_getter_error::{getter_name}",
                    f"AKShare实时接口调用失败: {getter_name} | {type(exc).__name__}: {exc}",
                )

        # 单次抓取未命中中证800时再兜底二次请求，兼顾性能与稳健性。
        if CSI800_INDEX_CODE not in pct_map:
            _trace_diag("指数补抓开始: code=000906.SH, mode=fallback")
            csi800_pct = _fetch_csi800_realtime_pct_akshare()
            if csi800_pct is not None:
                pct_map[CSI800_INDEX_CODE] = csi800_pct
    except Exception:
        _emit_diag_once(
            "akshare_spot_import_or_loop_error",
            "AKShare实时指数获取主流程异常，已回退现有数据",
        )

    _trace_diag(
        "指数抓取结束: "
        f"codes={sorted(pct_map.keys())}, cost={time.monotonic() - fetch_started_at:.2f}s"
    )

    return pct_map


def _fetch_realtime_index_pcts(snapshot: Optional[dict] = None) -> dict[str, float]:
    """获取上证、深证与中证800当日实时涨跌幅。"""
    pct_map: dict[str, float] = {}
    cache_stale = _is_realtime_index_cache_stale(float(REALTIME_REFRESH_INTERVAL))

    if snapshot is not None:
        snapshot_pct_map = snapshot.get('index_pct_map')
        if isinstance(snapshot_pct_map, dict):
            for code in (SHANGHAI_INDEX_CODE, SHENZHEN_INDEX_CODE, CSI800_INDEX_CODE):
                pct = _sanitize_intraday_pct(
                    snapshot_pct_map.get(code),
                    INTRADAY_INDEX_PCT_ABS_LIMIT,
                )
                if pct is not None:
                    pct_map[code] = pct
        if len(pct_map) < 3:
            pct_map.update(
                _extract_index_pct_map_from_quote_df(snapshot.get('quotes'))
            )
        if len(pct_map) == 3:
            return pct_map

    cached_pct_map = _get_cached_realtime_index_pcts()
    for code in (SHANGHAI_INDEX_CODE, SHENZHEN_INDEX_CODE, CSI800_INDEX_CODE):
        if code in pct_map:
            continue
        pct = _sanitize_intraday_pct(
            cached_pct_map.get(code),
            INTRADAY_INDEX_PCT_ABS_LIMIT,
        )
        if pct is not None:
            pct_map[code] = pct

    if len(pct_map) < 3 or cache_stale:
        _trace_diag(
            "指数缓存需刷新，触发后台刷新: "
            f"current_codes={sorted(pct_map.keys())}, cache_stale={cache_stale}"
        )
        _refresh_realtime_index_pcts_async()

    missing_codes = [
        code for code in (SHANGHAI_INDEX_CODE, SHENZHEN_INDEX_CODE, CSI800_INDEX_CODE)
        if code not in pct_map
    ]
    if missing_codes:
        _emit_diag_once(
            "akshare_spot_missing_codes",
            f"实时指数涨跌幅缺失代码: {missing_codes} | 已获取: {sorted(pct_map.keys())}",
            stderr=False,
        )

    return pct_map


def _fetch_csi800_realtime_pct_akshare() -> Optional[float]:
    """按 stock_zh_index_spot_sina 接口获取中证800实时涨跌幅。"""
    fetch_started_at = time.monotonic()
    _trace_diag("中证800抓取开始: api=stock_zh_index_spot_sina")
    try:
        import akshare as ak  # type: ignore
    except Exception as exc:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_import_error",
            f"AKShare导入失败，无法获取中证800实时涨跌幅 | {type(exc).__name__}: {exc}",
        )
        return None

    getter_sina = getattr(ak, 'stock_zh_index_spot_sina', None)
    if getter_sina is None:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_sina_missing",
            "AKShare缺少 stock_zh_index_spot_sina 接口，无法按指定链路获取中证800实时行情",
        )
        return None

    try:
        with _fetch_network_context():
            df = getter_sina()
        row_count = 0 if df is None else int(len(df))
        _trace_diag(f"中证800主接口返回: rows={row_count}")
    except Exception as exc:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_sina_error",
            f"AKShare实时接口调用失败: stock_zh_index_spot_sina | {type(exc).__name__}: {exc}",
        )
        return None

    if df is None or df.empty:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_empty",
            "AKShare stock_zh_index_spot_sina 返回空数据，无法提取中证800",
        )
        return None

    code_col = next((col for col in ('代码', 'symbol', 'ts_code') if col in df.columns), None)
    if code_col is None:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_code_col_missing",
            f"AKShare stock_zh_index_spot_sina 缺少代码列，当前列: {list(df.columns)}",
        )
        return None

    code_series = df[code_col].astype(str)
    matched = df.loc[code_series.isin({'sh000906', '000906', '000906.SH'})]
    if matched.empty:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_000906_missing",
            "AKShare stock_zh_index_spot_sina 未找到中证800(000906)",
            stderr=False,
        )
        return None

    row = matched.iloc[0]
    pct = _coerce_float(row.get('涨跌幅', row.get('pct_chg')))
    if pct is None:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_pct_missing",
            "AKShare stock_zh_index_spot_sina 命中000906但缺少涨跌幅字段",
        )
        return None

    pct_sanitized = _sanitize_intraday_pct(pct, INTRADAY_INDEX_PCT_ABS_LIMIT)
    if pct_sanitized is None:
        _emit_diag_once(
            "akshare_spot_stock_zh_index_spot_pct_invalid",
            f"AKShare stock_zh_index_spot_sina 000906涨跌幅异常: {pct}",
            stderr=False,
        )
    _trace_diag(
        "中证800抓取结束: "
        f"pct={pct_sanitized}, cost={time.monotonic() - fetch_started_at:.2f}s"
    )
    return pct_sanitized
