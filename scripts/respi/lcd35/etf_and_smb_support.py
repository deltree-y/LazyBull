"""LCD 场内 ETF 行情、SMB 诊断与账户显示兜底。"""

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from scripts.respi.lcd35.core import _fetch_network_context, _trace_diag
from src.lazybull.common.config import get_data_root
from src.lazybull.common.smb_client import SMBFileReader
from src.lazybull.data.fund_market_sync import DEFAULT_ETF_NAMES, FUND_PAGE_LIMIT, load_etf_names

_SH_FUND_PREFIXES = ("50", "51", "52", "56", "58")
_SZ_FUND_PREFIXES = ("15", "16", "18")
_last_holdings_diag_hint: str = ""


def is_etf_code(code_or_ts: object) -> bool:
    """识别相应交易所的六位场内基金代码。"""
    code, _, suffix = str(code_or_ts).strip().upper().partition(".")
    if len(code) != 6 or not code.isdigit():
        return False
    return (suffix in ("", "SH") and code.startswith(_SH_FUND_PREFIXES)) or (
        suffix in ("", "SZ") and code.startswith(_SZ_FUND_PREFIXES)
    )


def infer_cn_ts_code(raw_code: object) -> str:
    """由六位代码补齐市场后缀，保留已明确给出的市场。"""
    code, dot, suffix = str(raw_code).strip().upper().partition(".")
    code, suffix = code.strip(), suffix.strip()
    if not code.isdigit():
        return ""
    if dot:
        return f"{code}.{suffix}" if suffix in ("SH", "SZ", "BJ") else ""
    if len(code) != 6:
        return code
    if code.startswith(("6", *_SH_FUND_PREFIXES)):
        return f"{code}.SH"
    if code.startswith(("0", "3", *_SZ_FUND_PREFIXES)):
        return f"{code}.SZ"
    if code.startswith(("8", "4", "92")):
        return f"{code}.BJ"
    return code


def load_lcd_etf_name_map(
    read_ref_fn: Callable[[str], Optional[pd.DataFrame]],
) -> dict[str, str]:
    """优先使用账户同根的基金简称，依次回退到本地表和内置简称。"""
    try:
        frame = read_ref_fn("raw/fund_basic.parquet")
        if frame is not None and not frame.empty:
            valid = frame[["ts_code", "name"]].dropna()
            names = {**DEFAULT_ETF_NAMES, **dict(valid.itertuples(index=False, name=None))}
        else:
            names = load_etf_names(Path(get_data_root()))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        _trace_diag(f"LCD ETF 简称读取失败: {exc}")
        names = DEFAULT_ETF_NAMES
    return {code.split(".")[0]: name for code, name in names.items()}


def resolve_lcd_industry_name(
    ts_code: str, level_tuple: Optional[tuple[str, ...]],
) -> tuple[str, bool]:
    if level_tuple and level_tuple[0]:
        return level_tuple[0], True
    return ("防御ETF" if is_etf_code(ts_code) else "未知行业"), False


def load_lcd_ranking_name_map(
    load_names: Callable[..., dict[str, str]], positions: Mapping[str, Any],
) -> dict[str, str]:
    if any(is_etf_code(code) for code in positions):
        return load_names(include_etfs=True)
    return load_names()


def get_last_holdings_diag_hint() -> str:
    return _last_holdings_diag_hint


def set_last_holdings_diag_hint(msg: str) -> None:
    global _last_holdings_diag_hint
    _last_holdings_diag_hint = msg


def _remote_config_diagnostic(smb_reader: SMBFileReader) -> str:
    try:
        smb_reader._read_file_raw("config.yaml")
    except FileNotFoundError:
        return "NAS缺少config.yaml(检查路径)"
    except ConnectionError as exc:
        message = str(exc)
        if "认证失败" in message:
            return "SMB认证失败(检查.env凭证)"
        if "超时" in message:
            return "SMB连接NAS超时"
        if "smbclient" in message:
            return "缺少smbclient命令"
    except OSError as exc:
        _trace_diag(f"LCD SMB 配置探针失败: {type(exc).__name__}")
    return "SMB读取配置失败"


def _remote_account_diagnostic(smb_reader: SMBFileReader, is_a20: bool) -> str:
    try:
        smb_reader._read_file_raw("state/account.json")
    except FileNotFoundError:
        return "A2.0待首日交易发布" if is_a20 else "账户待首日交易(无account.json)"
    except ConnectionError:
        return "SMB读取持仓失败(保留旧值)"
    except OSError as exc:
        _trace_diag(f"LCD SMB 持仓探针失败: {type(exc).__name__}")
    return "账户快照格式异常"


def diagnose_missing_remote_config_or_account(
    smb_reader: Any, stage: str, *, is_a20: bool = False,
) -> str:
    """仅对真实 SMB 读取器探测，区分认证故障和新账户。"""
    from scripts.respi.lcd35.charting import _emit_diag

    if isinstance(smb_reader, SMBFileReader):
        if stage == "config":
            msg = _remote_config_diagnostic(smb_reader)
        else:
            msg = _remote_account_diagnostic(smb_reader, is_a20)
    elif smb_reader is None and is_a20:
        msg = "A2.0待首日交易发布"
    else:
        msg = "A2.0待首日发布" if is_a20 else "远端账户读取失败"
    set_last_holdings_diag_hint(msg)
    _emit_diag(f"LCD账户诊断[{stage}]: {msg}")
    return msg


def load_published_day_with_cache_retry(
    paper_root: str | Path, smb_reader: Any, last_update: str, authority: dict,
) -> dict:
    """跨文件缓存失步时刷新一次，未发布的原始异常继续向外传递。"""
    from src.lazybull.v2.hosts.paper.entrypoints import published_account_day

    paper = Path(paper_root)
    clear_cache = getattr(smb_reader, "clear_cache", None)
    try:
        try:
            return published_account_day(paper, smb_reader, last_update, authority)
        except (FileNotFoundError, ValueError):
            if not callable(clear_cache):
                raise
            clear_cache()
            return published_account_day(paper, smb_reader, last_update, authority)
    except (FileNotFoundError, ValueError):
        set_last_holdings_diag_hint(f"等待运行记录发布({last_update})")
        raise


def build_published_marks_fallback_snapshot(snapshot: dict) -> Optional[dict]:
    """使用覆盖全部持仓的发布估值，维持同日总资产恒等式。"""
    from scripts.respi.lcd35.market_quotes import _daily_price, _holding_quote

    published = snapshot.get("published_account_day") or {}
    marks = published.get("mark_prices") or {}
    if not marks or not published.get("trade_date"):
        return None
    quotes = []
    for code in snapshot["positions"]:
        price = _daily_price(marks.get(code))
        if price is None:
            return None
        quotes.append(_holding_quote(code, price, price, "15:00:00"))
    return {**snapshot, "quotes": pd.DataFrame(quotes), "quote_source": "D",
            "current_date": str(published["trade_date"])}


_AKSHARE_QUOTE_COLUMNS = {
    "NAME": ("名称", "name", "NAME"),
    "PRICE": ("最新价", "现价", "price", "PRICE"),
    "PRE_CLOSE": ("昨收", "昨收价", "pre_close", "PRE_CLOSE"),
    "PCT_CHG": ("涨跌幅", "pct_chg", "PCT_CHG", "涨跌幅%"),
    "TIME": ("时间", "更新时间", "time", "TIME"),
}


def _parse_akshare_holding_quotes(
    frame: Optional[pd.DataFrame], codes: set[str],
) -> Optional[pd.DataFrame]:
    from scripts.respi.lcd35.market_quotes import _extract_stock_code6

    if frame is None or frame.empty:
        return None
    code_col = next((c for c in ("代码", "symbol", "ts_code", "TS_CODE") if c in frame), None)
    if code_col is None:
        _trace_diag("AKShare 持仓报价缺少代码列")
        return None
    code6 = frame[code_col].map(_extract_stock_code6)
    tickers = code6.loc[code6.isin(codes)]
    if tickers.empty:
        return None
    result = pd.DataFrame({"TS_CODE": tickers.map(infer_cn_ts_code)})
    defaults = {"NAME": "", "TIME": datetime.now().strftime("%H:%M:%S")}
    for target, candidates in _AKSHARE_QUOTE_COLUMNS.items():
        source = next((col for col in candidates if col in frame), None)
        result[target] = frame.loc[tickers.index, source] if source else defaults.get(target)
    if result["PRICE"].isna().all():
        return None
    return result.reset_index(drop=True)


def fetch_akshare_stock_quotes(stock_codes: set[str]) -> Optional[pd.DataFrame]:
    if not stock_codes:
        return None
    try:
        import akshare as ak
    except ImportError:
        _trace_diag("AKShare 导入失败，无法回退实时持仓快照")
        return None
    for getter_name in ("stock_zh_a_spot", "stock_zh_a_spot_em"):
        getter = getattr(ak, getter_name, None)
        if getter is None:
            continue
        try:
            with _fetch_network_context():
                frame = getter()
        except Exception as exc:  # 外部行情接口异常，切换到另一接口。
            _trace_diag(f"AKShare 股票报价 {getter_name} 失败: {type(exc).__name__}: {exc}")
            continue
        if frame is not None and not frame.empty:
            return _parse_akshare_holding_quotes(frame, stock_codes)
    return None


def fetch_akshare_etf_quotes(etf_code6_set: set[str]) -> Optional[pd.DataFrame]:
    if not etf_code6_set:
        return None
    try:
        import akshare as ak

        with _fetch_network_context():
            frame = ak.fund_etf_spot_em()
        return _parse_akshare_holding_quotes(frame, etf_code6_set)
    except Exception as exc:  # 外部行情接口失败时保留已有股票报价。
        _trace_diag(f"AKShare ETF 报价失败: {type(exc).__name__}: {exc}")
        return None


def append_tushare_fund_daily(
    client: Any, daily_df: Optional[pd.DataFrame], positions: Mapping[str, Any],
    target_trade_date: str,
) -> Optional[pd.DataFrame]:
    if not any(is_etf_code(code) for code in positions):
        return daily_df
    try:
        paginate = getattr(client, "_query_with_pagination", None)
        if callable(paginate):
            funds = paginate("fund_daily", page_limit=FUND_PAGE_LIMIT, trade_date=target_trade_date)
        else:
            funds = client.query("fund_daily", trade_date=target_trade_date)
    except Exception as exc:  # 基金行情失败时保留已取得的股票日线。
        _trace_diag(f"TuShare ETF 日线读取失败 {target_trade_date}: {type(exc).__name__}: {exc}")
        return daily_df
    return merge_lcd_quote_frames(daily_df, funds)


def merge_lcd_quote_frames(
    first: Optional[pd.DataFrame], second: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    if first is None or first.empty:
        return second
    if second is None or second.empty:
        return first
    return pd.concat([first, second], ignore_index=True)


def supplement_live_etf_quotes(positions: dict, quotes: pd.DataFrame) -> pd.DataFrame:
    listed = set(quotes["TS_CODE"])
    missing = {code.split(".")[0] for code in positions.keys() - listed if is_etf_code(code)}
    return merge_lcd_quote_frames(quotes, fetch_akshare_etf_quotes(missing))


def load_lcd_summary_builder() -> Callable[..., Optional[dict]]:
    """优先从项目脚本包导入，兼容部署在独立脚本目录的 LCD。"""
    try:
        from scripts.paper_trade import build_realtime_portfolio_summary_from_quotes
    except ImportError:
        import sys

        for parent in Path(__file__).resolve().parents:
            if (parent / "paper_trade.py").is_file():
                sys.path.insert(0, str(parent))
                break
        from paper_trade import build_realtime_portfolio_summary_from_quotes
    return build_realtime_portfolio_summary_from_quotes


def update_lcd_status_hint(
    state: Any, snapshot: Optional[dict] = None, *, summary_ready: bool = False,
) -> None:
    with state.lock:
        if summary_ready:
            state.status_hint = (snapshot or {}).get("status_hint", "")
        else:
            state.status_hint = get_last_holdings_diag_hint() or "等待行情返回..."


def draw_lcd_status_hint(
    draw: Any, font: Any, text: str, x: int, y: int, width: int, color: tuple[int, ...],
) -> None:
    if not text:
        return
    clipped = text
    while text and draw.textlength(clipped, font=font) > width - 12:
        text = text[:-1]
        clipped = f"{text}…"
    offset = int((width - draw.textlength(clipped, font=font)) / 2)
    draw.text((x + offset, y), clipped, fill=color, font=font)
