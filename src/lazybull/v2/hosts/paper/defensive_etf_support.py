"""纸面双桶装配、投影、指令和完整代恢复。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from src.lazybull.data.fund_market_sync import check_etf_readiness, load_etf_quotes
from src.lazybull.v2.core.accounting.defensive_etf_book import (
    DEFENSIVE_ETF_STATE_KEY,
    DefensiveEtfCoordinator,
    attach_defensive_etf_coordinator,
    authority_pvs_from_blob_dict,
    defensive_etf_enabled,
    joint_account_from_blob_dict,
)
from src.lazybull.v2.core.accounting.engine_state import (
    dumps_blob, export_state, loads_blob, state_to_blob,
)
from src.lazybull.v2.core.accounting.nav import cached_position_price
from src.lazybull.v2.hosts.paper.adjustment_rules import apply_adjustment
from src.lazybull.v2.hosts.paper.config_adapter import DefensiveEtfConfig, PaperHostError
from src.lazybull.v2.hosts.paper.instruction_projection import (
    INSTRUCTION_COLUMNS,
    _merge_instruction_rows,
    inject_instruction_shares,
)
from src.lazybull.v2.hosts.paper.nav_valuation import published_sleeve_valuation
from src.lazybull.v2.hosts.paper.state_store import (
    GENERATION_INFO_KEY,
    TRADES_COLUMNS,
    build_account_projection,
)


def configure_paper_etf(host: Any, config: Any, total_initial_capital: Optional[float]) -> None:
    host.defensive_etf_config = config if defensive_etf_enabled(config) else DefensiveEtfConfig()
    default_initial = host.engine_kwargs.get("initial_capital", host.trading_config.initial_capital)
    host.total_initial_capital = float(
        default_initial if total_initial_capital is None else total_initial_capital
    )
    host._active_etf_coord = None


def apply_etf_readiness_gate(host: Any, corrected: str, assembly: Any) -> None:
    if not host.defensive_etf_config.enabled:
        return
    idx = host._calendar_strs.index(corrected)
    prev_day = host._calendar_strs[idx - 1] if idx else None
    gaps = check_etf_readiness(
        host.panel_store.root, host.defensive_etf_config.etf_codes(), corrected, prev_day
    )
    if gaps:
        assembly.readiness.gaps.extend(gaps)
        assembly.readiness.ok = False


def saved_etf_state(raw_blob: Optional[bytes]) -> Optional[Dict[str, Any]]:
    return loads_blob(raw_blob).get(DEFENSIVE_ETF_STATE_KEY) if raw_blob is not None else None


def validate_saved_etf_mode(host: Any, blob: Mapping[str, Any]) -> None:
    saved = blob.get(DEFENSIVE_ETF_STATE_KEY)
    if not host.defensive_etf_config.enabled and saved is not None:
        raise PaperHostError("现有账户含 ETF 子桶，禁止关闭 defensive_etf 后静默丢弃持仓")
    if host.defensive_etf_config.enabled and saved is None and blob["fields"]["portfolio_values"]:
        raise PaperHostError(
            "现有账户快照为纯股票单桶历史，禁止在未执行 reset-account 或状态迁移前"
            "直接开启 defensive_etf"
        )


def attach_paper_etf_coordinator(
    host: Any, stock_engine: Any, corrected: str
) -> Optional[DefensiveEtfCoordinator]:
    host._active_etf_coord = None
    raw = host.store.load_engine_state_blob()
    blob = loads_blob(raw) if raw is not None else None
    if blob is not None:
        validate_saved_etf_mode(host, blob)
    if not host.defensive_etf_config.enabled:
        return None
    quotes = load_etf_quotes(
        host.panel_store.root, host.defensive_etf_config.etf_codes(), end_date=corrected
    )
    coord = DefensiveEtfCoordinator(host.defensive_etf_config, host.total_initial_capital, quotes)
    if blob is not None and DEFENSIVE_ETF_STATE_KEY in blob:
        try:
            coord.restore_state_dict(blob[DEFENSIVE_ETF_STATE_KEY])
        except (KeyError, TypeError, ValueError) as exc:
            raise PaperHostError(f"纸面 ETF 快照恢复失败（{corrected}）: {exc}") from exc
    attach_defensive_etf_coordinator(stock_engine, coord)
    host._active_etf_coord = coord
    return coord


def stock_instruction_frame(host: Any, frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """读取盘上既有指令时隔离 ETF 行，避免进入股票份额固化。"""
    if frame is None or not host.defensive_etf_config.enabled:
        return frame
    return frame.loc[~frame["ts_code"].isin(host.defensive_etf_config.etf_codes())]


def remove_stale_etf_frame(host: Any, date: str, frame: Optional[pd.DataFrame]) -> bool:
    """清除 reset-t0 后只剩旧 ETF 行的次日指令文件，调用方持有纸面写锁。"""
    if frame is None or frame.empty or not host.defensive_etf_config.enabled:
        return False
    if not frame["ts_code"].isin(host.defensive_etf_config.etf_codes()).all():
        return False
    path = host.store.instructions_path / f"{date}.parquet"
    path.unlink(missing_ok=True)
    return True


def _merge_joint_frame(
    stock_frame: Optional[pd.DataFrame], etf_rows: List[Dict[str, Any]]
) -> pd.DataFrame:
    stock_rows = [] if stock_frame is None else stock_frame.to_dict("records")
    rows = _merge_instruction_rows(stock_rows, etf_rows)
    etf_codes = {row["ts_code"] for row in etf_rows}
    rows.sort(key=lambda row: (row["action"] != "sell", row["ts_code"] not in etf_codes))
    return pd.DataFrame(rows, columns=INSTRUCTION_COLUMNS)


def build_joint_instructions_and_blob(
    host: Any, stock_engine: Any, corrected: str, corrected_ts: pd.Timestamp
) -> Tuple[Optional[pd.DataFrame], Optional[str], Dict[str, Any]]:
    coord = host._active_etf_coord
    if coord is None:
        if saved_etf_state(host.store.load_engine_state_blob()) is not None:
            raise PaperHostError("现有账户含 ETF 子桶，禁止生成纯股票快照")
        frame, instructions_date = host._build_instructions(stock_engine, corrected, corrected_ts)
    else:
        closes = host._close_prices_at(stock_engine.price_data_cache, corrected)
        delta, etf_rows = coord.preview_t0_plan(stock_engine, corrected, corrected_ts, closes)
        frame, instructions_date = host._build_instructions(
            stock_engine, corrected, corrected_ts, capital_delta=delta
        )
    blob = state_to_blob(export_state(stock_engine))
    if host.schedule_mode != "replay":
        inject_instruction_shares(blob, frame)
    if coord is not None:
        if instructions_date is not None and etf_rows:
            frame = _merge_joint_frame(frame, etf_rows)
        coord.pending_instruction_rows = {}
        if instructions_date is not None and frame is not None:
            # JSON 形态的行直接保留 Python 浮点，恢复时不能舍入权重。
            coord.pending_instruction_rows[instructions_date] = frame.to_dict("records")
        blob[DEFENSIVE_ETF_STATE_KEY] = coord.export_state_dict()
    return frame, instructions_date, blob


def project_etf_trade_row(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: record[column] for column in TRADES_COLUMNS}


def build_joint_day_projections(
    host: Any, stock_engine: Any, blob: Mapping[str, Any], corrected: str,
    day_stock_trades: List[Dict[str, Any]],
) -> Tuple[
    Dict[str, Any], List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[float],
    Dict[str, Dict[str, Any]],
]:
    cash, positions = joint_account_from_blob_dict(blob, stock_engine)
    account = build_account_projection(cash, positions, corrected)
    stock_rows = [host._project_trade_row(record) for record in day_stock_trades]
    etf = blob.get(DEFENSIVE_ETF_STATE_KEY)
    if etf is None:
        nav_row = host._project_nav_row(stock_engine, corrected, day_stock_trades)
        values = stock_engine.portfolio_values
        return account, stock_rows, nav_row, _last_value(values), positions
    trade_rows = [project_etf_trade_row(rec) for rec in etf["day_trades"]] + stock_rows
    pv = etf["joint_portfolio_values"][-1]
    nav_row = None
    if host._include_nav(trade_rows):
        nav_row = host._build_nav_row(pv, float(etf["total_initial_capital"]), corrected)
    return account, trade_rows, nav_row, float(pv["portfolio_value"]), positions


def build_run_record(
    host: Any, blob: Mapping[str, Any], corrected: str, run_kind: str, t0_status: str,
    orders: list, trade_rows: list, pending_buys: list, pending_sells: list,
    nav_value: Optional[float],
) -> Dict[str, Any]:
    return {
        "trade_date": corrected,
        **published_sleeve_valuation(
            blob[GENERATION_INFO_KEY], blob["fields"], blob.get(DEFENSIVE_ETF_STATE_KEY)
        ),
        "engine": host.engine_mode,
        "run_kind": run_kind,
        "t0_status": t0_status,
        "buy_price_type": host.trading_config.buy_price,
        "sell_price_type": host.trading_config.sell_price,
        "instructions_count": len(orders),
        "orders_count": len(orders),
        "fills_count": len(trade_rows),
        "pending_buys_count": len(pending_buys),
        "pending_sells_count": len(pending_sells),
        "nav": nav_value,
        "timestamp": pd.Timestamp.now().isoformat(),
    }


def dump_day_blob(blob: Dict[str, Any], run_record: Dict[str, Any]) -> bytes:
    etf = blob.get(DEFENSIVE_ETF_STATE_KEY)
    if etf is not None:
        etf["run_record"] = run_record
    return dumps_blob(blob)


def collect_engine_fill_identities(
    host: Any, stock_engine: Any, trade_start: int
) -> List[Tuple[str, str, int, float]]:
    keys = [
        host._fill_identity_from_record(record) for record in stock_engine.trades[trade_start:]
    ]
    if host._active_etf_coord is not None:
        keys.extend(host._fill_identity(row) for row in host._active_etf_coord.day_trades)
    return sorted(keys)


def expected_etf_trade_rows_from_blob(
    raw_blob: Optional[bytes], date_str: str
) -> List[Dict[str, Any]]:
    etf = saved_etf_state(raw_blob)
    if etf is None:
        return []
    return [
        project_etf_trade_row(rec) for rec in etf["day_trades"] if rec["trade_date"] == date_str
    ]


def nav_inputs_from_blob(
    host: Any, raw_blob: Optional[bytes], state: Any
) -> Tuple[Dict[str, Any], float]:
    etf = saved_etf_state(raw_blob)
    if etf is not None:
        return etf["joint_portfolio_values"][-1], float(etf["total_initial_capital"])
    initial = host.engine_kwargs.get("initial_capital")
    if initial is None:
        raise PaperHostError(
            "engine_kwargs 缺 initial_capital（半提交恢复重建当日 nav 行需要），拒绝继续"
        )
    return state.portfolio_values[-1], float(initial)


def restored_etf_instructions_from_blob(
    raw_blob: Optional[bytes], instructions_date: str
) -> Optional[pd.DataFrame]:
    etf = saved_etf_state(raw_blob)
    if etf is None:
        return None
    rows = etf["pending_instruction_rows"].get(instructions_date)
    if rows is None:
        return None
    missing = [column for row in rows for column in INSTRUCTION_COLUMNS if column not in row]
    if missing:
        raise PaperHostError(f"ETF 权威指令行缺少列: {sorted(set(missing))}")
    return pd.DataFrame(rows, columns=INSTRUCTION_COLUMNS)


def _last_value(values: Any) -> Optional[float]:
    return float(values[-1]["portfolio_value"]) if values else None


def readback_positions_and_nav(
    raw_blob: Optional[bytes], state: Optional[Any]
) -> Tuple[Mapping[str, Dict[str, Any]], Optional[float]]:
    if state is None:
        return {}, None
    blob = loads_blob(raw_blob) if raw_blob is not None else None
    _, positions = joint_account_from_blob_dict(blob, state)
    return positions, _last_value(authority_pvs_from_blob_dict(blob, state))


def adjust_etf_position(
    etf: Dict[str, Any], command: str, trade_date: str, values: Mapping[str, Any]
) -> None:
    """复用手工持仓公式，并强制维持 ETF 现金和整手物理约束。"""
    working = SimpleNamespace(current_capital=float(etf["cash"]), positions=etf["lots"])
    if command in ("update-position", "add-shares"):
        shares = int(values["shares"])
        if shares <= 0 or shares != values["shares"] or shares % etf["lot_size"]:
            raise PaperHostError(f"ETF 持仓调整须使用正整数整手份额: {values['shares']!r}")
    apply_adjustment(working, command=command, trade_date=trade_date, values=values)
    if working.current_capital < 0.0:
        raise PaperHostError("ETF 持仓调整后现金不足")
    etf["cash"] = working.current_capital


def _cached_market_value(positions: Mapping[str, Dict[str, Any]]) -> float:
    return sum(int(lot["shares"]) * cached_position_price(lot) for lot in positions.values())


def sync_adjusted_valuation(etf: Dict[str, Any], state: Any) -> Dict[str, Any]:
    """手工变更时同步权威股票估值与联合估值，保持原业务日。"""
    stock_cash, etf_cash = float(state.current_capital), float(etf["cash"])
    stock_mkt = _cached_market_value(state.positions)
    etf_mkt = _cached_market_value(etf["lots"])
    state.portfolio_values[-1].update(
        capital=stock_cash, market_value=stock_mkt, portfolio_value=stock_cash + stock_mkt,
    )
    pv = etf["joint_portfolio_values"][-1]
    pv.update(
        stock_cash=stock_cash, stock_market_value=stock_mkt, stock_value=stock_cash + stock_mkt,
        etf_cash=etf_cash, etf_market_value=etf_mkt, etf_value=etf_cash + etf_mkt,
        capital=stock_cash + etf_cash, market_value=stock_mkt + etf_mkt,
        portfolio_value=(stock_cash + etf_cash) + (stock_mkt + etf_mkt),
    )
    return pv


def refresh_run_valuation(blob: Mapping[str, Any], record: Dict[str, Any]) -> Dict[str, Any]:
    """手工调整同一业务日时，保留发布身份与成交信息，同步该代估值。"""
    etf = blob[DEFENSIVE_ETF_STATE_KEY]
    return {
        **record,
        **published_sleeve_valuation(blob[GENERATION_INFO_KEY], blob["fields"], etf),
        "nav": float(etf["joint_portfolio_values"][-1]["portfolio_value"]),
    }
