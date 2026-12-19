# -*- coding: utf-8 -*-
"""CLI/Bot 共用的 engine 路由、v2 只读展示与 legacy 回退防呆。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Mapping, Optional

import pandas as pd
import yaml
from loguru import logger

from src.lazybull.common.config import get_shenwan_level
from src.lazybull.data.ensure import ensure_value_day
from src.lazybull.data.fund_market_sync import load_etf_names
from src.lazybull.paper.models import AccountState, Position
from src.lazybull.v2.core.accounting.engine_state import loads_blob
from src.lazybull.v2.hosts.paper.config_adapter import (
    PaperHostError,
    _flatten_grouped_config,
    load_paper_config,
    resolve_engine,
)
from src.lazybull.v2.hosts.paper.factory import create_paper_host, format_host_model_info
from src.lazybull.v2.hosts.paper.host import PaperDayResult
from src.lazybull.v2.hosts.paper.instruction_format import load_display_fund_daily
from src.lazybull.v2.hosts.paper.nav_valuation import published_sleeve_valuation, same_value
from src.lazybull.v2.hosts.paper.performance import load_account_start_date
from src.lazybull.v2.hosts.paper.positions_display import format_positions_overview
from src.lazybull.v2.hosts.paper.positions_mobile import format_mobile_overview
from src.lazybull.v2.hosts.paper.state_store import GENERATION_INFO_KEY, PaperStateStore


def publish_value_model(registry: Path, data_root: Path) -> tuple[Path, Path]:
    """为独立纸面账户发布 WF 收口模型，重试保留用户当前配置和账本。"""
    from src.lazybull import PROJECT_ROOT
    from src.lazybull.v2.common.model_registry import publish_registry
    from src.lazybull.v2.core.signal.ml_signal import MLSignal

    model = MLSignal.from_published(registry)
    paper = data_root / "paper"
    path = paper / "config.yaml"
    if paper.exists() and not path.exists() and any(paper.iterdir()):
        raise ValueError(f"已有账户资料但缺配置 {paper}")
    if path.exists() and load_paper_config(paper).get("value_sleeve_version") != "A2.0":
        raise ValueError(f"目标已有其他账户配置 {path}")
    target = publish_registry(registry, data_root / "models/stock_selection/value")
    paper.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        cfg = yaml.safe_load((PROJECT_ROOT / "configs/paper.yaml").read_text(encoding="utf-8"))
        cfg["extra"]["a20_model_asof"] = model.model_asof
        with TemporaryDirectory(dir=data_root) as temporary:
            staged = Path(temporary) / "config.yaml"
            staged.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            try:
                os.link(staged, path)
            except FileExistsError:
                pass
    if load_paper_config(paper).get("value_sleeve_version") != "A2.0":
        raise ValueError(f"目标账户的价值袖版本错误 {path}")
    return target, path


def resolve_entry_engine(
    paper_root: Optional[Path] = None, *, cli_override: Optional[str] = None
) -> str:
    """所有入口同一解析规则：配置缺省 legacy，CLI 覆盖后仍经闭集校验。"""
    flat = load_paper_config(paper_root)
    if cli_override is not None:
        flat["engine"] = cli_override
    return resolve_engine(flat)


def assert_production_switch_allowed(evidence_dir: Path, *, authorized: bool) -> None:
    """真实 legacy→v2 切换门：门 1/5/6/7/8 全过、技术就绪且用户当时显式授权。"""
    if not authorized:
        raise PaperHostError("真实切换需要用户当时显式授权；隔离影子请使用 T5 驱动")
    status_path = evidence_dir / "closeout_status.json"
    if not status_path.is_file():
        raise PaperHostError(f"真实切换缺收口证据: {status_path}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    gates = status.get("gates") or {}
    failed = [
        name
        for name in ("gate1", "gate5", "gate6", "gate7", "gate8")
        if gates.get(name) != "PASS"
    ]
    if failed:
        raise PaperHostError(f"真实切换门禁未过: {failed}")
    if status.get("verdict") != "READY_FOR_FINAL_AUTHORIZATION":
        raise PaperHostError(f"真实切换收口结论未就绪: {status.get('verdict')!r}")
    statuses = status.get("statuses") or {}
    if statuses.get("technical_conditions_ready") is not True:
        raise PaperHostError("真实切换技术条件未就绪")
    if status.get("blocked_reasons"):
        raise PaperHostError(f"真实切换仍有阻塞项: {status['blocked_reasons']}")


def _resolve_next_requested_day(host: Any, *, today: Optional[str] = None) -> str:
    """`trade-date=next` 统一解析：权威最后处理日的下一交易日；无权威 ⇒ 今日起最近开市日。

    与 legacy `PaperCalendarMixin._resolve_next_requested_trade_date` 同义（上次执行日之后
    的下一个交易日），但 v2 的“上次执行日”取权威快照最后处理日，与 `run_v2_day` 的
    “应从 previous 的下一交易日逐日推进”守卫同源；reset-t0 后无权威时回退到今日起最近开市日。
    """
    last = host.store.get_authority_last_date()
    if last is not None:
        resolved = host._next_trade_date(last)
        if resolved is None:
            raise PaperHostError(f"交易日历未覆盖 {last} 之后的交易日，无法解析 trade-date=next")
        logger.info(f"trade_date=next 解析为上次处理日 {last} 之后的下一个交易日 {resolved}")
        return resolved
    start = today or pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y%m%d")
    for day in host._calendar_strs:
        if day >= start:
            logger.info(f"trade_date=next 无权威处理日，解析为从 {start} 起的最近交易日 {day}")
            return day
    raise PaperHostError(f"交易日历未覆盖 {start} 之后的交易日，无法解析 trade-date=next")


def run_v2_day(
    trade_date: str,
    *,
    paper_root: Optional[Path] = None,
    data_root: Optional[str] = None,
    model_version: Optional[int] = None,
) -> PaperDayResult:
    """run/bot trade 的 v2 入口；未就绪/未真实驱动不得伪装成功。"""
    flat = load_paper_config(paper_root) if model_version is not None else None
    if flat is not None:
        flat["model_version"] = model_version
    host = create_paper_host(store=paper_root, config_flat=flat, data_root=data_root)
    if str(trade_date).strip().lower() == "next":
        trade_date = _resolve_next_requested_day(host)
    if getattr(getattr(host, "signal", None), "model_asof", None):
        from src.lazybull.v2.hosts.paper.daily_assembly import require_market_close

        day = host._correct_trade_date(trade_date)
        previous = host.store.get_authority_last_date()
        if previous is None or day > previous:
            if day <= host.signal.model_asof:
                raise PaperHostError(f"信号日 {day} 必须晚于模型截止 {host.signal.model_asof}")
            if previous is not None and host._next_trade_date(previous) not in (None, day):
                raise PaperHostError(f"应从 {previous} 的下一交易日逐日推进，收到 {day}")
            require_market_close(day, pd.Timestamp.now(tz="Asia/Shanghai"))
            etf_config = getattr(host, "defensive_etf_config", None)
            etf_codes = etf_config.etf_codes() if etf_config is not None else ()
            if etf_codes:
                ensure_value_day(host.panel_store.root, day, etf_codes=etf_codes)
            else:
                ensure_value_day(host.panel_store.root, day)
            host = create_paper_host(store=paper_root, config_flat=flat, data_root=data_root)
    host.run_t1(trade_date)
    result = host.last_day_result
    if result is None or (not result.driven and result.t0_status != "already_run"):
        gaps = [] if result is None or result.readiness is None else result.readiness.gaps
        raise PaperHostError(f"v2 纸面日未真实驱动: {trade_date} readiness={gaps}")
    return result


def format_v2_model_info(
    *, paper_root: Optional[Path] = None, data_root: Optional[str] = None
) -> str:
    """model/bot model 与信号实际加载同源的展示路径。"""
    host = create_paper_host(store=paper_root, data_root=data_root)
    return format_host_model_info(host)


def load_v2_account_state(store: PaperStateStore) -> AccountState:
    """v2 account.json 投影 → legacy 展示值对象；只读，不触发旧 runner/ensure。"""
    raw = store.load_account()
    if raw is None:
        raise PaperHostError(f"v2 账户投影缺失: {store.root_path}")
    positions = {
        code: Position(
            ts_code=code,
            shares=int(position["shares"]),
            buy_price=float(position["buy_price"]),
            buy_cost=float(position["buy_cost"]),
            buy_date=str(position["buy_date"]),
            buy_pnl_price=float(position.get("buy_pnl_price") or 0.0),
            buy_atr_pct=float(position.get("buy_atr_pct") or 0.0),
            status=str(position.get("status") or "持有"),
            notes=str(position.get("notes") or ""),
        )
        for code, position in (raw.get("positions") or {}).items()
    }
    return AccountState(
        cash=float(raw["cash"]), positions=positions, last_update=str(raw["last_update"])
    )


def _load_mark_prices(data_root: Path, trade_date: str) -> Dict[str, float]:
    """读取当日股票与场内基金的估值价，股票行情优先。"""
    day = trade_date.replace("-", "")
    path = data_root / "clean" / "daily" / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"
    if not path.is_file():
        raise PaperHostError(f"v2 持仓展示行情缺失: {path}")
    frame = pd.read_parquet(path, columns=["ts_code", "close", "pre_close"])
    funds = load_display_fund_daily(data_root, day)
    return {**_mark_prices_from_frame(funds), **_mark_prices_from_frame(frame)}


def _mark_prices_from_frame(frame: pd.DataFrame) -> Dict[str, float]:
    """优先使用收盘价，缺失时使用昨收。"""
    prices: Dict[str, float] = {}
    for record in frame.to_dict("records"):
        for column in ("close", "pre_close"):
            value = pd.to_numeric(record.get(column), errors="coerce")
            if pd.notna(value) and float(value) > 0:
                prices[str(record["ts_code"])] = float(value)
                break
    return prices


_SHENWAN_LEVEL_LABELS = {"l1": "申万一级", "l2": "申万二级", "l3": "申万三级"}


def _etf_category_label(ts_code: str, etf_names: Mapping[str, str]) -> Optional[str]:
    code, _, suffix = ts_code.upper().partition(".")
    name = etf_names.get(ts_code, "")
    is_fund = (
        ts_code in etf_names
        or (suffix == "SH" and code.startswith(("50", "51", "52", "56", "58")))
        or (suffix == "SZ" and code.startswith(("15", "16", "18")))
    )
    if not is_fund:
        return None
    if "债" in name or ts_code in ("511260.SH", "511010.SH"):
        return "国债ETF"
    if "黄金" in name or ts_code in ("518880.SH", "159934.SZ", "159937.SZ", "518800.SH"):
        return "黄金ETF"
    return "场内ETF"


def _load_stock_names(data_root: Path) -> Dict[str, str]:
    """读取证券中文名，clean/stock_basic 优先。"""
    etf_names = load_etf_names(data_root)
    path = data_root / "clean" / "stock_basic.parquet"
    if not path.is_file():
        logger.warning(f"v2 持仓展示缺少股票基础信息，名称列降级为 -: {path}")
        return etf_names
    frame = pd.read_parquet(path, columns=["ts_code", "name"])
    return {**etf_names, **_collect_names(frame, "name")}


def _collect_names(frame: pd.DataFrame, column: str) -> Dict[str, str]:
    """两列帧 → {ts_code: 中文名}；空白值跳过（展示层统一降级为 ``-``）。"""
    names: Dict[str, str] = {}
    for record in frame[["ts_code", column]].to_dict("records"):
        name = record.get(column)
        if isinstance(name, str) and name.strip():
            names[str(record["ts_code"])] = name.strip()
    return names


def _load_pit_industries(data_root: Path, day: str, level: str) -> Dict[str, str]:
    """当日 PIT 行业区间（in_date ≤ T < out_date）→ 中文名；文件缺失返回空表。"""
    path = data_root / "clean" / "sw_industry_pit.parquet"
    column = f"{level}_name"
    if not path.is_file():
        return {}
    frame = pd.read_parquet(path)
    if column not in frame.columns or "in_date" not in frame.columns:
        logger.warning(f"PIT 行业表缺少 {column}/in_date，跳过: {path}")
        return {}
    in_day = frame["in_date"].astype("string").str.replace("-", "", regex=False).str[:8]
    visible = in_day.notna() & in_day.le(day)
    if "out_date" in frame.columns:
        out_day = frame["out_date"].astype("string").str.replace("-", "", regex=False).str[:8]
        visible &= frame["out_date"].isna() | out_day.gt(day).fillna(False)
    active = frame.loc[visible.fillna(False)].sort_values("in_date", kind="stable")
    return _collect_names(active.drop_duplicates("ts_code", keep="last"), column)


def _load_industries(data_root: Path, trade_date: str) -> tuple[Dict[str, str], str]:
    """按模型行业口径（industry.shenwan_level）取申万中文名。

    优先当日 PIT 行业区间（覆盖更全、与模型行业中性化同源），缺档回退生产快照
    ``raw/shenwan_industry.parquet``；两处都缺的个股展示为 ``-``，不做兜底推算。
    """
    level = get_shenwan_level()
    label = _SHENWAN_LEVEL_LABELS.get(level, "申万二级")
    from src.lazybull.data.sw_views import pinned_display

    stamp = trade_date.replace("-", "")
    try:
        projection = pinned_display(data_root, stamp)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(f"v2 持仓展示申万 {stamp} 不可用: {exc}")
        label = f"{label}（不可用）"
        projection = pd.DataFrame(columns=["ts_code", f"{level}_name"])
    if projection is not None:
        industries = _collect_names(projection, f"{level}_name")
    else:
        industries = _legacy_industries(data_root, stamp, level)
    etf_names = load_etf_names(data_root)
    for code in etf_names.keys() - industries.keys():
        industries[code] = _etf_category_label(code, etf_names) or "场内ETF"
    return industries, label


def _legacy_industries(data_root: Path, day: str, level: str) -> Dict[str, str]:
    column = f"sw_{level}"
    path = data_root / "raw" / "shenwan_industry.parquet"
    industries: Dict[str, str] = {}
    if not path.is_file():
        logger.warning(f"v2 持仓展示缺少申万行业快照，行业列降级为 -: {path}")
    else:
        frame = pd.read_parquet(path)
        if column not in frame.columns:
            logger.warning(f"申万行业快照缺少 {column} 列，行业列降级为 -: {path}")
        else:
            industries = _collect_names(frame, column)
    industries.update(_load_pit_industries(data_root, day, level))
    return industries


def format_v2_positions(
    trade_date: str,
    *,
    store: PaperStateStore,
    data_root: Optional[Path] = None,
    mobile: bool = False,
) -> str:
    """v2 持仓只读展示；钉钉视图额外查询同期指数点位。"""
    account = load_v2_account_state(store)
    root = data_root or store.root_path.parent
    day = trade_date.replace("-", "")
    config = _flatten_grouped_config(store.load_config() or {})
    prices, total = _value_v2_positions(store, account, config, root, day)
    stock_names = _load_stock_names(root)
    if mobile:
        return format_mobile_overview(
            day=day,
            account=account,
            prices=prices,
            stock_names=stock_names,
            total_value=total,
            initial_capital=float(config.get("initial_capital") or 0.0),
            start_date=load_account_start_date(store, config),
        )
    industries, industry_label = _load_industries(root, account.last_update or day)
    for code in account.positions.keys() - industries.keys():
        if category := _etf_category_label(code, {}):
            name = stock_names.get(code, "")
            industries[code] = _etf_category_label(code, {code: name}) or category
    return format_positions_overview(
        trade_date=trade_date,
        account=account,
        prices=prices,
        total_value=total,
        stock_names=stock_names,
        industries=industries,
        industry_label=industry_label,
    )


def _value_v2_positions(
    store: PaperStateStore, account: AccountState, config: Mapping[str, Any], root: Path, day: str
) -> tuple[Dict[str, float], float]:
    """估值复用当日完整代；查询之后的日期时沿用发布估值补缺。"""
    receipt = {}
    if config.get("value_sleeve_version") == "A2.0":
        authority = assert_complete_generation(store)
        receipt = published_account_day(store.root_path, None, account.last_update, authority)
        if day < account.last_update:
            raise PaperHostError(f"当前持仓于 {account.last_update} 发布，无法用于 {day} 估值")
    marks = receipt.get("mark_prices")
    if marks is not None and day == receipt.get("trade_date"):
        prices = marks
    else:
        prices = {**(marks or {}), **_load_mark_prices(root, day)}
    total = account.get_total_value(prices)
    if day == receipt.get("trade_date") and not same_value(total, receipt.get("nav")):
        raise PaperHostError(f"持仓总资产与当日发布金额不符 {day}")
    return prices, total


def assert_legacy_rollback_allowed(store: PaperStateStore) -> None:
    """存在 v2 快照时，legacy 只接受经双向校验的回滚清单，禁止陈旧账户直接接回。"""
    raw = store.load_engine_state_blob()
    if raw is None:
        return
    path = store.state_path / "rollback_manifest.json"
    if not path.is_file():
        raise PaperHostError("检测到 v2 权威快照但无 D11 回滚清单，拒绝 legacy 直接接回")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    current_hash = hashlib.sha256(raw).hexdigest()
    account_path = store.state_path / "account.json"
    account_hash = (
        hashlib.sha256(account_path.read_bytes()).hexdigest() if account_path.is_file() else None
    )
    if manifest.get("validated") is not True or manifest.get("engine_state_sha256") != current_hash:
        raise PaperHostError("D11 回滚清单缺失/身份不符，拒绝 legacy 接回陈旧状态")
    account = json.loads(account_path.read_text(encoding="utf-8")) if account_path.is_file() else {}
    rollback_date = str(manifest.get("rollback_date") or "")
    current_date = str(account.get("last_update") or "")
    if current_date == rollback_date and manifest.get("account_sha256") == account_hash:
        return
    continued = current_date > rollback_date and any(
        store.check_run_exists(kind, current_date) for kind in ("t0", "t1")
    )
    if not continued:
        raise PaperHostError("D11 回滚账户哈希不符，且后续日期缺 legacy 运行标记")


def assert_complete_generation(store: PaperStateStore) -> dict:
    """远端/树莓派只读完整代守卫；legacy 无 v2 快照时保持原读取行为。"""
    raw = store.load_engine_state_blob()
    if raw is None:
        return {}
    blob = loads_blob(raw)
    generation = blob.get(GENERATION_INFO_KEY) or {}
    day = generation.get("trade_date")
    kind = generation.get("run_kind")
    if kind not in ("t0", "t1") or not day or not store.check_run_exists(kind, str(day)):
        raise PaperHostError(
            f"v2 半提交代禁止只读发布: trade_date={day!r} run_kind={kind!r}"
        )
    return {
        "trade_date": day,
        **published_sleeve_valuation(generation, blob["fields"], blob.get("defensive_etf_state")),
    }


def assert_complete_generation_at(paper_root: Path, smb_reader: Any = None) -> dict:
    """树莓派调用便利层：只读装配，不创建目录。"""
    store = PaperStateStore(
        root_path=str(paper_root), smb_reader=smb_reader, create_layout=False
    )
    return assert_complete_generation(store)


def published_account_day(
    paper: Path, reader: Any, day: str, authority: Optional[dict] = None,
) -> dict[str, Any]:
    """核对账户当日投影对应的完整发布记录。"""
    for kind in ("t1", "t0"):
        relative = f"runs/{kind}_{day}.json"
        try:
            record = (reader.read_json(relative) if reader is not None
                      else json.loads((paper / relative).read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue
        if (record.get("engine") != "v2" or record.get("value_sleeve_version") != "A2.0"
                or record.get("run_kind") != kind or record.get("trade_date") != day):
            raise ValueError(f"A2.0 账户投影与运行记录不一致 {relative}")
        if authority and authority.get("trade_date") == day:
            return {**authority, **record}
        return record
    raise ValueError(f"A2.0 纸面账户 {day} 的运行记录尚未发布")


def load_display_nav(storage: Any, paper: Path | str, reader: Any) -> Optional[pd.DataFrame]:
    """读到最新完整日才更新收益曲线，处理远端不同文件可能分别命中缓存的情况。"""
    import math

    nav = storage.load_all_nav()
    if nav is None or nav.empty:
        return nav
    config = storage.load_config()
    if config is None and reader is not None:
        raise ValueError("远端账户配置尚不可读")
    if _flatten_grouped_config(config or {}).get("value_sleeve_version") == "A2.0":
        last = nav.iloc[-1]
        record = published_account_day(Path(paper), reader, str(last["trade_date"]))
        total, published = float(last["total_value"]), float(record["nav"])
        if not math.isclose(total, published, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"净值投影与当日发布金额不符 {record['trade_date']}")
    return nav
