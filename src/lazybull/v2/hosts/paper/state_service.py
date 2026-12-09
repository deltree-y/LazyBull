# -*- coding: utf-8 -*-
"""v2 权威纸面状态的手工调整/重置服务；投影只由快照确定性重建。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.lazybull.v2.core.accounting.engine_state import (
    dumps_blob,
    loads_blob,
    state_from_blob,
    state_to_blob,
)
from src.lazybull.v2.hosts.paper.adjustment_rules import apply_adjustment
from src.lazybull.v2.hosts.paper.config_adapter import PaperHostError
from src.lazybull.v2.hosts.paper.factory import create_paper_host
from src.lazybull.v2.hosts.paper.state_store import (
    GENERATION_INFO_KEY,
    PaperStateStore,
    build_account_projection,
)
from src.lazybull.v2.hosts.paper.write_lock import WRITE_LOCK_FILENAME


def _load_state(store: PaperStateStore):  # noqa: ANN202
    raw = store.load_engine_state_blob()
    if raw is None:
        raise PaperHostError("v2 adjust 需要权威 engine_state.bin；请先完成账户迁移")
    blob = loads_blob(raw)
    return blob, state_from_blob(blob)


def _commit_state(
    store: PaperStateStore,
    blob: Mapping[str, Any],
    state: Any,
    *,
    trade_date: str,
    data_root: Optional[str],
    host: Any = None,
) -> Dict[str, Any]:
    generation = dict(blob.get(GENERATION_INFO_KEY) or {})
    if not generation.get("trade_date"):
        raise PaperHostError("权威快照缺 paper_generation，拒绝手工调整后失去恢复身份")
    new_blob = state_to_blob(state)
    new_blob[GENERATION_INFO_KEY] = generation
    store._atomic_write_bytes(store.state_path / "engine_state.bin", dumps_blob(new_blob))
    # 人工调整就是经授权的显式修复：先由权威快照重投影，再执行完整代检查/队列重建。
    store.repair_projections()
    if host is None:
        host = create_paper_host(store=store, data_root=data_root)
    host._ensure_generation_complete(str(generation["trade_date"]))
    # 投影日期必须取权威「最后处理日」，不能用操作日期（trade_date）：
    # reset-t0 传入的是当天（如 20261209），而权威 portfolio_values 可能停在更早的
    # 业务日（如 20261102）；写成更晚日期会让下一次 check_consistency 判定
    # "投影晚于权威（冲突形态）" 并 fail-fast，使日跑永久无法推进。
    authority_date = store.get_authority_last_date() or ""
    account = build_account_projection(state.current_capital, state.positions, authority_date)
    store._atomic_write_json(store.state_path / "account.json", account)
    return account


def adjust_v2_account(
    store: PaperStateStore,
    *,
    command: str,
    trade_date: str,
    values: Mapping[str, Any],
    data_root: Optional[str] = None,
    host: Any = None,
) -> Dict[str, Any]:
    """持整日写锁修改权威状态并重建全部投影；第二写入者 fail-fast。"""
    with store.write_lock():
        blob, state = _load_state(store)
        apply_adjustment(state, command=command, trade_date=trade_date, values=values)
        return _commit_state(
            store, blob, state, trade_date=trade_date, data_root=data_root, host=host
        )


def reset_v2_t0(
    store: PaperStateStore, *, trade_date: str, data_root: Optional[str] = None
) -> Dict[str, Any]:
    """清空最近 T0 及延迟队列，不重置账户现金/持仓；随后由权威快照重投影。"""
    with store.write_lock():
        blob, state = _load_state(store)
        if state.pending_signals:
            latest = max(state.pending_signals)
            del state.pending_signals[latest]
        state.pending_condition_sells = {}
        state.pending_stop_loss_sells = {}
        if state.pending_order_manager is not None:
            state.pending_order_manager["pending_orders"] = {}
        return _commit_state(store, blob, state, trade_date=trade_date, data_root=data_root)


def _remove_account_entry(entry: Path, label: str, removed: List[str]) -> None:
    """删除单个账户产物（目录递归），并登记相对标签。"""
    if entry.is_dir():
        shutil.rmtree(entry)
        removed.append(f"{label}/{entry.name}/")
    else:
        entry.unlink()
        removed.append(f"{label}/{entry.name}")


def reset_v2_account(store: PaperStateStore) -> Dict[str, Any]:
    """清空账户全部状态，恢复为空白账户：下一次 run 的 ``--trade-date`` 即新的 T0 起点。

    与 :func:`reset_v2_t0` 的区别：后者只清未执行的信号/延迟订单队列，**保留权威
    ``portfolio_values`` 与历史**，因此仍受「逐日推进」约束；本函数删除权威快照
    ``engine_state.bin`` 与全部派生产物，使 ``get_authority_last_date()`` 回到
    ``None``，从而可以任意选一个业务日作为新的起点重新开始。

    保留：``config.yaml``、写锁文件 ``.write.lock``、以及账户目录之外的一切
    （``raw/`` / ``models/`` / ``features/`` 均不动）。远端只读模式拒绝执行。

    Returns:
        ``{"removed": [相对标签...], "count": N}``（供日志与审计登记）。
    """
    if store._is_remote:
        raise PaperHostError("远端只读模式不支持重建账户")
    removed: List[str] = []
    with store.write_lock():
        for entry in sorted(store.state_path.iterdir()):
            if entry.name == WRITE_LOCK_FILENAME:
                continue  # 本线程正持有，删除会让后续 release 失败
            _remove_account_entry(entry, "state", removed)
        for label, path in (
            ("trades", store.trades_path),
            ("nav", store.nav_path),
            ("runs", store.runs_path),
            ("pending_buys", store.pending_buys_path),
            ("pending_sells", store.pending_sells_path),
            ("instructions", store.instructions_path),
        ):
            for entry in sorted(path.iterdir()):
                _remove_account_entry(entry, label, removed)
    return {"removed": removed, "count": len(removed)}
