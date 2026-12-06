"""为显式启用预约的宿主传递原始槽身份。"""

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any

RESERVATION = "cash_reservation_id"


def carry_reservation(source: Mapping[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """补位或权重同步可以改候选，预约身份沿用源槽。"""
    if identity := source.get(RESERVATION):
        result[RESERVATION] = identity
    return result


def reservation_scope(engine: Any, identity: str | None) -> AbstractContextManager:
    """未配置研究预约的宿主直接执行原生买入。"""
    scope = getattr(engine, "_cash_reservation_scope", None)
    return nullcontext() if scope is None else scope(identity)


def expire_delayed_reservations(engine: Any, orders: list[Any]) -> None:
    if orders and (release := getattr(engine, "_cash_expire_delayed", None)) is not None:
        release(orders)
