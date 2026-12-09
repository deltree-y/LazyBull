"""A2.0 与 A2.4 弱周期研究的四种原生买单对照。"""

import numpy as np
import pandas as pd


def compare_buy_orders(amounts: pd.DataFrame) -> pd.DataFrame:
    """分解同股同日的成交金额，以及只在一份历史账中成交的原因。

    两位列名的首位表示已有账户状态，末位表示当日日榜，0 和 4 分别代表
    A2.0 和 A2.4。每一项金额均来自原生撮合，零代表未买。换榜与换状态的
    金额效应在两种切换顺序上各取一半，保留名次与账户状态共同决定成交的情况。
    """
    corners = amounts[["00", "04", "40", "44"]]
    if not np.isfinite(corners.to_numpy()).all() or (corners < 0).any().any():
        raise ValueError("四份买单须使用有限且非负的原生成交金额")
    old, new = corners["00"], corners["44"]
    board_change, state_change = corners["04"], corners["40"]
    board_effect = ((board_change - old) + (new - state_change)) / 2
    state_effect = ((state_change - old) + (new - board_change)) / 2

    old_fill, new_fill = old.gt(0), new.gt(0)
    with_board, with_state = board_change.gt(0), state_change.gt(0)
    cause = np.select(
        [
            old_fill & new_fill,
            ~old_fill & ~new_fill,
            with_board.eq(new_fill) & with_state.eq(old_fill),
            with_board.eq(old_fill) & with_state.eq(new_fill),
            with_board.eq(new_fill) & with_state.eq(new_fill),
        ],
        ["both_filled", "neither_filled", "board", "state", "either"],
        default="both_changes_required",
    )
    return amounts.assign(
        order_amount_effect=board_effect, state_amount_effect=state_effect, switch_case=cause
    )
