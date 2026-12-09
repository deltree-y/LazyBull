"""用合成买单检验同状态换榜与同榜换状态的方向。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a20_weak_periods import compare_buy_orders


@pytest.mark.parametrize(
    ("old", "board", "state", "new", "cause"),
    [
        (0, 31, 0, 14, "board"),
        (31, 0, 14, 0, "board"),
        (0, 0, 31, 14, "state"),
        (31, 14, 0, 0, "state"),
        (0, 31, 14, 14, "either"),
        (31, 0, 0, 0, "either"),
        (0, 0, 0, 14, "both_changes_required"),
        (31, 14, 14, 0, "both_changes_required"),
        (31, 0, 0, 14, "both_filled"),
        (0, 31, 14, 0, "neither_filled"),
    ],
)
def test_four_way_membership(old: int, board: int, state: int, new: int, cause: str) -> None:
    amounts = pd.DataFrame({"00": [old], "04": [board], "40": [state], "44": [new]})
    row = compare_buy_orders(amounts).iloc[0]
    assert row.switch_case == cause
    assert row.order_amount_effect + row.state_amount_effect == new - old


def test_identifiable_order_and_state_amounts() -> None:
    amounts = pd.DataFrame({"00": [100, 100], "04": [50, 100], "40": [100, 50], "44": [50, 50]})
    result = compare_buy_orders(amounts)
    assert result.order_amount_effect.tolist() == [-50, 0]
    assert result.state_amount_effect.tolist() == [0, -50]


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -1])
def test_invalid_buy_amount(invalid: float) -> None:
    with pytest.raises(ValueError, match="非负"):
        compare_buy_orders(pd.DataFrame({"00": [invalid], "04": [0], "40": [0], "44": [1]}))
