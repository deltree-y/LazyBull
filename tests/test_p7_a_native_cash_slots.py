"""共享执行层在替换候选时延续原始现金槽，默认账户保持原形。"""

import pandas as pd

from src.lazybull.v2.core.execution import pending_signal_parse
from src.lazybull.v2.core.execution.buy_execution import _build_residual_pending
from src.lazybull.v2.core.execution.slot_binding import RESERVATION


def test_native_replacement_preserves_original_slot_without_changing_default_shape() -> None:
    first = pd.Timestamp("2000-01-03")
    native_row = {"stock": "A", "weight": 0.2}
    marked_row = {**native_row, RESERVATION: "A/20000103/rebalance/0/0"}
    original = pending_signal_parse._sync_slot_weights_with_signals({"A": 0.3}, [native_row], {})
    changed = pending_signal_parse._sync_slot_weights_with_signals({"A": 0.3}, [marked_row], {})
    assert changed == [{**original[0], RESERVATION: marked_row[RESERVATION]}]
    engine = type(
        "Positions",
        (),
        {
            "positions": {},
            "unfilled_slots": {
                first: {"unfilled_slot_weights": [marked_row], "tranche_idx": 0, "attempts": 1}
            },
        },
    )()
    result = _build_residual_pending(engine, [("B", 1.0)])
    assert result[1] == [{"stock": "B", "weight": 0.2, RESERVATION: marked_row[RESERVATION]}]
