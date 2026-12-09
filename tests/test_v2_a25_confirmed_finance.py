"""用合成资格、日榜与成交核对 A2.5 的边界。"""

import numpy as np
import pandas as pd
import pytest

from scripts.v2_p7.a25_financial_universe import SCORES, preserve_ties, qualify
from scripts.v2_p7.a25_trades import FIN, funding_bridge, rank_slice, weak_names


def flags():
    return pd.DataFrame(
        {
            "other_eligible": [True, True, True, False, False],
            "eligible": [True, False, False, False, False],
            "finance_state": [
                "non_financial",
                "financial",
                "unresolved",
                "financial",
                "non_financial",
            ],
        }
    )


def board(codes, values):
    return pd.DataFrame(
        {
            "ts_code": codes,
            "rank": np.arange(1, len(codes) + 1),
            **{k: np.array(values, dtype=float) for k in SCORES},
        }
    )


def test_only_confirmed_financial_passing_other_gates_enters():
    assert qualify(flags()).tolist() == [True, True, False, False, False]


def test_smaller_buy_amount_is_separate_from_the_return_on_the_stocks():
    effects = funding_bridge(1000, -80, 800, -56)
    assert effects["net_change"] == 24
    assert effects["same_original_amount_effect"] == pytest.approx(10)
    assert effects["different_amount_effect"] == pytest.approx(14)
    assert funding_bridge(0, 0, 800, -56) == {"available": False, "net_change": -56}


def test_five_batch_detail_keeps_unfilled_rank_changes_and_actual_buy_outside_top():
    codes = ["F", "N", "P"]
    names = pd.DataFrame(
        {
            "scope": "rolling",
            "ranking_date": "20240103",
            "stock": codes,
            "old_top": [False, True, False],
            "new_top": [True, False, False],
            "base_rank": [None, 20, 25],
            "new_rank": [19, 21, 26],
        }
    )
    ledger = pd.DataFrame(
        {
            "scope": ["rolling"],
            "ranking_date": ["20240103"],
            "window": ["stress"],
            "arm": ["A2.0"],
            "buy_date": ["20240104"],
            "stock": ["P"],
            "share_bought": [100],
            "buy": [2000.0],
            "net": [-75.0],
        }
    )
    detail = weak_names(ledger, names).set_index("stock")
    assert set(detail.index) == set(codes)
    assert pd.isna(detail.at["F", "new_buy"])
    assert detail.at["P", "base_shares"] == 100 and detail.at["P", "base_net"] == -75


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("finance_state", "unknown"),
        ("finance_state", None),
        ("eligible", True),
        ("other_eligible", None),
    ],
)
def test_invalid_identity_or_original_pool_is_rejected(field, value):
    data = flags().astype({"other_eligible": "boolean", "eligible": "boolean"})
    data.loc[1, field] = value
    with pytest.raises(ValueError):
        qualify(data)


def test_ties_keep_original_order_and_give_entrants_a_deterministic_order():
    before = board(["C", "B", "D"], [3, 3, 1])
    after = board(["Y", "B", "Z", "C", "D", "A"], [3, 3, 4, 3, 1, 3])
    ordered = preserve_ties(after, before)
    assert ordered.ts_code.tolist() == ["Z", "C", "B", "A", "Y", "D"]
    assert ordered["rank"].tolist() == list(range(1, 7))
    assert preserve_ties(after, before.iloc[:0]).ts_code.tolist() == ["Z", "A", "B", "C", "Y", "D"]


@pytest.mark.parametrize("fault", ["missing", "seed", "duplicate"])
def test_a_single_seed_or_identity_mismatch_aborts(fault):
    before = board(["A", "B"], [1, 0])
    after = before.copy()
    if fault == "missing":
        after = after.iloc[:1]
    if fault == "seed":
        after.loc[0, "seed_61"] += 1e-10
    if fault == "duplicate":
        after.loc[1, "ts_code"] = "A"
    with pytest.raises((AssertionError, ValueError)):
        preserve_ties(after, before)


def test_top_twenty_and_fills_outside_the_twenty_have_distinct_records():
    codes = [f"N{i:02d}" for i in range(24)]
    before = board(codes, range(24, 0, -1))
    after = preserve_ties(pd.concat([board(["F"], [99]), before]), before)
    flags = pd.DataFrame({c: "" for c in FIN}, index=[*codes, "F"])
    flags["finance_state"] = ["non_financial"] * 24 + ["financial"]
    row, names = rank_slice(before, after, flags, {"N23"})
    assert (row["entered"], row["left_top"], row["financial_top"]) == (1, 1, 1)
    assert names.loc[names.old_top & ~names.new_top, "stock"].tolist() == ["N19"]
    assert names.loc[~names.old_top & names.new_top, "stock"].tolist() == ["F"]
    assert names.set_index("stock").at["N23", "new_rank"] == 25
    rescue, _ = rank_slice(before.iloc[:0], after, flags, set())
    assert not rescue["comparable"] and rescue["entered"] == 20 and rescue["top_replaced"] is None
