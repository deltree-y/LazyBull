"""E4-A 仅用注入客户端验证分页、取数与代码转换。"""

import pandas as pd
import pytest
import requests

from scripts.v2_p7.e4a_sw_mapping import (
    CODE_FIELDS,
    MEMBER_FIELDS,
    SourceConflict,
    normalize_codes,
    resolve_members,
)
from scripts.v2_p7.e4a_sw_source import CollectionError, fetch_snapshot

CODE_ROWS = [
    ["SW2021", "10000", "L1", "甲一级", "801001.SI"],
    ["SW2021", "10100", "L2", "甲二级", "801111.SI"],
    ["SW2021", "10101", "L3", "甲三级", "850531.SI"],
]
MEMBER = [
    "801001.SI",
    "甲一级",
    "801111.SI",
    "甲二级",
    "850531.SI",
    "甲三级",
    "920001.BJ",
    "甲股",
    "20260101",
    None,
    "Y",
]


def clock() -> pd.Timestamp:
    return pd.Timestamp("2026-12-19T10:00:00+08:00")


class Client:
    def __init__(self, failure=None):
        self.calls = []
        self.failure = failure

    def query(self, api, fields, limit, offset, **params):
        self.calls.append((api, fields, limit, offset, params))
        if api == "index_classify":
            assert params["src"] == "SW2021"
            rows = [row for row in CODE_ROWS if row[2] == params["level"]]
            return pd.DataFrame(rows if offset == 0 else [], columns=CODE_FIELDS)
        assert fields.split(",") == MEMBER_FIELDS
        assert limit == 2000 and params["is_new"] == "Y"
        assert "src" not in params and "trade_date" not in params
        if self.failure == "permission" and offset == 1:
            raise ValueError("用户没有权限")
        if self.failure == "timeout" and offset == 1:
            raise requests.Timeout("不落盘")
        if self.failure == "fallback" and len(params) == 1:
            raise ValueError("必须指定参数")
        second = MEMBER.copy()
        second[6] = "000001.SZ"
        rows = {0: [MEMBER], 1: [MEMBER, second], 3: []}[offset]
        if self.failure == "stall" and offset == 1:
            rows = [MEMBER]
        if self.failure == "half" and len(params) == 1 and offset == 1:
            rows = []
        if self.failure == "wrong_l1" and offset == 0:
            rows = [["801099.SI", *MEMBER[1:]]]
        cols = MEMBER_FIELDS if self.failure != "field_order" else MEMBER_FIELDS[::-1]
        return pd.DataFrame(rows, columns=cols)


def test_short_page_duplicate_and_empty_tail():
    client = Client()
    capture = fetch_snapshot(client, clock)
    assert len(capture.raw) == 2
    member = [r for r in capture.receipts if r["api"] == "index_member_all"]
    assert len(member) == 2
    assert member[0]["page_rows"] == [1, 2, 0]
    assert member[0]["offsets"] == [0, 1, 3]
    assert member[0]["rows"] == 3
    assert member[0]["unique_rows"] == 2


@pytest.mark.parametrize(
    ("mode", "reason", "status"),
    [
        ("permission", "permission_or_credentials", "needs_evidence"),
        ("timeout", "timeout", "needs_evidence"),
        ("stall", "pagination_contract_failed", "blocked"),
        ("field_order", "pagination_contract_failed", "blocked"),
    ],
)
def test_failures_preserve_pages(mode, reason, status):
    receipts = []
    with pytest.raises(CollectionError) as error:
        fetch_snapshot(Client(mode), clock, lambda k, f, r: receipts.append((k, len(f), r)))
    assert (error.value.reason, error.value.status) == (reason, status)
    assert receipts[-1][2]["state"] == reason
    if mode != "field_order":
        assert receipts[-1][1] >= 1


def test_incomplete_source_retries_once_and_retains_both_comparisons():
    evidence = {}
    with pytest.raises(SourceConflict, match="source_unstable"):
        fetch_snapshot(Client("half"), clock, lambda k, f, r: evidence.update({k: f}))
    assert len(evidence["attempt1_cross_keys"]) == len(evidence["attempt2_cross_keys"]) == 1
    assert not any(key.startswith("attempt3") for key in evidence)


def test_wrong_range_and_explicit_l3_fallback():
    with pytest.raises(SourceConflict, match="wrong_requested_level"):
        fetch_snapshot(Client("wrong_l1"), clock)
    receipt = fetch_snapshot(Client("fallback"), clock).receipts
    assert any(x["state"] == "query_rejected" for x in receipt)
    assert any(x["params"].get("l3_code") == "850531.SI" for x in receipt)


def test_codes_leading_zero_named_collision_and_version():
    same_name = ["SW2021", "010102", "L3", "甲三级", "850532.SI"]
    codes = normalize_codes([pd.DataFrame([*CODE_ROWS, same_name], columns=CODE_FIELDS)])
    assert codes.iloc[-2].industry_code == "010101"
    assert codes.iloc[-2].index_code == "850531.SI"
    for invalid, message in [
        (["SW2021", "010101", "L3", "改名", "850531.SI"], "classify_mapping_conflict"),
        (["SW2023", *CODE_ROWS[-1][1:]], "invalid_classify_record"),
        (["SW2021", "510101", "L3", "孤立", "850533.SI"], "classify_mapping_conflict"),
    ]:
        with pytest.raises(SourceConflict, match=message):
            normalize_codes([pd.DataFrame([*CODE_ROWS, invalid], columns=CODE_FIELDS)])


def test_member_reconciles_invalid_keys_dates_parents_and_duplicates():
    extra = [
        ["SW2021", "020000", "L1", "乙一级", "801002.SI"],
        ["SW2021", "020100", "L2", "乙二级", "801112.SI"],
        ["SW2021", "020101", "L3", "乙三级", "850532.SI"],
    ]
    table = normalize_codes([pd.DataFrame([*CODE_ROWS, *extra], columns=CODE_FIELDS)])
    missing_date = MEMBER.copy()
    missing_date[8] = None
    parent = [*MEMBER[:4], "850532.SI", "乙三级", "000001.SZ", *MEMBER[7:]]
    invalid = [*MEMBER[:6], "000002.SZ", MEMBER[7], "20260230", None, "Y"]
    suffix = [*MEMBER[:6], "000003.XX", *MEMBER[7:]]
    frame = pd.DataFrame(
        [missing_date, missing_date, parent, invalid, suffix], columns=MEMBER_FIELDS
    )
    result = resolve_members(frame, table)
    assert result.mapping_state.tolist() == [
        "mapped",
        "parent_mismatch",
        "invalid_in_date",
        "invalid_ts_code",
    ]
    assert pd.isna(result.vendor_in_date.iloc[0])
    other = missing_date.copy()
    other[7] = "异名"
    conflict = resolve_members(pd.DataFrame([missing_date, other], columns=MEMBER_FIELDS), table)
    assert conflict.mapping_state.eq("conflicting_stock_rows").all()
