"""旧账回读及训练前的工程反例。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_repair_accounts import make_inputs, prepare_market, replay_window
from scripts.v2_p7.a_v2_baseline_repair_attribution import transaction_frame
from scripts.v2_p7.a_v2_baseline_repair_scores import rank
from scripts.v2_p7.a_v2_baseline_replay import ALL_SEGMENTS
from scripts.v2_p7.a_v2_baseline_scores import model_signal
from scripts.v2_p7.a_v2_joint_accounts import CAPITALS, seed_corporate
from scripts.v2_p7.a_v2_joint_disclosure import assert_available
from scripts.v2_p7.a_v2_joint_inputs import DEDT, R3, compare_columns, read_source
from scripts.v2_p7.a_v2_step0_r3_accounts import account_path
from scripts.v2_p7.a_v2_step0_r3_events import timestamp_index
from scripts.v2_p7.a_v2_step0_r3_fit import MODEL_PATH
from scripts.v2_p7.a_v2_step0_r3_inputs import R1, parquet_atomic


def parent_exposures(out: Path) -> dict:
    ages = ["holder_freshness_days", "fund_portfolio_freshness_days"]
    matrices = []
    for name in ALL_SEGMENTS:
        path = R3 / "folds" / name / "corrected_scoring_input.parquet"
        if (
            file_sha(path)
            != read_json(path.with_name("frozen_scores.json"))["scoring_input_sha256"]
        ):
            raise ValueError(f"{name} 原排名矩阵散列漂移")
        frame = pd.read_parquet(path, columns=["trade_date", "ts_code", *ages])
        matrices.append(frame.loc[frame[ages].eq(0).any(axis=1)])
    exposures = pd.concat(matrices, ignore_index=True).rename(
        columns={"trade_date": "ranking_date", "ts_code": "stock"}
    )
    accounts = {}
    for capital in CAPITALS:
        book = account_path(R3, "refit", capital)
        trades = transaction_frame(book).query("action == 'buy'")
        attrs = pd.DataFrame(read_json(book / "attribution.json"))
        attrs = attrs.loc[
            attrs["status"].eq("filled"), ["execution_date", "ranking_date", "actual_stock"]
        ].drop_duplicates()
        attrs = attrs.rename(columns={"execution_date": "date", "actual_stock": "stock"})
        attrs["date"] = pd.to_datetime(attrs["date"]).dt.strftime("%Y%m%d")
        attrs["ranking_date"] = pd.to_datetime(attrs["ranking_date"]).dt.strftime("%Y%m%d")
        # 部分历史成交由补位或延期回调入账，沿实际排名日；普通原单沿信号日。
        attrs = attrs.sort_values("ranking_date").drop_duplicates(["date", "stock"], keep="last")
        buys = trades.merge(attrs, on=["date", "stock"], how="left", validate="many_to_one")
        buys["ranking_date"] = buys["ranking_date"].fillna(buys["signal_date"])
        joined = buys.merge(exposures, on=["ranking_date", "stock"], validate="many_to_one")
        stats = {
            "total": len(joined),
            "first_window": int(joined["ranking_date"].between("20230606", "20241210").sum()),
            "holder": int(joined[ages[0]].eq(0).sum()),
            "fund": int(joined[ages[1]].eq(0).sum()),
            "overlap": int(joined[ages].eq(0).all(axis=1).sum()),
        }
        if [stats[k] for k in ("total", "holder", "fund", "overlap")] != [50, 36, 16, 2]:
            raise ValueError(f"R3 {capital} 原成交暴露没有复现 50/36/16/2，实际 {stats}")
        parquet_atomic(joined, out / f"original_exposure_{capital}.parquet")
        accounts[str(capital)] = stats
    return {"accounts": accounts, "original_age_zero": exposures[ages].eq(0).sum().to_dict()}


def fault_examples(run: Path, clock: list[str]) -> dict:
    day = "20190506"
    stock = "000011.SZ"
    actual = read_source(run, day).loc[[stock]]
    first = "holder_evidence_holder_first"
    expected = "holder_evidence_holder_release"
    if actual.at[stock, "holder_evidence_holder_num"] != 44082 or actual.at[
        stock, first
    ] != pd.Timestamp(day):
        raise ValueError(f"{day} {stock} 延迟披露的股东户数差例失败")
    prior = read_source(run, "20190430").loc[stock]
    if prior["holder_evidence_holder_release"] >= actual.at[stock, expected]:
        raise ValueError(f"20190430 {stock} 仍消费当天股东户数")
    errors = {}
    faulty = actual.copy()
    faulty[first] = faulty[expected]
    checks = {
        "missing_real_column": lambda: compare_columns(actual.drop(columns=DEDT), actual, [DEDT]),
        "premature_date": lambda: assert_available(
            faulty, pd.Timestamp("20190430"), timestamp_index(clock)
        ),
    }
    for key, call in checks.items():
        try:
            call()
        except ValueError as err:
            errors[key] = str(err)
        else:
            raise ValueError(f"故障反例未被拒绝 {key}")
    errors["holder_clock"] = {
        "stock": stock,
        "previous_release": prior["holder_evidence_holder_release"].isoformat(),
        "release": actual.at[stock, expected].isoformat(),
        "first": day,
        "value": 44082,
    }
    fund = []
    for date in ["20210421", "20210422"]:
        row = read_source(run, date).loc["002182.SZ"]
        fund.append(
            {
                "day": date,
                "release": str(row["fund_evidence__release"]),
                "first": str(row["fund_evidence_fund_first"]),
                "period": str(row["fund_evidence_end_date"]),
                "fund_count": None if pd.isna(row["fund_count"]) else int(row["fund_count"]),
            }
        )
    errors["fund_clock"] = fund
    original_fund = DATA / "raw/fund_portfolio/2021-03-31.parquet"
    member = pd.read_parquet(original_fund, filters=[("ts_code", "==", "340008.OF")])
    member = member.loc[
        member["symbol"].astype(str).str.startswith("002182") & member["ann_date"].eq("20210421")
    ]
    if member.empty:
        raise ValueError("002182.SZ 缺 340008.OF 已核原始持仓")
    errors["fund_member"] = {
        "source_sha256": file_sha(original_fund),
        "fund": "340008.OF",
        "stock": "002182.SZ",
        "end_date": "20210331",
        "release": "20210421",
        "first": "20210422",
        "raw_ratios": member["stk_float_ratio"].tolist(),
    }
    return errors


def rank_case(run: Path, out: Path, clock: list[str]) -> dict:
    day, execute = "20190401", "20190402"
    folder = R3 / "folds/split00"
    scores = pd.read_parquet(folder / "refit_ranked.parquet", filters=[("trade_date", "==", day)])
    matrix = pd.read_parquet(
        folder / "corrected_scoring_input.parquet", filters=[("trade_date", "==", day)]
    )
    version = read_json(R3 / "groups/split00/completed.json")["model_version"]
    model = model_signal(R3 / MODEL_PATH, version)
    original = matrix.set_index("ts_code", verify_integrity=True)
    reproduced = rank(day, model, original.copy())
    pd.testing.assert_frame_equal(
        reproduced[["ts_code", "score", "rank"]].reset_index(drop=True),
        scores[["ts_code", "score", "rank"]].reset_index(drop=True),
    )
    fixed = original.copy()
    fixed[DEDT] = read_source(run, day)[DEDT].reindex(fixed.index)
    replacement = rank(day, model, fixed)
    prior, revised = reproduced.set_index("ts_code"), replacement.set_index("ts_code")
    changes = int(prior["score"].ne(revised["score"].reindex(prior.index)).sum())
    if (len(prior), changes, prior.at["600059.SH", "rank"], revised.at["600059.SH", "rank"]) != (
        1396,
        893,
        33,
        11,
    ):
        raise ValueError("20190401 扣非派生单列排名工程差例未复现")
    seed_corporate(out, execute)
    common = make_inputs(
        {day: list(zip(reproduced["ts_code"], reproduced["score"])), execute: []},
        [day, execute],
        clock,
        {"rank_case": "reproduced"},
    )
    market = prepare_market(out, R1, common)
    newer = make_inputs(
        {day: list(zip(replacement["ts_code"], replacement["score"])), execute: []},
        [day, execute],
        clock,
        {"rank_case": "one_column"},
    )
    values = {}
    for capital, remove, add in [(CAPITALS[0], 28750.0, 28392.0), (CAPITALS[1], 57500.0, 57460.0)]:
        old_book = replay_window(out / "original", common, capital, market, full_state=True)
        new_book = replay_window(out / "fixed", newer, capital, market, full_state=True)
        left = transaction_frame(old_book)
        old_r3 = transaction_frame(account_path(R3, "refit", capital)).query("date == @execute")
        pd.testing.assert_frame_equal(left.reset_index(drop=True), old_r3.reset_index(drop=True))
        right = transaction_frame(new_book)
        actual = left.set_index("stock")["amount"].get("000553.SZ"), right.set_index("stock")[
            "amount"
        ].get("603299.SH")
        if actual != (remove, add):
            raise ValueError(f"{capital} 扣非派生单列订单差例实际 {actual}")
        values[str(capital)] = {"original": remove, "replacement": add}
    return {
        "candidates": len(prior),
        "changed_scores": changes,
        "600059.SH": [33, 11],
        "fills": values,
    }


def prove_cases(run: Path, clock: list[str]) -> None:
    folder = run / "engineering"
    folder.mkdir(exist_ok=True)
    pin = folder / "complete.json"
    if not pin.is_file():
        write_json(
            pin,
            {
                "counterexamples": fault_examples(run, clock),
                "parent_exposures": parent_exposures(folder),
                "dedt_order": rank_case(run, folder, clock),
            },
        )
