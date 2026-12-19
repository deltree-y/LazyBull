"""A2.0-Q（E2）31 段无缝衔接季度加密日程表与 16 个新增季度截点三段信号窗规划。"""

from __future__ import annotations

import pandas as pd

from scripts.v2_p7.a20q_common import (
    BASE,
    OUT,
    ROOT,
    TAIL_MID14_IDX,
    TAIL_MID15_IDX,
    USES,
    YEAR,
    check_pin,
    freeze,
    read_json,
    save_json,
    sha,
)
from src.lazybull.v2.train.core.split import split_val_for_selection_protocol_by_date
from src.lazybull.v2.train.walk_forward.training_core import resolve_explicit_split_dates
from src.lazybull.v2.train.walk_forward.utils import resolve_deploy_train_window


def load_sse_calendar() -> tuple[pd.DataFrame, list[str]]:
    """读取上交所全部交易日历与升序开市日列表 OPENED。"""
    cal_path = ROOT / "data/raw/trade_cal.parquet"
    cal = pd.read_parquet(cal_path, columns=["cal_date", "is_open", "exchange"])
    sse = cal.loc[cal["exchange"].eq("SSE")].copy()
    sse["cal_date"] = sse["cal_date"].astype(str)
    opened = sorted(sse.loc[sse["is_open"].eq(1), "cal_date"].unique().tolist())
    return sse, opened


def prev_open_day(opened: list[str], day: str) -> str:
    """返回 OPENED 中紧邻 day 的前一个开市交易日。"""
    idx = opened.index(day)
    if idx <= 0:
        raise ValueError(f"{day} 无前一个开市交易日")
    return opened[idx - 1]


def plan_mid_windows(sse_cal: pd.DataFrame, opened: list[str], asof: str) -> dict:
    """严格照搬 yearend_2025 实现，计算单个季度截点 ASOF 的三段信号窗与成熟日断言。"""
    cal_le = sse_cal.loc[sse_cal["cal_date"].le(asof)].copy()
    opened_le = sorted(cal_le.loc[cal_le["is_open"].eq(1), "cal_date"].unique().tolist())
    if not opened_le or opened_le[-1] != asof:
        raise ValueError(f"截点 {asof} 不在开市日历末尾")
    first, last = resolve_deploy_train_window(cal_le, asof, 6)
    fit_first, fit_last, valid_first, valid_last = resolve_explicit_split_dates(
        first, last, 0.2, opened_le, 21
    )
    signal_frame = pd.DataFrame(
        {"trade_date": [d for d in opened_le if valid_first <= d <= valid_last]}
    )
    es, calibration, embargo, _ = split_val_for_selection_protocol_by_date(
        signal_frame, 21, calibration_ratio=0.25
    )
    wanted = {
        "fit": [d for d in opened_le if fit_first <= d <= fit_last],
        "early_stop": es["trade_date"].astype(str).tolist(),
        "calibration": calibration["trade_date"].astype(str).tolist(),
    }
    embargo_days = embargo["trade_date"].astype(str).tolist()
    if embargo_days != opened_le[-21:]:
        raise ValueError(f"asof={asof} 尾部 embargo 与最近 21 个开市日不符")

    idx_map = {d: i for i, d in enumerate(opened)}
    details = {}
    maturities = {}
    for use in USES:
        days = wanted[use]
        if not days:
            raise ValueError(f"asof={asof} {use} 信号日为空")
        mature = opened[idx_map[days[-1]] + 21]
        if mature > asof:
            raise ValueError(f"asof={asof} {use} 末日成熟日 {mature} > asof")
        maturities[use] = mature
        details[use] = {
            "signal_bounds": [days[0], days[-1]],
            "signal_days": len(days),
            "latest_maturity": mature,
        }
    if maturities["calibration"] > asof:
        raise ValueError(f"asof={asof} calibration 成熟日越界")
    return {
        "asof": asof,
        "outer_start": first,
        "outer_end": last,
        "embargo": [embargo_days[0], embargo_days[-1]],
        "maturities": maturities,
        "uses": details,
        "wanted_days": wanted,
    }


def _make_mid_group(
    mid_name: str,
    parent_group: str,
    first_oos: str,
    last_oos: str,
    parent_spec: dict,
    sse_cal: pd.DataFrame,
    opened: list[str],
) -> dict:
    asof = prev_open_day(opened, first_oos)
    if not asof < first_oos:
        raise ValueError(f"{mid_name} asof={asof} >= first_oos={first_oos}")
    win = plan_mid_windows(sse_cal, opened, asof)
    return {
        "group": mid_name,
        "parent_group": parent_group,
        "asof": asof,
        "first_oos": first_oos,
        "last_oos": last_oos,
        "outer_start": win["outer_start"],
        "outer_end": win["outer_end"],
        "embargo": win["embargo"],
        "maturities": win["maturities"],
        "uses": win["uses"],
        "columns": list(parent_spec["full"]),
        "n_columns": len(parent_spec["full"]),
        "recipe": dict(parent_spec["recipe"]),
        "metadata_file": parent_spec["metadata_file"],
    }


def build_quarterly_schedule(inv: dict, sse_cal: pd.DataFrame, opened: list[str]) -> dict:
    """生成 31 段无缝衔接日程表与 16 个新增季度模型组规格。"""
    seg_by_name = {s["segment"]: s for s in inv["segments"]}
    yr_receipt = read_json(YEAR / "scores/receipt.json")
    yr_asof = str(yr_receipt["asof"])
    if yr_asof != "20251231":
        raise ValueError(f"yearend_2025 asof 异常: {yr_asof}")

    segments: list[dict] = []
    mid_groups: dict[str, dict] = {}

    for k in range(14):
        seg_name = f"split{k:02d}"
        seg = seg_by_name[seg_name]
        days = list(seg["dates"])
        mid_idx = len(days) // 2
        q1_days = days[:mid_idx]
        q2_days = days[mid_idx:]
        parent_spec = inv["groups"][seg_name]

        segments.append(
            {
                "segment": f"{seg_name}_q1",
                "base_segment": seg_name,
                "half": "q1",
                "source": "reuse_a20",
                "model_group": seg_name,
                "asof": parent_spec["asof"],
                "source_score_dir": (
                    "data/reports/v2_a_industry_macd_clock_20261207/"
                    f"scores/maintenance/rolling/{seg_name}"
                ),
                "dates": q1_days,
                "n_days": len(q1_days),
                "first_day": q1_days[0],
                "last_day": q1_days[-1],
            }
        )
        mid_name = f"mid{k:02d}"
        mid_spec = _make_mid_group(
            mid_name, seg_name, q2_days[0], q2_days[-1], parent_spec, sse_cal, opened
        )
        mid_groups[mid_name] = mid_spec
        segments.append(
            {
                "segment": f"{seg_name}_q2",
                "base_segment": seg_name,
                "half": "q2",
                "source": "new_quarterly",
                "model_group": mid_name,
                "asof": mid_spec["asof"],
                "source_score_dir": (
                    "data/reports/v2_a_industry_macd_clock_20261207/"
                    f"scores/maintenance/rolling/{seg_name}"
                ),
                "dates": q2_days,
                "n_days": len(q2_days),
                "first_day": q2_days[0],
                "last_day": q2_days[-1],
            }
        )

    seam_days = list(seg_by_name["seam"]["dates"])
    tail_days = list(seg_by_name["tail"]["dates"])
    q1_2026_days = [*seam_days, *tail_days[:TAIL_MID14_IDX]]
    tail_q2 = tail_days[TAIL_MID14_IDX:TAIL_MID15_IDX]
    tail_q3 = tail_days[TAIL_MID15_IDX:]
    s13_spec = inv["groups"]["split13"]
    if len(s13_spec["full"]) != 154:
        raise ValueError(f"split13 列数应为 154，实得 {len(s13_spec['full'])}")

    segments.append(
        {
            "segment": "seam_tail_q1",
            "base_segment": "seam+tail",
            "half": "q1_2026",
            "source": "reuse_yearend_2025",
            "model_group": "yearend_2025",
            "asof": yr_asof,
            "source_score_dir": "data/reports/v2_a20_yearend_refit_20261208/scores",
            "dates": q1_2026_days,
            "n_days": len(q1_2026_days),
            "first_day": q1_2026_days[0],
            "last_day": q1_2026_days[-1],
        }
    )

    for mid_name, seg_id, half_tag, sub_days in (
        ("mid14", "tail_q2", "q2_2026", tail_q2),
        ("mid15", "tail_q3", "q3_2026", tail_q3),
    ):
        mid_spec = _make_mid_group(
            mid_name, "split13", sub_days[0], sub_days[-1], s13_spec, sse_cal, opened
        )
        mid_groups[mid_name] = mid_spec
        segments.append(
            {
                "segment": seg_id,
                "base_segment": "tail",
                "half": half_tag,
                "source": "new_quarterly",
                "model_group": mid_name,
                "asof": mid_spec["asof"],
                "source_score_dir": (
                    "data/reports/v2_a_industry_macd_clock_20261207/"
                    "scores/maintenance/rolling/tail"
                ),
                "dates": sub_days,
                "n_days": len(sub_days),
                "first_day": sub_days[0],
                "last_day": sub_days[-1],
            }
        )

    validate_schedule(segments, mid_groups, inv)
    return {
        "n_segments": len(segments),
        "n_mid_groups": len(mid_groups),
        "total_days": sum(s["n_days"] for s in segments),
        "date_range": [segments[0]["first_day"], segments[-1]["last_day"]],
        "segments": segments,
        "mid_groups": mid_groups,
    }


def validate_schedule(segments: list[dict], mid_groups: dict[str, dict], inv: dict) -> None:
    """断言 31 段无缝无重叠，精确覆盖 rolling 全部 1,921 交易日，且 16 个新组零泄漏。"""
    if len(segments) != 31:
        raise ValueError(f"日程段数应为 31，实得 {len(segments)}")
    if len(mid_groups) != 16:
        raise ValueError(f"新增季度模型组数应为 16，实得 {len(mid_groups)}")
    all_days = [d for seg in segments for d in seg["dates"]]
    orig_days = [d for seg in inv["segments"] for d in seg["dates"]]
    if len(all_days) != len(set(all_days)):
        raise ValueError("季度日程存在重复日期")
    if all_days != orig_days or len(all_days) != 1921:
        raise ValueError(
            f"季度日程日期序列与 rolling 1921 日不符：{len(all_days)} vs {len(orig_days)}"
        )
    for seg in segments:
        if not seg["asof"] < seg["first_day"]:
            raise ValueError(
                f"段 {seg['segment']} asof={seg['asof']} >= first_day={seg['first_day']}"
            )
    for name, spec in mid_groups.items():
        if not spec["asof"] < spec["first_oos"]:
            raise ValueError(f"{name} asof >= first_oos")
        for use in USES:
            if spec["maturities"][use] > spec["asof"]:
                raise ValueError(f"{name}/{use} 成熟日超出 asof")
        parent = inv["groups"][spec["parent_group"]]
        if spec["columns"] != parent["full"] or spec["recipe"] != parent["recipe"]:
            raise ValueError(f"{name} 列集或配方未严格锁定前驱 {spec['parent_group']}")


def run() -> dict:
    """生成并落盘 freeze.json 与 quarterly_schedule.json。"""
    proof = freeze()
    inv_path = BASE / "input_inventory.json"
    check_pin(inv_path, proof["sha256"][inv_path.relative_to(ROOT).as_posix()])
    inv = read_json(inv_path)
    sse_cal, opened = load_sse_calendar()
    schedule = build_quarterly_schedule(inv, sse_cal, opened)
    schedule["input_inventory_sha256"] = sha(inv_path)
    schedule["freeze_sha256"] = sha(OUT / "freeze.json")
    out_path = OUT / "quarterly_schedule.json"
    save_json(out_path, schedule)
    print(
        f"季度日程表完成：{schedule['n_segments']} 段，{schedule['n_mid_groups']} 个新增季度组，"
        f"总计 {schedule['total_days']} 交易日"
        f"（{schedule['date_range'][0]}..{schedule['date_range'][1]}）",
        flush=True,
    )
    for name, spec in schedule["mid_groups"].items():
        print(
            f"  {name:6s} parent={spec['parent_group']:7s} asof={spec['asof']} "
            f"oos={spec['first_oos']}..{spec['last_oos']} cols={spec['n_columns']} "
            f"cal_mat={spec['maturities']['calibration']}",
            flush=True,
        )
    return schedule


if __name__ == "__main__":
    run()
