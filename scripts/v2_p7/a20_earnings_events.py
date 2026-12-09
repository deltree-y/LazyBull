"""独立根据 TuShare 数值、公告日及同报期关系复算 A2.0 预告和快报的事件值。"""

from __future__ import annotations

import pandas as pd

from scripts.v2_p7.a20_earnings_source import (
    EX,
    FC,
    OLD_CAL,
    OUT,
    R3,
    ROOT,
    api_table,
    check_pin,
    frozen,
    read_json,
    sha,
    write_json,
)

KEY = ["ts_code", "period"]
VERSION = [*KEY, "pub"]
FORECAST_INPUT = ["type", "p_change_min", "p_change_max"]
EXPRESS_INPUT = ["revenue", "yoy_net_profit", "diluted_roe"]
TYPE_SCORE = {
    "预增": 1.0,
    "略增": 0.5,
    "续盈": 0.3,
    "扭亏": 0.8,
    "不确定": 0.0,
    "略减": -0.5,
    "预减": -1.0,
    "首亏": -1.0,
    "续亏": -0.8,
}


def integer(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype("int32")


def raw(family: str, columns: list[str]) -> pd.DataFrame:
    identity = read_json(R3 / "inputs/identity.json")["raw_sha256"]
    found = sorted((ROOT / "data/raw" / family).glob("*.parquet"))
    expected = {n for n in identity if n.startswith(f"raw/{family}/")}
    if {p.relative_to(ROOT / "data").as_posix() for p in found} != expected:
        raise ValueError(f"{family} 原始分区集合与 A2.0 公告源收据不符")
    parts = []
    for p in found:
        check_pin(p, identity[p.relative_to(ROOT / "data").as_posix()])
        parts.append(
            pd.read_parquet(p, columns=["ts_code", "end_date", "ann_date", "update_flag", *columns])
        )
    return pd.concat(parts, ignore_index=True)


def versions(rows: pd.DataFrame, fields: list[str]) -> tuple[pd.DataFrame, dict]:
    r = rows.rename(columns={"end_date": "period", "ann_date": "pub"}).dropna(subset=VERSION).copy()
    r["period"], r["pub"] = integer(r.period), integer(r.pub)
    r = r.loc[r.period.gt(0) & r.pub.gt(0)].copy()
    r["updated"] = r.update_flag.astype("string").eq("1").fillna(False).astype("int8")
    groups = r.groupby(VERSION, sort=False)
    current = r.loc[r.updated.eq(groups.updated.transform("max"))].copy()
    family = current.groupby(VERSION, sort=False)
    conflict = family[fields].nunique(dropna=False).gt(1)
    selected = family[fields].first().mask(conflict)
    selected["conflict"] = conflict.any(axis=1)
    selected["update_flag"] = family.update_flag.last()
    result = selected.reset_index()
    result["ts_code"] = result.ts_code.astype("string")
    return result, {
        "raw_rows": len(rows),
        "invalid_keys": len(rows) - len(r),
        "versions": len(result),
        "company_periods": len(result[KEY].drop_duplicates()),
        "duplicate_key_rows": len(r) - len(result),
        "update_priority_dropped": len(r) - len(current),
        "conflicts_by_field": {n: int(conflict[n].sum()) for n in fields},
        "ambiguous_versions": int(result.conflict.sum()),
    }


def dependency(
    left: pd.DataFrame,
    right: pd.DataFrame,
    query: str,
    value: str,
    dest: str,
    *,
    allow_same_day: bool = True,
) -> pd.DataFrame:
    right = right[[*VERSION, value]].rename(
        columns={"period": "_ref", "pub": f"{dest}_pub", value: dest}
    )
    lhs = left.assign(_ref=left[query].astype("int32")).sort_values("pub", kind="stable")
    return pd.merge_asof(
        lhs,
        right.sort_values(f"{dest}_pub", kind="stable"),
        left_on="pub",
        right_on=f"{dest}_pub",
        by=["ts_code", "_ref"],
        direction="backward",
        allow_exact_matches=allow_same_day,
    ).drop(columns="_ref")


def derive(fc: pd.DataFrame, ex: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fc = fc.copy()
    fc[FC[0]] = fc.type.map(TYPE_SCORE)
    fc[FC[1]] = (fc.p_change_min + fc.p_change_max) / 2
    ex = dependency(ex.assign(prior=ex.period - 10000), ex, "prior", "revenue", "prior_revenue")
    ex = dependency(ex, fc.loc[fc[FC[1]].notna()], "period", FC[1], "forecast_mid")
    base = ex.prior_revenue.where(ex.prior_revenue.abs().gt(1e-6))
    ex[EX[0]] = (ex.revenue - base) / base.abs() * 100
    ex[EX[1]], ex[EX[2]] = ex.yoy_net_profit, ex.diluted_roe
    ex[EX[3]] = ex.yoy_net_profit - ex.forecast_mid
    return fc, ex


def official_dates() -> tuple[pd.DataFrame, dict]:
    proof = read_json(OLD_CAL / "receipt.json")
    p = OLD_CAL / "disclosure_date.parquet"
    check_pin(p, proof["files"]["disclosure_date"]["sha256"])
    data = pd.concat([pd.read_parquet(p), api_table("disclosure_date")], ignore_index=True)
    data = data.rename(columns={"end_date": "period", "actual_date": "formal"})
    data["period"], data["formal"] = integer(data.period), integer(data.formal)
    valid = data.loc[data.period.gt(0) & data.formal.ge(data.period)].groupby(KEY).formal
    agreed = valid.nunique()
    return valid.min().where(agreed.eq(1)).rename("formal").dropna().reset_index(), {
        "rows": len(data),
        "company_periods": len(data[KEY].drop_duplicates()),
        "missing_rows": int(data.formal.eq(0).sum()),
        "before_period_end": int((data.formal.gt(0) & data.formal.lt(data.period)).sum()),
        "conflicting_periods": int(agreed.gt(1).sum()),
    }


def build() -> None:
    frozen()
    forecast = raw("forecast", [*FORECAST_INPUT, "first_ann_date"])
    f, f_receipt = versions(forecast, FORECAST_INPUT)
    x, x_receipt = versions(raw("express", EXPRESS_INPUT), EXPRESS_INPUT)
    f, x = derive(f, x)
    actual, dates_receipt = official_dates()
    first_ex = x.groupby(KEY).pub.min().rename("first_express").reset_index()
    initial = (
        forecast.dropna(subset=["first_ann_date"])
        .groupby(["ts_code", "end_date"])
        .first_ann_date.min()
    )
    first = forecast.groupby(["ts_code", "end_date"]).ann_date.min()
    f_receipt["first_ann_predates_first_archived_version"] = int(
        initial.lt(first.reindex(initial.index)).sum()
    )
    f_receipt["types_without_score"] = (
        f.loc[f[FC[0]].isna(), "type"].value_counts(dropna=False).to_dict()
    )
    for name, events in (("forecast", f), ("express", x)):
        out = events.merge(actual, on=KEY, how="left", validate="many_to_one").merge(
            first_ex, on=KEY, how="left", validate="many_to_one"
        )
        out.sort_values(["pub", "period", "ts_code"], kind="stable").to_parquet(
            OUT / f"{name}_versions.parquet", index=False, compression="zstd"
        )
    actual.to_parquet(OUT / "formal_dates.parquet", index=False, compression="zstd")
    write_json(
        OUT / "events_receipt.json",
        {
            "forecast": f_receipt,
            "express": x_receipt,
            "formal_known": len(actual),
            "formal_source": dates_receipt,
            "raw_identity": sha(R3 / "inputs/identity.json"),
            "api": sha(OUT / "api_receipt.json"),
            "same_date_forecast_express": int(x.forecast_mid_pub.eq(x.pub).sum()),
            "files": {
                n: sha(OUT / n)
                for n in (
                    "forecast_versions.parquet",
                    "express_versions.parquet",
                    "formal_dates.parquet",
                )
            },
        },
    )


def latest(events: pd.DataFrame) -> pd.DataFrame:
    ordered = events.sort_values(["pub", "period"], kind="stable")
    top = ordered.groupby("ts_code", sort=False).period.cummax()
    return ordered.loc[ordered.period.eq(top)].drop_duplicates(["ts_code", "pub"], keep="last")


if __name__ == "__main__":
    build()
