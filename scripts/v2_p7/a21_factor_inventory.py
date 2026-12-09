"""把供应商字段、raw 实物、计算与 A2.0 每组实际输入连接到同一份盘点。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from scripts.v2_p7.a21_age_sources import (
    BASE, OUT, ROOT, YEAR, check_pin, frozen, qualification, read_json, sha, write_json,
)

CATALOG = ROOT / "data/reports/v2_a_pool_alignment_20261207"
PROBE = ROOT / "data/reports/v2_a_size_specialist_20261207/upstream"
NAME = "因子或状态列"


def actual_inputs() -> tuple[dict[str, list[str]], dict]:
    inventory = read_json(BASE / "input_inventory.json")
    columns, evidence = {}, {}
    for name, group in inventory["groups"].items():
        path = BASE / "models/maintenance" / name / "receipt.json"
        r = read_json(path)
        arm = r["arms"]["full"]
        if arm["columns"] != group["full"] or r["identity"]["clock"] != "maintenance":
            raise ValueError(f"A2.0 实际训练输入与预登记不同 {name}")
        check_pin(path.parent / "full" / arm["file"], arm["sha256"])
        columns[name], evidence[name] = arm["columns"], sha(path)
    year_fit = YEAR / "fit/receipt.json"
    r = read_json(year_fit)
    arm = r["arms"]["full"]
    if arm["columns"] != read_json(YEAR / "fit/plan.json")["columns"] or r["asof"] != "20251231":
        raise ValueError("A2.0 年底重训列或日期不一致")
    check_pin(year_fit.parent / "full" / arm["file"], arm["sha256"])
    columns["yearend_2025"], evidence["yearend_2025"] = arm["columns"], sha(year_fit)
    return columns, evidence


def validated_columns() -> dict[str, str]:
    master = read_json(BASE / "sample_check.json")
    if not master["passed"] or not all(r["passed"] for r in master["checks"].values()):
        raise ValueError("上游 A2.0 样本核验未通过")
    for name, r in master["checks"].items():
        if name == "market_both_clocks":
            check_pin(BASE / "sample_market_clock_detail.json", r["detail_sha256"])
        else:
            check_pin(BASE / r["file"], r["sha256"])
    finance = pd.DataFrame(read_json(BASE / "sample_finance_check.json")["comparisons"])
    market = pd.DataFrame(read_json(BASE / "sample_market_clock_detail.json"))
    good_finance = finance.query("check == 'maintenance' and one_sided_missing == 0 and over_tolerance == 0")
    good_market = market.query("clock == 'maintenance' and left_only == 0 and right_only == 0 and out_of_tolerance == 0")
    valid = {col: "A2.0 三个日期行业维护时点财务截面复算"
             for col, days in good_finance.groupby("column").day if days.nunique() == 3}
    valid.update({col: "A2.0 三个日期行情与行业母截面复算"
                  for col, days in good_market.groupby("column").trade_date if days.nunique() == 3})
    return valid


def factor_table(columns: dict[str, list[str]]) -> pd.DataFrame:
    pool = pd.read_csv(CATALOG / "factor_pool.csv")
    fields = [NAME, "来源层", "数据面列族", "血缘状态", "此表示公式", "值路径原始字段",
              "含分组资格时钟的原始数据集", "未决依赖", "公式或列族证据", "旧规格裁决"]
    table = pool[fields].merge(pd.read_csv(CATALOG / "factor_economic_families.csv")[
        [NAME, "经济主题（盘点用）"]], on=NAME, validate="one_to_one").set_index(NAME)
    used = {field for cols in columns.values() for field in cols}
    table = table.reindex(list(table.index) + sorted(used.difference(table.index)))
    for group, cols in columns.items():
        if len(cols) != len(set(cols)):
            raise ValueError(f"模型列重复 {group}")
        order = pd.Series(range(1, len(cols) + 1), index=cols)
        table[group] = order.reindex(table.index).astype("Int16")
    rolling = [c for c in columns if c != "yearend_2025"]
    table["A2.0滚动入模组数"] = table[rolling].count(axis=1)
    checks = validated_columns()
    table["计算核验"] = pd.Series(checks).reindex(table.index).fillna("本轮列清单与既有血缘盘点，尚无本轮数值复算")
    for col in ("zscore_inv_turn", "zscore_inv_turn_sz"):
        table.at[col, "计算核验"] = "本轮三日原值与截面表示复算，独立核验见字段收据"
    table.at["fundamental_freshness_days", "计算核验"] = "本轮从相同财报版本链按自然日复算"
    table["当前时点说明"] = ""
    table.loc[table.index.isin(checks), "当前时点说明"] = "分组选信号收盘已可用的维护时间代理，MACD 从 2005-01-04 连续计算"
    for col in ("zscore_inv_turn", "zscore_inv_turn_sz", "fundamental_freshness_days"):
        table.at[col, "当前时点说明"] = "日期公告在下个开市日生效，逐字段保留有效值及其披露版本"
    return table


def upstream_inventory(table: pd.DataFrame) -> tuple[dict, dict]:
    fields = pd.read_csv(CATALOG / "upstream_fields.csv", low_memory=False)
    actual = set(table.index[table["A2.0滚动入模组数"].gt(0) | table.yearend_2025.notna()])
    specs = fields["原始v2依赖列"].fillna("").map(
        lambda value: " | ".join(sorted(actual.intersection(value.split(" | ")))))
    cols = ["来源ID", "查询ID", "上游字段", "字段含义", "对应raw数据集", "本查询raw状态",
            "raw列名", "历史版本证据", "原权限证据", "原始证据", "raw证据"]
    rows = fields[cols].copy()
    rows["登记依赖与A2.0实际列交集"] = specs
    raw_schemas: dict[str, set[str]] = {}
    for path in sorted((ROOT / "data/raw/fina_indicator").glob("*.parquet")):
        raw_schemas[path.name] = set(pq.read_schema(path).names)
    raw_all = set.union(*raw_schemas.values())
    finance = rows.loc[rows["来源ID"].eq("tushare.fina_indicator_vip")].copy()
    finance["当前财务分区含列数"] = finance["上游字段"].map(
        {c: sum(c in v for v in raw_schemas.values()) for c in raw_all}).fillna(0).astype(int)
    finance["当前财务总分区数"] = len(raw_schemas)
    finance.to_csv(OUT / "financial_field_coverage.csv", index=False, encoding="utf-8-sig")
    rows.to_csv(OUT / "upstream_field_inventory.csv", index=False, encoding="utf-8-sig")
    desc = {"catalog_query_fields": len(rows), "catalog_sources_with_fields": rows["来源ID"].nunique(),
            "previous_raw_evidence": rows["本查询raw状态"].value_counts().astype(int).to_dict(),
            "previous_catalog_sources": len(pd.read_csv(CATALOG / "source_catalog.csv")),
            "previous_raw_datasets": len(pd.read_csv(CATALOG / "local_raw_tables.csv")),
            "previous_raw_fields": len(pd.read_csv(CATALOG / "local_raw_fields.csv")),
            "finance_partitions": len(raw_schemas), "finance_local_field_names": sorted(raw_all),
            "finance_catalog_distinct_fields": finance["上游字段"].nunique(),
            "finance_catalog_distinct_absent": finance.loc[finance["当前财务分区含列数"].eq(0), "上游字段"].nunique(),
            "physical_ar_turn_files": sum("ar_turn" in s for s in raw_schemas.values()),
            "physical_inv_turn_files": sum("inv_turn" in s for s in raw_schemas.values())}
    return desc, {f: sha(CATALOG / f) for f in ("upstream_fields.csv", "source_catalog.csv",
                  "factor_pool.csv", "factor_economic_families.csv", "local_raw_fields.csv", "local_raw_tables.csv")}


def receivables() -> list[dict]:
    pin = read_json(PROBE / "receipt.json")
    sample = PROBE / "receivables_samples.parquet"
    check_pin(sample, pin["artifact"])
    if any(p["page_sizes"][-1] != 0 for p in pin["periods"]):
        raise ValueError("应收账款周转率探针未翻页至空")
    rows = pd.read_parquet(sample)
    keys, _ = qualification()
    results = []
    for period, day in (("20181231", "20190430"), ("20231231", "20240430"), ("20260930", "20261029")):
        codes = keys[day].index
        quarterly = rows.loc[rows.end_date.eq(period) & rows.ann_date.lt(day) & rows.ts_code.isin(codes)]
        latest = quarterly.loc[quarterly.ann_date.eq(quarterly.groupby("ts_code").ann_date.transform("max"))]
        groups = latest.groupby("ts_code")[["ar_turn", "assets_turn"]]
        values = groups.first().where(groups.nunique(dropna=False).eq(1)).reindex(codes)
        results.append({"day": day, "report": period, "A2.0_eligible": len(codes),
                        "has_ar_turn": int(values.ar_turn.count()),
                        "paired_assets_turn": len(values.dropna()),
                        "rank_correlation": values.ar_turn.corr(values.assets_turn, method="spearman")})
    return results


def run() -> None:
    frozen()
    columns, fits = actual_inputs()
    table = factor_table(columns)
    table.to_csv(OUT / "A2.0_factor_inventory.csv", encoding="utf-8-sig")
    desc, sources = upstream_inventory(table)
    counts = table["A2.0滚动入模组数"]
    family = table.groupby("经济主题（盘点用）").agg(
        盘点列=("A2.0滚动入模组数", "size"), 滚动曾用=("A2.0滚动入模组数", lambda s: int(s.gt(0).sum())),
        各组均用=("A2.0滚动入模组数", lambda s: int(s.eq(15).sum())), 年底固定=("yearend_2025", "count"))
    family.to_csv(OUT / "economic_families.csv", encoding="utf-8-sig")
    data = {"control": "A2.0", "catalog_rows": len(table), "families": len(family),
            "rolling_column_counts": {g: len(c) for g, c in columns.items()},
            "rolling_union": int(counts.gt(0).sum()), "rolling_common": int(counts.eq(15).sum()),
            "receipts": fits, "catalog_sources": sources, "supplier_and_raw": desc,
            "ar_turn_samples": receivables(), "code": sha(Path(__file__))}
    data["outputs"] = {name: sha(OUT / name) for name in (
        "A2.0_factor_inventory.csv", "economic_families.csv", "upstream_field_inventory.csv",
        "financial_field_coverage.csv")}
    write_json(OUT / "inventory_receipt.json", data)


if __name__ == "__main__":
    run()
