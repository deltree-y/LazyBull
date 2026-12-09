"""在临时训练矩阵已清理时也能验签 A2.4 谱系、原榜对照和账户裁决。"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_p7 import a20_size_concentration_run as original
from scripts.v2_p7.a20_earnings_events import VERSION, dependency, raw, versions
from scripts.v2_p7.a24_inputs import (
    BASE,
    CHANGED,
    LIMIT,
    OUT,
    ROOT,
    YEAR,
    check_pin,
    freeze,
    read_json,
    save,
    sha,
)
from scripts.v2_p7.a24_metrics import decide, natural, paired_intervals
from scripts.v2_p7.a24_score_inputs import routes, source_model


def verify_events() -> dict:
    amounts = ["n_income", "yoy_net_profit"]
    bounds = ["p_change_min", "p_change_max"]
    parts = []
    for family, fields in (("express", amounts), ("forecast", bounds)):
        source = raw(family, fields)
        source[fields] = source[fields].apply(pd.to_numeric, errors="raise").astype("float64")
        resolved, _ = versions(source, fields)
        parts.append(resolved)
    express, forecast = parts
    forecast["mid"] = (forecast.p_change_min + forecast.p_change_max) / 2
    ref = dependency(express, forecast.loc[forecast.mid.notna()], "period", "mid", "forecast_mid")
    ref = ref.set_index(VERSION).sort_index()
    p = OUT / "events.parquet"
    check_pin(p, read_json(OUT / "events.json")["sha256"])
    observed = pd.read_parquet(p).set_index(VERSION).sort_index()
    pd.testing.assert_index_equal(observed.index, ref.index)
    for k in [*amounts, "forecast_mid", "forecast_mid_pub"]:
        np.testing.assert_array_equal(observed[k], ref[k])
    current, prior = ref.n_income, ref.yoy_net_profit
    numerator = np.where(np.isfinite(current) & np.isfinite(prior), current - prior, np.nan)
    denominator = np.where(prior.abs() > LIMIT, prior.abs(), np.nan)
    growth = numerator / denominator * 100
    growth = np.where(np.isfinite(growth), growth, np.nan)
    np.testing.assert_array_equal(observed.unit_growth.to_numpy(), growth)
    np.testing.assert_array_equal(
        observed.unit_surprise.to_numpy(), growth - ref.forecast_mid.to_numpy()
    )
    np.testing.assert_array_equal(observed.express_profit_yoy, prior)
    np.testing.assert_array_equal(observed.express_surprise, prior - ref.forecast_mid)
    return {
        "express_versions": len(express),
        "forecast_versions": len(forecast),
        "valid_growth": int(np.isfinite(growth).sum()),
        "valid_surprise": int(observed.unit_surprise.count()),
        "same_day_forecast_mid": int(
            ref.forecast_mid_pub.eq(ref.index.get_level_values("pub")).sum()
        ),
    }


def matrices() -> dict:
    days = read_json(OUT / "days.json")
    seen = []
    for start, h in days["spans"].items():
        where = OUT / "days" / (start + ".json")
        check_pin(where, h)
        span = read_json(where)
        ref = read_json(BASE / "history_spans" / f"{start}_{span['last']}.json")
        assert span["prefix"] == ref["market_prefix"]
        seen.extend(span["days"])
    assert len(seen) == len(set(seen)) == days["days"] and sorted(seen) == seen
    contents = read_json(OUT / "matrices.json")
    assert len(contents) == 59
    for key, item in contents.items():
        column = Path(key + ".json")
        old = BASE / "matrix_receipts/maintenance" / column
        rebuilt = OUT / "base_rebuild/matrix_receipts/maintenance" / column
        check_pin(old, item["parent_receipt"])
        check_pin(rebuilt, item["rebuilt_receipt"])
        assert read_json(OUT / "matrices" / column) == item
        lhs, rhs = read_json(old), read_json(rebuilt)
        assert lhs["matrix_file_sha256"] == rhs["matrix_file_sha256"] == item["sha256"]
        assert lhs["days_sha256"] == rhs["days_sha256"]
        check_pin(rebuilt.with_name(rebuilt.stem + "_days.json"), rhs["days_sha256"])
    return {
        "days": len(seen),
        "groups_of_days": len(days["spans"]),
        "matched_matrices": len(contents),
    }


def models() -> dict:
    inventory = read_json(BASE / "input_inventory.json")["groups"]
    refs = read_json(OUT / "training.json")
    seed_ids = (42, 61, 82)
    assert set(refs["group_receipts"]) == {*inventory, "yearend_2025"}
    times = []
    membership = {c: [] for c in CHANGED}
    for group, h in refs["group_receipts"].items():
        folder = OUT / "models" / group
        check_pin(folder / "receipt.json", h)
        rec = read_json(folder / "receipt.json")
        for n, v in rec["files"].items():
            check_pin(folder / n, v)
        parent = source_model(group)
        check_pin(parent / "receipt.json", rec["parent_receipt"])
        spec = read_json(parent / "receipt.json")
        ident = rec["identity"]
        assert ident["asof"] == spec["identity"]["asof"] and ident["freeze"] == sha(
            OUT / "freeze.json"
        )
        assert ident["recipe"] == inventory["tail" if group == "yearend_2025" else group]["recipe"]
        assert ident["events"] == sha(OUT / "events.parquet") and ident["matrix_inputs"] == sha(
            folder / "matrix_inputs.json"
        )
        cols = rec["arms"]["full"]["columns"]
        assert cols == spec["arms"]["full"]["columns"]
        used = set(CHANGED).intersection(cols)
        for f in used:
            membership[f].append(group)
        for use, inp in read_json(folder / "matrix_inputs.json").items():
            assert set(inp["changed"]) == used and set(inp["unchanged_columns"]) == set(cols) - used
            where = (
                YEAR / "fit/audit/matrix_receipts/maintenance/tail"
                if group == "yearend_2025"
                else BASE / "matrix_receipts/maintenance" / group
            ) / (use + ".json")
            check_pin(where, inp["parent_receipt"])
            pin = read_json(where)
            assert all(
                pin[n] == inp[n]
                for n in (
                    "rows",
                    "bounds",
                    "maturity",
                    "label_sha256",
                    "weight_sha256",
                    "keys_sha256",
                )
            )
            assert (
                pin["maturity"] <= ident["asof"]
                and pin["matrix_file_sha256"] == inp["a20_matrix_sha256"]
            )
        order = read_json(folder / "full/calibration_order.json")
        assert sorted(x["seed"] for x in order) == list(seed_ids)
        for seed in seed_ids:
            rel = Path("full") / f"seed{seed}.json"
            old, new = (read_json(q / rel) for q in (parent, folder))
            diff = {k for k in new["input"] if new["input"][k] != old["input"][k]}
            assert diff == {"train_matrix_sha256", "validation_matrix_sha256"}
            assert new["input"].keys() == old["input"].keys() and new["input"]["columns"] == cols
            assert (
                new["seed"] == seed
                and new["device"] == "cuda:0"
                and new["updater"] == "grow_gpu_hist"
            )
            gpu = new["gpu"]
            assert gpu["n_pid_samples"] > 0 and new["machine"] == rec["hardware"]
            assert gpu["uuid"] == rec["hardware"]["device"]["uuid"]
            check_pin(folder / "full" / f"seed{seed}.joblib", new["file_sha256"])
            times.append((gpu["start_utc"], gpu["end_utc"]))
    assert len(times) == refs["fits"] == 48 and len(set(times)) == 48
    fixed = read_json(OUT / "models/yearend_2025/matrix_inputs.json")
    assert fixed["calibration"]["maturity"] == "20251231"
    repeated = {}
    for seed in seed_ids:
        first, second = (
            read_json(OUT / "models" / group / "full" / f"seed{seed}.json")
            for group in ("tail", "yearend_2025")
        )
        assert (
            first["input"] == second["input"]
            and first["gpu"]["start_utc"] < second["gpu"]["start_utc"]
        )
        repeated[str(seed)] = first["booster_sha256"] == second["booster_sha256"]
    return {
        "groups": len(refs["group_receipts"]),
        "independent_fits": len(times),
        "column_presence": membership,
        "fixed_2026_asof": "20251231",
        "fixed_2026_last_mature_label": fixed["calibration"]["maturity"],
        "independent_same_input_tail_boosters_match": repeated,
    }


def scores() -> dict:
    pins = read_json(OUT / "scores.json")
    inputs = read_json(OUT / "score_inputs.json")
    observed = {}
    for name, g, where in routes():
        path = OUT / "scores" / name / "receipt.json"
        check_pin(path, pins[name])
        rec = read_json(path)
        check_pin(path.with_name("full.parquet"), rec["files"]["full.parquet"])
        check_pin(where / "full.parquet", rec["original_score_sha256"])
        check_pin(where / "receipt.json", rec["original_receipt"])
        check_pin(OUT / "models" / g / "receipt.json", rec["models_sha256"])
        old = read_json(where / "receipt.json")
        assert inputs["groups"][name] == rec["group"] == g and rec["dates"] == old["dates"]
        assert (
            rec["asof"] == old["asof"]
            and rec["original_no_score"] == old["unscorable_days"]["full"]
        )
        for d, src in rec["day_sources"].items():
            assert (
                src["qualification"] == old["day_sources"][d]["qualification"]
                and src["input_sha256"] == inputs["dates"][d]
            )
        absent = rec["unscorable_days"]["full"]
        assert rec["new_rows"] == sum(
            x["eligible_rows"] for d, x in rec["day_sources"].items() if d not in absent
        )
        assert rec["aa_seeds"] == 3 * rec["aa_rows"]
        observed[name] = {
            "days": len(rec["dates"]),
            "aa_rows": rec["aa_rows"],
            "new_rows": rec["new_rows"],
            "old_unranked": len(rec["original_no_score"]),
            "new_unranked": len(absent),
        }
    assert len(observed) == len(pins) == 24 and len(inputs["dates"]) == 1921
    return {
        "unique_input_days": len(inputs["dates"]),
        "routes": observed,
        "aa_rows": sum(r["aa_rows"] for r in observed.values()),
    }


def window_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    details = pd.read_csv(
        OUT / "window_metrics.csv",
        dtype={"window": str, "start": str, "end": str, "peak": str, "bottom": str},
        float_precision="round_trip",
    )
    contrasts = pd.read_csv(
        OUT / "paired_windows.csv", dtype={"window": str}, float_precision="round_trip"
    ).set_index("window")
    external = pd.read_csv(
        YEAR / "eight_year_comparison.csv", dtype={"year": str, "left": str, "right": str}
    ).set_index("year")
    bounds = {
        "main": ("20181126", "20251212"),
        "extended": ("20181126", "20261029"),
        "stress": ("20230508", "20240205"),
        **{s: (str(r.left), str(r.right)) for s, r in external.iterrows()},
    }
    assert set(contrasts.index) == set(bounds) and len(details) == 2 * len(bounds)
    for name, (left, right) in bounds.items():
        rows = details.loc[details.window.eq(name)]
        assert (
            set(rows.arm) == {"A2.0", "A2.4"}
            and rows.start.eq(left).all()
            and rows.end.eq(right).all()
        )
        if name in external.index:
            np.testing.assert_allclose(
                contrasts.loc[name, ["sse_return", "csi100_return"]].astype(float),
                external.loc[name, ["sse", "csi100"]].astype(float),
                atol=1e-12,
                rtol=0,
            )
    return details, contrasts, external


def check_ledgers(details: pd.DataFrame, external: pd.DataFrame) -> tuple[dict, dict]:
    checks = {}
    books = {}
    manifests = {a: read_json(OUT / ("accounts_" + a + ".json")) for a in ("A2.0", "A2.4")}
    for scope in original.SCOPES:
        target = OUT / "accounts" / scope
        for arm in manifests:
            note = target / (arm + ".json")
            check_pin(note, manifests[arm][scope])
            pin = read_json(note)
            check_pin(original.baseline(scope) / "receipt.json", pin["control"])
            folder = original.baseline(scope) if arm == "A2.0" else target / "candidate"
            rec = original.verify_closed(folder)
            if arm == "A2.0":
                checks[scope] = len(pin["identical_tables"])
            else:
                check_pin(folder / "receipt.json", pin["candidate"])
                assert pin["scores"] == sha(OUT / "scores.json")
                assert rec["input"]["source_identity"] == pin["market"]
            assert (
                rec["stats"]["capital"] == original.CASH
                and rec["stats"]["start_equity"] == original.CASH
            )
            nav = pd.read_parquet(folder / "daily_nav.parquet")
            for row in details.loc[details.arm.eq(arm)].to_dict("records"):
                name = row["window"]
                if not (
                    scope == name or scope == "rolling" and name in ("main", "extended", "stress")
                ):
                    continue
                w = nav.loc[nav.trade_date.between(row["start"], row["end"])]
                value = w.total_value
                mdd = float((1 - value / value.cummax()).max())
                compounded = value.iat[-1] / value.iat[0]
                expected = (
                    compounded - 1,
                    compounded ** (252 / (len(w) - 1)) - 1,
                    natural(value.iat[0], value.iat[-1], row["start"], row["end"]),
                    mdd,
                )
                np.testing.assert_allclose(
                    [row[k] for k in ("return", "cagr", "natural_cagr", "mdd")],
                    expected,
                    rtol=1e-12,
                    atol=1e-14,
                )
                if name == "main":
                    books[arm] = w
                elif name in external.index and arm == "A2.0":
                    np.testing.assert_allclose(
                        [row["return"], row["mdd"]],
                        external.loc[name, ["fixed_net_return", "fixed_mdd"]].astype(float),
                        rtol=0,
                        atol=1e-12,
                    )
        assert checks[scope] == 10
    return checks, books


def check_differences(details: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    for name, pair in contrasts.iterrows():
        d = details.loc[details.window.eq(name)].set_index("arm")
        a, b = d.loc["A2.0"], d.loc["A2.4"]
        for k in ("cagr", "natural_cagr", "return", "fees", "mean_exposure", "end_equity"):
            np.testing.assert_allclose(pair[k + "_change"], b[k] - a[k], rtol=0, atol=1e-12)
        assert pair["mdd_narrow"] == a["mdd"] - b["mdd"]
    cash = read_json(OUT / "cash_comparison.json")
    for name, rec in cash.items():
        if rec["available"]:
            parts = sum(
                rec[n]
                for n in (
                    "stock_weight_contribution",
                    "stock_composition_and_trading",
                    "fee_rate_contribution",
                )
            )
            np.testing.assert_allclose(
                parts, contrasts.loc[name, "return_change"], rtol=1e-10, atol=1e-12
            )
        else:
            assert rec["unidentified_dates"]


def accounts() -> dict:
    details, contrasts, external = window_tables()
    checks, books = check_ledgers(details, external)
    check_differences(details, contrasts)
    verdict = read_json(OUT / "verdict.json")
    assert (verdict["block_days"], verdict["replicates"], verdict["seed"]) == (20, 2000, 20261208)
    ci = paired_intervals(books["A2.0"], books["A2.4"])
    assert ci == verdict["intervals"]
    ruling = decide(
        contrasts.loc["main"],
        contrasts.loc["stress"],
        [contrasts.loc[s] for s in original.SCOPES[1:]],
        ci,
    )
    assert all(verdict[k] == v for k, v in ruling.items())
    return {
        "pairs": len(checks),
        "aa_tables": checks,
        "windows": len(contrasts),
        "historical_candidate": ruling["historical_candidate"],
    }


def run() -> None:
    evidence = freeze()
    note = read_json(OUT / "metrics_note.json")
    assert note["freeze"] == sha(OUT / "freeze.json")
    check_pin(ROOT / note["path"], note["sha256"])
    check_pin(OUT / "events.parquet", read_json(OUT / "events.json")["sha256"])
    verdict = read_json(OUT / "verdict.json")
    for n, h in verdict["files"].items():
        check_pin(OUT / n, h)
    serving = read_json(OUT / "serving_audit.json")
    assert all(sha(OUT / (n + ".json")) == h for n, h in serving["inputs"].items())
    assert len({r["route"] for r in serving["samples"]}) == 24
    report = ROOT / "docs/reports/v2_a24_express_units_20261208.md"
    names = [
        "freeze",
        "metrics_note",
        "events",
        "days",
        "matrices",
        "training",
        "score_inputs",
        "serving_audit",
        "scores",
        "accounts_A2.0",
        "accounts_A2.4",
        "verdict",
    ]
    methods = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in sorted(Path(__file__).parent.glob("a24_*.py"))
    }
    save(
        OUT / "verification.json",
        {
            "source": "本地 TuShare 结构化存档及其签名派生物",
            "frozen_at": evidence["at"],
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "python": platform.python_version(),
            "event_check": verify_events(),
            "matrix_check": matrices(),
            "model_check": models(),
            "score_check": scores(),
            "account_check": accounts(),
            "files": {n + ".json": sha(OUT / (n + ".json")) for n in names},
            "methods": methods,
            "report": sha(report),
        },
    )
    print("原料至 48 个拟合、24 段榜单、九对原生现金账及主窗区间全部复核", flush=True)


if __name__ == "__main__":
    run()
