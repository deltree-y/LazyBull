"""在各评分段两端及质量门拒绝日复核 A2.4 模型真正收到的值。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a24_inputs import (
    CHANGED,
    OUT,
    Values,
    check_pin,
    read_json,
    replace_inputs,
    save,
    sha,
)
from scripts.v2_p7.a24_score_inputs import frame_path, routes, source_model
from scripts.v2_p7.a24_scores import signal


def run() -> None:
    logger.remove()
    path = OUT / "serving_audit.json"
    identity = {
        n: sha(OUT / (n + ".json"))
        for n in ("freeze", "events", "training", "score_inputs", "scores")
    }
    if path.exists():
        assert read_json(path)["inputs"] == identity
        return
    lookup = Values()
    samples = []
    for route, group, old in routes():
        ref = read_json(old / "receipt.json")
        new = read_json(OUT / "scores" / route / "receipt.json")
        excluded = [p["unscorable_days"]["full"] for p in (ref, new)]
        chosen = sorted({*excluded[0], *excluded[1], ref["dates"][0], ref["dates"][-1]})
        models = [signal(source_model(group)), signal(OUT / "models" / group)]
        fields = models[0].feature_columns
        assert fields == models[1].feature_columns
        stable = [f for f in fields if f not in CHANGED]
        for day in chosen:
            source = frame_path(day)
            check_pin(source, new["day_sources"][day]["input_sha256"])
            raw = pd.read_parquet(source)
            corrected = raw.copy()
            replace_inputs(corrected, fields, lookup, decayed=False)
            actual = []
            for sig, frame, reasons in zip(models, (raw, corrected), excluded, strict=True):
                if not frame.empty:
                    prepared = sig._build_model_input(pd.Timestamp(day), frame.copy())
                    assert (prepared is None) == (day in reasons)
                else:
                    assert day in reasons
                actual.append(sig._apply_serving_event_decay(frame.copy())[fields])
            pd.testing.assert_frame_equal(actual[0][stable], actual[1][stable], check_exact=True)
            expected = lookup.at(raw, decayed=True)
            for col, revised in zip(CHANGED, ("unit_growth", "unit_surprise"), strict=True):
                if col in fields:
                    for x, key in zip(actual, (col, revised), strict=True):
                        np.testing.assert_allclose(
                            x[col].to_numpy(dtype=float),
                            expected[key],
                            atol=1e-13,
                            rtol=2e-7,
                            equal_nan=True,
                            err_msg=f"{route}/{day}/{key}",
                        )
            samples.append(
                {
                    "route": route,
                    "day": day,
                    "rows": len(raw),
                    "stable_columns": len(stable),
                    "input": new["day_sources"][day]["input_sha256"],
                    "a20_accepted": day not in excluded[0],
                    "a24_accepted": day not in excluded[1],
                }
            )
    save(
        path,
        {
            "inputs": identity,
            "samples": samples,
            "route_days": len(samples),
            "rows": sum(x["rows"] for x in samples),
            "rule": "每段首尾及任一臂的全部无榜日",
        },
    )


if __name__ == "__main__":
    run()
