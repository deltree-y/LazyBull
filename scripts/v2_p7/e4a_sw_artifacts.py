"""研究证据写域、原件冻结、原子发布及离线验签。"""

import json
import platform
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pyarrow.parquet as pq

from src.lazybull.data.market_history import day_path, market_calendar
from src.lazybull.data.sw_industry_pit import market_close

from .e4a_sw_source import first_close, local_time, pin_inputs

REPORT_ROOT = Path("data/reports/v2_e4a_sw_transition_20261219")
PROTOCOL = Path("docs/plans/v2_stage2_e4a_sw_history_tushare_transition_20261219.md")
SAMPLES = ["20121123", "20230606", "20240205", "20261019"]
REFERENCE = ["raw/sw_industry_history.parquet", "clean/sw_industry_code_table.parquet"]
DISPLAY = ["raw/shenwan_industry.parquet", "clean/sw_industry_pit.parquet"]
STOCK = "clean/stock_basic.parquet"
CALENDAR = "raw/trade_cal.parquet"
STOCK_FIELDS = ["ts_code", "market", "list_date", "delist_date", "list_status", "name"]
QUOTE_FIELDS = [
    "ts_code",
    "trade_date",
    "is_st",
    "is_suspended",
    "tradable",
    "list_days",
    "is_limit_up",
    "is_limit_down",
]
REQUIRED = {
    "freeze.json",
    "verdict.json",
    "history_check.json",
    "fault_check.json",
    "members.parquet",
    "deltas.parquet",
    "diff.parquet",
    "coverage.csv",
    "exclusion_ledger.parquet",
    "code_changes.parquet",
    "transition_decisions.parquet",
    "input_check.json",
    "source_status.json",
}


def evidence_dir(project: Path, run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run_id 只接受字母、数字、下划线和短横线")
    root = (project / REPORT_ROOT).resolve()
    expected = project.resolve() / REPORT_ROOT
    if root != expected:
        raise ValueError("证据根经过重定向")
    run = (root / run_id).resolve()
    if run != root / run_id:
        raise ValueError("run 目录经过重定向")
    return run


def atomic(path: Path, write: Callable[[Path], Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    if temp.exists() or temp.is_symlink():
        raise FileExistsError(f"临时证据已存在 {temp.name}")
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    content = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
    atomic(path, lambda temp: temp.write_text(content + "\n", encoding="utf-8", newline="\n"))


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    atomic(path, lambda temp: frame.to_parquet(temp, index=False))


def _file_info(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": pin_inputs([path])[path]}


def _copy_checked(path: Path, dest: Path, expected: str) -> None:
    atomic(dest, lambda temp: shutil.copyfile(path, temp))
    if any(value != expected for value in pin_inputs([path, dest]).values()):
        raise ValueError(f"input_changed {path.name}")


def _dated_paths(root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    quotes = {
        p.stem.replace("-", ""): p
        for p in (root / "clean/daily").glob("????-??-??.parquet")
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", p.stem)
    }
    receipts = {
        p.stem: p
        for p in (root / "features/value_daily_ready").glob("????????.json")
        if re.fullmatch(r"[0-9]{8}", p.stem)
    }
    return quotes, receipts


def _quote(path: Path, day: str) -> pd.DataFrame:
    schema = pq.read_schema(path).names
    frame = pd.read_parquet(path, columns=[c for c in QUOTE_FIELDS if c in schema])
    keys = frame.ts_code.astype("str")
    if (
        frame.empty
        or keys.isna().any()
        or keys.duplicated().any()
        or not frame.trade_date.astype("str").fillna("").eq(day).all()
    ):
        raise ValueError(f"清洗行情不完整 {day}")
    return frame


def _comparison_day(
    roots: Path,
    closed: list[str],
    quotes: dict[str, Path],
    receipts: dict[str, Path],
) -> tuple[str | None, Path | None]:
    for day in reversed(closed):
        if day not in receipts:
            continue
        receipt = read_json(receipts[day])
        path = day_path(roots, "clean/daily", day)
        expected = receipt["daily_identities"].get(path.relative_to(roots).as_posix())
        actual = pin_inputs([path])[path]
        if receipt["day"] != day or actual is None or expected != actual:
            raise ValueError(f"当日资料回执损坏 {day}，清洗行情身份无法核对")
        _quote(path, day)
        return day, receipts[day]
    latest = next((day for day in reversed(closed) if day in quotes), None)
    return latest, None


def _identities(project: Path) -> dict:
    relative = [
        PROTOCOL,
        Path("pyproject.toml"),
        Path("src/lazybull/data/sw_industry_pit.py"),
        Path("src/lazybull/data/market_history.py"),
        Path("src/lazybull/data/tushare_client/core.py"),
        Path("src/lazybull/data/ensure.py"),
        Path("src/lazybull/data/structured_sync.py"),
        Path("src/lazybull/common/data_network.py"),
        Path("src/lazybull/universe/base.py"),
    ]
    paths = [project / path for path in relative]
    paths.extend(sorted((project / "scripts/v2_p7").glob("e4a_sw_*.py")))
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
    return {
        "git_head": head,
        "code": {p.relative_to(project).as_posix(): h for p, h in pin_inputs(paths).items()},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            **{pkg: version(pkg) for pkg in ("pandas", "pyarrow", "tushare", "requests")},
        },
    }


def _record_projection(
    path: Path,
    projection: Path,
    frame: pd.DataFrame,
    root: Path,
    run: Path,
    digest: str,
) -> dict:
    write_frame(projection, frame)
    return {
        "original": path.relative_to(root).as_posix(),
        "original_sha256": digest,
        "path": projection.relative_to(run).as_posix(),
        "fields": list(frame.columns),
        **_file_info(projection),
    }


def _core_inputs(
    root: Path,
    run: Path,
    pins: dict[Path, str | None],
) -> dict:
    copies = {}
    for relative in [*REFERENCE, CALENDAR]:
        path = root / relative
        dest = run / "baseline" / relative
        digest = pins[path]
        if digest is None:
            raise FileNotFoundError(f"历史复算缺少 {relative}")
        _copy_checked(path, dest, digest)
        copies[relative] = {"path": dest.relative_to(run).as_posix(), **_file_info(dest)}
    return copies


def _sample_paths(
    root: Path,
    sessions: list[str],
    day: str | None,
    now: pd.Timestamp,
) -> dict[str, Path]:
    checkpoint = first_close(sessions, now)
    before = [d for d in sessions if checkpoint is None or d < checkpoint]
    dates = {*SAMPLES, *before[-1:]}
    if day:
        dates.add(day)
    if checkpoint:
        dates.add(checkpoint)
    return {date: day_path(root, "clean/daily", date) for date in sorted(dates)}


def freeze(project: Path, run: Path, now: pd.Timestamp) -> tuple[dict, dict[Path, str | None]]:
    root = project / "data"
    core = [root / relative for relative in [*REFERENCE, CALENDAR, STOCK, *DISPLAY]]
    initial = pin_inputs(core)
    sessions = market_calendar(root)
    local = local_time(now)
    closed = [d for d in sessions if d <= local.strftime("%Y%m%d")]
    if closed and market_close(closed[-1]) > local:
        closed.pop()
    quotes, receipts = _dated_paths(root)
    day, receipt = _comparison_day(root, closed, quotes, receipts)
    days = _sample_paths(root, sessions, day, now)
    pins = {**initial, **pin_inputs([*days.values(), *([receipt] if receipt else [])])}
    copies = _core_inputs(root, run, pins)
    if receipt:
        destination = run / "baseline" / "receipts" / receipt.name
        _copy_checked(receipt, destination, pins[receipt])
        copies["receipt"] = {
            "path": destination.relative_to(run).as_posix(),
            **_file_info(destination),
        }
        if read_json(destination)["daily_identities"][days[day].relative_to(root).as_posix()] != (
            pins[days[day]]
        ):
            raise ValueError(f"input_changed {day} 回执与冻结行情摘要不符")
    stock = root / STOCK
    stock_frame = pd.read_parquet(stock)
    stock_projection = _record_projection(
        stock,
        run / "baseline/stock_projection.parquet",
        stock_frame[[field for field in STOCK_FIELDS if field in stock_frame]],
        root,
        run,
        pins[stock],
    )
    samples = {
        d: (
            _record_projection(
                path, run / f"baseline/samples/{d}.parquet", _quote(path, d), root, run, pins[path]
            )
            if pins[path]
            else None
        )
        for d, path in days.items()
    }
    result = {
        **_identities(project),
        "started_at": now.isoformat(),
        "timezone": "Asia/Shanghai",
        "D": day,
        "receipt_verified": receipt is not None,
        "latest_clean_day": max(quotes, default=None),
        "latest_receipt_day": max(receipts, default=None),
        "inputs": {p.relative_to(root).as_posix(): h for p, h in pins.items()},
        "copies": copies,
        "stocks": stock_projection,
        "samples": samples,
        "parameters": {
            "version": "SW2021",
            "current_flag": "Y",
            "page_limit": 2000,
            "sample_days": SAMPLES,
            "close": "15:00:00",
        },
        "criteria": {
            "historical_comparison": "assert_frame_equal(check_exact=True)",
            "source_comparison": "L1 union vs independent stock and three level keys",
            "coverage_limit": "applicable MDE / 10",
            "sensitivity_limit": "applicable MDE / 4",
            "coverage_gate_registered": False,
        },
    }
    write_json(run / "freeze.json", result)
    if changed_inputs(pins):
        raise ValueError("input_changed 冻结期间原件变化")
    return result, pins


def changed_inputs(pins: dict[Path, str | None]) -> list[str]:
    return sorted(str(path) for path, value in pin_inputs(pins).items() if value != pins[path])


def _files(run: Path) -> dict[str, dict]:
    result = {}
    for path in sorted(run.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(run.resolve()):
            raise ValueError("证据含重定向路径")
        if path.is_file() and path != run / "manifest.json":
            if path.name.endswith(".tmp"):
                raise ValueError("存在未发布证据")
            result[path.relative_to(run).as_posix()] = _file_info(path)
    return result


def seal(run: Path, frozen: dict) -> None:
    files = _files(run)
    if not REQUIRED.issubset(files):
        raise ValueError("证据未齐，不能封存")
    write_json(run / "manifest.json", {"schema": 1, "files": files, "identity": frozen})


def verify(run: Path) -> dict:
    manifest_path = run / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("证据未完成，缺少有效 manifest")
    manifest = read_json(manifest_path)
    files = _files(run)
    if manifest["schema"] != 1 or files != manifest["files"] or not REQUIRED.issubset(files):
        raise ValueError("证据清单或文件摘要不符")
    if read_json(run / "freeze.json") != manifest["identity"]:
        raise ValueError("冻结身份与清单不符")
    return manifest
