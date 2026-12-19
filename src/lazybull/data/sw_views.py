"""日更固定引用、模型收盘视图和只读持仓展示。"""

import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .sw_store import (
    BASE_FILES,
    READY,
    SCHEMA_VERSION,
    STORE,
    Json,
    atomic_write,
    base_ref_at,
    checked_bytes,
    decode_json,
    digest,
    frame_at,
    generation_manifest,
    load_base,
    read_head,
    reference,
    safe_path,
)
from .sw_transition import HistoryIndex, empty_deltas, groups_at, visible_deltas

DISPLAY_COLUMNS = [
    "ts_code",
    "sw_version",
    "ind_code",
    "l1_code",
    "l2_code",
    "l1_name",
    "l2_name",
    "l3_name",
    "index_code",
    "sw_industry_code",
    "sw_l1_code",
    "l2_named_key",
    "industry_finance_state",
]
LEGACY_FIELDS = {"industry_events", "tls_verified", "industry_codes"}
RECEIPT_FIELDS = {
    "schema_version",
    "provider",
    "day",
    "status",
    "base_ref",
    "base_sha256",
    "observation_ref",
    "last_success_at",
    "view_ref",
    "visible_digest",
    "display_ref",
    "display_sha256",
    "counts",
    "gaps",
}


def day_path_for_receipt(day: str) -> str:
    if not re.fullmatch(r"[0-9]{8}", day):
        raise ValueError(f"申万视图日期无效 {day!r}")
    date.fromisoformat(day)
    return f"{READY}/{day}.json"


def industry_receipt(data: Json, day: str) -> Json | None:
    if data.get("day") != day or not isinstance(data.get("industry"), dict):
        raise ValueError(f"申万 {day} 就绪回执结构错误")
    industry = data["industry"]
    if set(industry) == LEGACY_FIELDS:
        if type(industry["tls_verified"]) is bool and all(
            type(industry[key]) is int and industry[key] >= 0
            for key in ("industry_events", "industry_codes")
        ):
            return None
    if not RECEIPT_FIELDS <= set(industry) or industry.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"申万 {day} 行业回执版本或字段错误")
    if industry["day"] != day or industry["provider"] != "tushare":
        raise ValueError(f"申万 {day} 行业回执来源或日期错误")
    if industry["status"] not in {"success", "degraded", "historical"}:
        raise ValueError(f"申万 {day} 行业回执状态错误")
    return industry


def _read_receipt(root: Path, day: str) -> tuple[bool, Json | None]:
    relative = day_path_for_receipt(day)
    try:
        payload = safe_path(root, relative).read_bytes()
    except FileNotFoundError:
        return False, None
    return True, industry_receipt(decode_json(payload, relative), day)


def _file_state(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def base_state(root: Path, base: Json | None) -> tuple:
    if base:
        folder = base["path"].rsplit("/", 1)[0]
        return tuple(
            _file_state(safe_path(root, f"{folder}/{Path(path).name}"))
            for path in BASE_FILES.values()
        )
    return tuple(_file_state(safe_path(root, path)) for path in BASE_FILES.values())


@lru_cache(maxsize=8)
def _cached_base(
    root: Path,
    path: str,
    sha: str,
    state: tuple,
) -> tuple[pd.DataFrame, pd.DataFrame, HistoryIndex]:
    history, codes = load_base(root, {"path": path, "sha256": sha} if path else {})
    return history, codes, HistoryIndex(history)


def _indexed_base(root: Path, base: Json | None) -> tuple[pd.DataFrame, pd.DataFrame, HistoryIndex]:
    ref = base or {"path": "", "sha256": ""}
    return _cached_base(root, ref["path"], ref["sha256"], base_state(root, base))


def base_tables(root: Path, base: Json | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    history, codes, _ = _indexed_base(root.resolve(), base)
    return history, codes


@lru_cache(maxsize=8)
def _cached_generation(
    root: Path,
    gen_path: str,
    gen_sha: str,
    base_path: str,
    base_sha: str,
    state: tuple,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = {"path": gen_path, "sha256": gen_sha}
    manifest = generation_manifest(root, ref, {"path": base_path, "sha256": base_sha})
    return tuple(frame_at(root, ref, manifest, key) for key in ("events", "codes"))


def _generation_tables(root: Path, base: Json, ref: Json) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = generation_manifest(root, ref, base)
    state = tuple(
        _file_state(safe_path(root, manifest["files"][key]["path"])) for key in ("events", "codes")
    )
    return _cached_generation(root, ref["path"], ref["sha256"], base["path"], base["sha256"], state)


@dataclass(frozen=True)
class View:
    day: str
    ref: Json
    visible_digest: str
    changed: bool
    _frame: pd.DataFrame

    def groups(self, index: pd.Index | None = None) -> pd.DataFrame:
        if index is None:
            return self._frame.copy()
        frame = self._frame.reindex(index)
        frame["industry_known"] = frame.ind_code.notna()
        frame["evidence"] = frame.evidence.fillna("none")
        frame["selection_state"] = frame.selection_state.fillna("no_visible_industry")
        frame["industry_finance_state"] = frame.industry_finance_state.fillna("unresolved")
        return frame

    def display(self) -> pd.DataFrame:
        return self._frame.rename_axis("ts_code").reset_index()[DISPLAY_COLUMNS]

    def industry_frame(self) -> pd.DataFrame:
        """适配基础特征及原行业上限使用的行业码和层级。"""
        return self.display().assign(
            sw_code=self._frame.sw_industry_code.to_numpy(),
            sw_industry=self._frame.l2_name.to_numpy(),
            sw_l1=self._frame.l1_name.to_numpy(),
            sw_l2=self._frame.l2_name.to_numpy(),
            sw_l3=self._frame.l3_name.to_numpy(),
            sw_l2_code=self._frame.sw_industry_code.to_numpy(),
            sw_l3_code=self._frame.ind_code.to_numpy(),
        )


def display_digest(frame: pd.DataFrame) -> str:
    payload = frame.loc[frame.ind_code.notna(), DISPLAY_COLUMNS].sort_values("ts_code")
    return digest(payload.to_csv(index=False, lineterminator="\n").encode("utf-8"))


@lru_cache(maxsize=16)
def _full_view(
    root: Path,
    day: str,
    encoded: bytes,
    base_files: tuple,
    generation_files: tuple,
) -> View:
    ref = decode_json(encoded, day)
    base = ref["base_ref"]
    gen = ref["generation_ref"]
    history, base_codes, timeline = _indexed_base(root, base)
    events, codes = _generation_tables(root, base, gen) if gen else (empty_deltas(), base_codes)
    frame = groups_at(history, events, base_codes, codes, day, timeline=timeline)
    display = frame.rename_axis("ts_code").reset_index()
    return View(day, ref, display_digest(display), not visible_deltas(events, day).empty, frame)


def make_view(root: Path, day: str, ref: Json) -> View:
    base, gen = ref["base_ref"], ref["generation_ref"]
    generation_files = ()
    if gen:
        manifest = generation_manifest(root, gen, base)
        generation_files = tuple(
            _file_state(safe_path(root, manifest["files"][key]["path"]))
            for key in ("events", "codes")
        )
    from .sw_store import json_bytes

    return _full_view(
        root.resolve(), day, json_bytes(ref), base_state(root, base), generation_files
    )


def verify_projection(payload: bytes, receipt: Json, day: str) -> pd.DataFrame:
    ref = receipt["display_ref"]
    expected = f"{READY}/sw/{day}/{receipt['visible_digest']}.parquet"
    if ref["path"] != expected or ref["sha256"] != receipt["display_sha256"]:
        raise ValueError(f"申万展示引用错误 {day}")
    from .sw_store import verify_bytes

    verify_bytes(ref["path"], payload, ref["sha256"])
    frame = pd.read_parquet(BytesIO(payload))
    if (
        list(frame.columns) != DISPLAY_COLUMNS
        or not frame.ts_code.is_unique
        or frame.ts_code.isna().any()
    ):
        raise ValueError(f"申万展示表结构错误 {day}")
    if display_digest(frame) != receipt["visible_digest"]:
        raise ValueError(f"申万展示可见摘要错误 {day}")
    return frame


def validate_receipt(root: Path, day: str, industry: Json) -> View:
    ref = industry["view_ref"]
    if (
        industry["base_ref"] != ref["base_ref"]
        or industry["base_sha256"] != ref["base_ref"]["sha256"]
    ):
        raise ValueError(f"申万底表引用错误 {day}")
    view = make_view(root, day, ref)
    if view.visible_digest != industry["visible_digest"]:
        raise ValueError(f"申万可见输入摘要错误 {day}")
    display_ref = industry["display_ref"]
    pattern = rf"{READY}/sw/{day}/[a-f0-9]{{64}}\.parquet"
    verify_projection(checked_bytes(root, display_ref, pattern), industry, day)
    feature = industry.get("base_feature_ref")
    if feature is not None:
        pattern = rf"features/a20_base/sw/{day}/{view.visible_digest}\.parquet"
        checked_bytes(root, feature, pattern)
    observation = industry["observation_ref"]
    if observation:
        checked_bytes(root, observation, rf"{STORE}/attempts/[A-Za-z0-9_-]+\.json")
    return view


def resolve_view(root: Path, day: str, *, pinned: Json | None = None) -> View:
    """已发布日独立验证；离线日只读取已提交的一代。"""
    day_path_for_receipt(day)
    if pinned is not None:
        return make_view(root, day, pinned)
    published, industry = _read_receipt(root, day)
    if industry is not None:
        return validate_receipt(root, day, industry)
    base = base_ref_at(root)
    head = read_head(root, base) if base and not published else None
    return make_view(
        root, day, {"base_ref": base, "generation_ref": head and head["generation_ref"]}
    )


def publish_projection(root: Path, view: View) -> Json:
    relative = f"{READY}/sw/{view.day}/{view.visible_digest}.parquet"
    path = safe_path(root, relative)
    frame = view.display().loc[lambda rows: rows.ind_code.notna()].reset_index(drop=True)
    if not path.is_file():
        atomic_write(path, frame.to_parquet(index=False))
    payload = path.read_bytes()
    ref = reference(relative, payload)
    verify_projection(
        payload,
        {
            "display_ref": ref,
            "display_sha256": ref["sha256"],
            "visible_digest": view.visible_digest,
        },
        view.day,
    )
    return ref


def native_view(root: Path, day: str) -> View | None:
    """旧部署可继续使用原接口，已接管部署统一按日解析。"""
    _, receipt = _read_receipt(root, day)
    if receipt is not None:
        return validate_receipt(root, day, receipt)
    return resolve_view(root, day) if base_ref_at(root) else None


def check_frozen_features(root: Path, view: View, *, allow_infer: bool = False) -> bool:
    """已有当日通用推理缓存可由独立 A2.0 缓存代替；训练母表保持固定。"""
    if not view.changed:
        return False
    replace_infer = False
    for family in ("cs_infer", "cs_train"):
        path = root / "features" / family / f"{view.day}.parquet"
        if not path.is_file():
            continue
        metadata = pq.read_schema(path).metadata or {}
        attrs = decode_json(metadata.get(b"PANDAS_ATTRS", b"{}"), str(path))
        if attrs.get("sw_visible_digest") == view.visible_digest:
            continue
        if family == "cs_infer" and allow_infer:
            replace_infer = True
        else:
            raise ValueError(f"A2.0 {view.day} 固定行业摘要与不可覆盖的分区冲突 {path}")
    return replace_infer


def anchored_feature(root: Path, day: str) -> Path | None:
    _, receipt = _read_receipt(root, day)
    ref = receipt and receipt.get("base_feature_ref")
    return safe_path(root, ref["path"]) if ref else None


def trading_frames(
    root: Path, day: str, sessions: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """宿主注入上一开市日与今日收盘视图。"""
    close = native_view(root, day)
    if close is None:
        return None
    previous = next((stamp for stamp in reversed(sessions) if stamp < day), None)
    before = (
        resolve_view(root, previous).industry_frame()
        if previous
        else close.industry_frame().iloc[:0]
    )
    return before, close.industry_frame()


def pinned_display(root: Path, day: str) -> pd.DataFrame | None:
    """展示只读已发布投影。已接管根若缺当日文件，显式报错。"""
    published, receipt = _read_receipt(root, day)
    if receipt:
        display_ref = receipt["display_ref"]
        payload = checked_bytes(root, display_ref, rf"{READY}/sw/{day}/[a-f0-9]{{64}}\.parquet")
        return verify_projection(payload, receipt, day)
    if not published and base_ref_at(root):
        raise FileNotFoundError(f"已接管申万根缺 {day} 的展示回执")
    return None
