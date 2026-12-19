"""申万不可变文件、底表封存与单写者发布。"""

import json
import os
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import pandas as pd
from pandas.testing import assert_frame_equal

from .sw_industry_pit import HISTORY_COLUMNS, normalize_events
from .sw_mapping import CODE_FIELDS

STORE = "raw/sw_tushare"
READY = "features/value_daily_ready"
BASE_FILES = {
    "history": "raw/sw_industry_history.parquet",
    "base_codes": "clean/sw_industry_code_table.parquet",
}
SCHEMA_VERSION = 1
Json = dict[str, Any]


def digest(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def json_bytes(data: Json) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def safe_path(root: Path, relative: str) -> Path:
    """只接受根内明确的文件组件，并拒绝链接绕过。"""
    if not isinstance(relative, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", relative
    ):
        raise ValueError(f"非法申万相对路径 {relative!r}")
    if any(part in {".", ".."} for part in relative.split("/")):
        raise ValueError(f"非法申万路径组件 {relative!r}")
    path = root.resolve() / relative
    if path.resolve() != path:
        raise ValueError(f"申万路径不得通过链接跳转 {path}")
    return path


def reference(relative: str, payload: bytes) -> Json:
    return {"path": relative, "sha256": digest(payload)}


def verify_bytes(relative: str, payload: bytes, expected: str) -> bytes:
    actual = digest(payload)
    if actual != expected:
        raise ValueError(f"申万校验失败 {relative}: 预期 {expected}，实际 {actual}")
    return payload


def checked_bytes(root: Path, ref: Json, pattern: str) -> bytes:
    relative = ref["path"]
    if not re.fullmatch(pattern, relative):
        raise ValueError(f"申万引用路径类型错误 {relative!r}")
    path = safe_path(root, relative)
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"缺少申万引用 {path}，预期 {ref['sha256']}") from exc
    return verify_bytes(str(path), payload, ref["sha256"])


def decode_json(payload: bytes, location: str) -> Json:
    try:
        data = json.loads(payload)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"申万 JSON 损坏 {location}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"申万 JSON 对象无效 {location}")
    return data


def read_json(root: Path, relative: str) -> Json:
    return decode_json(safe_path(root, relative).read_bytes(), relative)


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        verify_bytes(str(tmp), tmp.read_bytes(), digest(payload))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_manifest(folder: Path, display: str, data: Json) -> Json:
    payload = json_bytes(data)
    atomic_write(folder / "manifest.json", payload)
    return reference(f"{display}/manifest.json", payload)


def _entry(payload: bytes, relative: str, frame: pd.DataFrame) -> Json:
    return {**reference(relative, payload), "rows": len(frame), "columns": list(frame.columns)}


def _freeze_file(root: Path, staging: Path, local: str, relative: str) -> Json:
    source = safe_path(root, local)
    try:
        payload = source.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"申万接管缺少原件 {source}，请从已验归档恢复") from exc
    frozen = staging / source.name
    atomic_write(frozen, payload)
    verify_bytes(str(source), source.read_bytes(), digest(payload))
    frame = pd.read_parquet(BytesIO(frozen.read_bytes()))
    if frame.empty:
        raise ValueError(f"申万原件为空 {source}，请从已验归档恢复")
    needed = HISTORY_COLUMNS if local == BASE_FILES["history"] else CODE_FIELDS
    if list(frame.columns) != needed and not set(needed) <= set(frame):
        raise ValueError(f"申万原件缺必需列 {source}")
    return _entry(payload, f"{relative}/{source.name}", frame)


def _manifest(root: Path, ref: Json, kind: str) -> Json:
    pattern = rf"{STORE}/{kind}/[a-f0-9]{{64}}/manifest\.json"
    data = decode_json(checked_bytes(root, ref, pattern), ref["path"])
    if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("files"), dict):
        raise ValueError(f"申万清单结构损坏 {ref['path']}")
    return data


def frame_at(root: Path, manifest_ref: Json, manifest: Json, name: str) -> pd.DataFrame:
    ref = manifest["files"][name]
    location = manifest_ref["path"].rsplit("/", 1)[0]
    pattern = re.escape(location) + r"/[a-z0-9_-]+\.parquet"
    frame = pd.read_parquet(BytesIO(checked_bytes(root, ref, pattern)))
    if len(frame) != ref["rows"] or list(frame.columns) != ref["columns"]:
        raise ValueError(f"申万清单行数或列名不符 {ref['path']}")
    return frame


def base_manifest(root: Path, ref: Json) -> Json:
    return _manifest(root, ref, "base")


def generation_manifest(root: Path, ref: Json, base_ref: Json) -> Json:
    result = _manifest(root, ref, "generations")
    if result["base_ref"] != base_ref:
        raise ValueError(f"申万代次底表不符 {ref['path']}")
    return result


def base_ref_at(root: Path) -> Json | None:
    pointer = safe_path(root, f"{STORE}/base.json")
    if pointer.is_file():
        ref = read_json(root, f"{STORE}/base.json")
        base_manifest(root, ref)
        return ref
    if any(safe_path(root, f"{STORE}/{name}").exists() for name in ("HEAD.json", "generations")):
        raise ValueError(f"申万已接管但缺底表索引 {pointer}")
    return None


def load_base(root: Path, ref: Json) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not ref:
        history = pd.read_parquet(safe_path(root, BASE_FILES["history"]))
        codes = pd.read_parquet(safe_path(root, BASE_FILES["base_codes"]))
    else:
        manifest = base_manifest(root, ref)
        history = frame_at(root, ref, manifest, "history")
        codes = frame_at(root, ref, manifest, "base_codes")
    return normalize_events(history), codes


def _seal_base(root: Path, observed_at: str) -> Json:
    try:
        identity = {
            key: digest(safe_path(root, source).read_bytes()) for key, source in BASE_FILES.items()
        }
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"申万接管缺少原件，请从已验归档恢复 {exc.filename}") from exc
    base_id = digest(json_bytes(identity))
    relative = f"{STORE}/base/{base_id}"
    target = safe_path(root, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=target.parent) as temp:
        staging = Path(temp)
        files = {
            key: _freeze_file(root, staging, source, relative) for key, source in BASE_FILES.items()
        }
        if {key: val["sha256"] for key, val in files.items()} != identity:
            raise ValueError("申万原件在冻结期间发生变化")
        data = {
            "schema_version": SCHEMA_VERSION,
            "archived_at": observed_at,
            "sources": BASE_FILES,
            "provenance": {"history": "申万宏源公开历史归档", "base_codes": "冻结申万分类码表"},
            "files": files,
        }
        return _finish_base(root, staging, target, relative, data)


def _finish_base(root: Path, staging: Path, target: Path, relative: str, data: Json) -> Json:
    if target.is_dir():
        ref = reference(f"{relative}/manifest.json", (target / "manifest.json").read_bytes())
        old = base_manifest(root, ref)
        if old["files"] != data["files"]:
            raise ValueError(f"申万冻结目录内容冲突 {target}")
        load_base(root, ref)
    else:
        ref = _write_manifest(staging, relative, data)
        staging.rename(target)
    atomic_write(safe_path(root, f"{STORE}/base.json"), json_bytes(ref))
    return ref


def ensure_base(root: Path, observed_at: str) -> Json:
    return base_ref_at(root) or _seal_base(root, observed_at)


def read_head(root: Path, base_ref: Json) -> Json | None:
    path = safe_path(root, f"{STORE}/HEAD.json")
    if not path.is_file():
        if _has_published_generation(root):
            raise FileNotFoundError(f"申万已发布代次但缺少指针 {path}")
        return None
    head = read_json(root, f"{STORE}/HEAD.json")
    manifest = generation_manifest(root, head["generation_ref"], base_ref)
    expected = _head(head["generation_ref"], manifest)
    if head != expected:
        raise ValueError(f"申万指针与代次清单不符 {path}")
    return head


def _has_published_generation(root: Path) -> bool:
    for path in safe_path(root, READY).glob("????????.json"):
        relative = f"{READY}/{path.name}"
        receipt = read_json(root, relative)
        if ((receipt.get("industry") or {}).get("view_ref") or {}).get("generation_ref"):
            return True
    return False


def _head(ref: Json, manifest: Json) -> Json:
    return {
        "generation_ref": ref,
        **{
            key: manifest[key]
            for key in (
                "base_ref",
                "parent_ref",
                "observed_at",
                "mode",
                "attempt_ref",
                "observation_day",
            )
        },
    }


def write_frame(path: Path, relative: str, frame: pd.DataFrame) -> Json:
    payload = frame.to_parquet(index=False)
    atomic_write(path, payload)
    restored = pd.read_parquet(path)
    assert_frame_equal(restored, frame.reset_index(drop=True), check_exact=True)
    return _entry(payload, relative, frame)


def stage_generation(
    root: Path,
    batch_id: str,
    frames: dict[str, pd.DataFrame],
    meta: Json,
) -> tuple[Json, Json]:
    relative = f"{STORE}/generations/{batch_id}"
    target = safe_path(root, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_dir():
        ref = reference(
            f"{relative}/manifest.json", safe_path(root, f"{relative}/manifest.json").read_bytes()
        )
        manifest = generation_manifest(root, ref, meta["base_ref"])
        if any(manifest[key] != meta[key] for key in ("observed_at", "parent_ref", "mode")):
            raise ValueError(f"申万代次标识冲突 {target}")
        for key, frame in frames.items():
            actual = frame_at(root, ref, manifest, key)
            assert_frame_equal(actual, frame.reset_index(drop=True), check_exact=True)
        return ref, manifest
    with TemporaryDirectory(prefix=".generation-", dir=target.parent) as temp:
        staging = Path(temp)
        files = {
            key: write_frame(staging / f"{key}.parquet", f"{relative}/{key}.parquet", frame)
            for key, frame in frames.items()
        }
        manifest = {**meta, "schema_version": SCHEMA_VERSION, "files": files}
        ref = _write_manifest(staging, relative, manifest)
        staging.rename(target)
    return ref, manifest


def publish_head(root: Path, ref: Json, manifest: Json) -> Json:
    head = _head(ref, manifest)
    atomic_write(safe_path(root, f"{STORE}/HEAD.json"), json_bytes(head))
    return head


def takeover_exists(root: Path) -> bool:
    """旧工具必须在同一把写锁内使用。"""
    return any(
        safe_path(root, f"{STORE}/{name}").exists()
        for name in ("base.json", "HEAD.json", "generations")
    ) or any(
        b'"schema_version"' in path.read_bytes() and b'"visible_digest"' in path.read_bytes()
        for path in safe_path(root, READY).glob("????????.json")
    )
