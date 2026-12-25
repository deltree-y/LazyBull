"""研究工件落盘：隔离根、原子写、拒绝覆盖、阶段封存、内容寻址 raw 块。

写域 = `<仓库>/data/reports/p7_minute_repair_ml_20261118/<campaign_id>`，
复用 `scripts.v2_p7.common` 的写域守卫（硬拒 `data/raw|clean|features|models|...`）。

raw 分钟块按协议 §5.3 采用**年分区 + 内容寻址**，落 `campaign/raw/stk_mins_5m/year=YYYY/`，
可跨 run 只读复用（引用方必须逐个核验 SHA）；每 run 的 `artifacts/` 保存该 run 消费的引用清单。

复杂度豁免：阶段专用研究工具，不入生产链路（AGENTS.md §7.8）。
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from scripts.v2_p7.common import (
    REPO_ROOT,
    assert_targets_within_write_roots,
    assert_within_write_roots,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    write_json,
)
from scripts.v2_p7.minute_repair_ml import spec

SUBDIRS: tuple[str, ...] = ("specification", "runs", "raw")
RUN_SUBDIRS: tuple[str, ...] = ("work", "logs")


class ArtifactError(RuntimeError):
    """工件层错误（覆盖、越界、内容不符）。"""


def default_artifact_base() -> Path:
    """默认研究工件根（仓库内）。"""
    return REPO_ROOT / spec.ARTIFACT_ROOT_RELATIVE


def write_roots(artifact_base: Path | None = None) -> tuple[Path, ...]:
    """允许写入的根：研究工件根 + temp（仓库内）。"""
    base = Path(artifact_base) if artifact_base is not None else default_artifact_base()
    return (base.resolve(), (REPO_ROOT / "temp").resolve())


def campaign_root(campaign_id: str, artifact_base: Path | None = None) -> Path:
    """campaign 根（校验写域，不创建目录）。"""
    if not campaign_id or "/" in campaign_id or "\\" in campaign_id or campaign_id in (".", ".."):
        raise ArtifactError(f"非法 campaign_id：{campaign_id!r}")
    base = Path(artifact_base) if artifact_base is not None else default_artifact_base()
    return assert_within_write_roots(base / campaign_id, write_roots(artifact_base))


def ensure_layout(root: Path, artifact_base: Path | None = None) -> dict[str, str]:
    """创建 campaign 固定子目录，返回子目录 -> 绝对路径。"""
    roots = write_roots(artifact_base)
    resolved = assert_within_write_roots(root, roots)
    paths = [resolved / name for name in SUBDIRS]
    assert_targets_within_write_roots(paths, roots)
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    return {name: str(resolved / name) for name in SUBDIRS}


def utc_now() -> str:
    """UTC 时间戳（只作运行元数据，不进数值身份）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(stage: str, now: datetime | None = None) -> str:
    """run id = `<stage>_<UTC yyyymmddTHHMMSS>`。"""
    moment = now or datetime.now(timezone.utc)
    return f"{stage}_{moment.strftime('%Y%m%dT%H%M%S')}"


def create_run_dir(root: Path, run_id: str, artifact_base: Path | None = None) -> Path:
    """新建 run 目录（已存在即拒绝，不覆盖旧证据）。"""
    if not run_id:
        raise ArtifactError("run_id 不得为空")
    roots = write_roots(artifact_base)
    target = assert_within_write_roots(root / "runs" / run_id, roots)
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ArtifactError(f"run 目录已存在，拒绝覆盖：{target}") from exc
    for name in RUN_SUBDIRS:
        (target / name).mkdir(parents=True, exist_ok=True)
    return target


def write_json_checked(
    path: Path, payload: Mapping[str, Any], artifact_base: Path | None = None
) -> dict[str, str]:
    """写规范化 JSON；已存在时只允许与本次字节完全一致（幂等），否则拒绝。"""
    resolved = assert_within_write_roots(path, write_roots(artifact_base))
    data = canonical_json_bytes(dict(payload))
    digest = sha256_bytes(data)
    if resolved.exists():
        existing = resolved.read_bytes()
        if existing == data:
            return {"path": str(resolved), "sha256": digest, "written": "unchanged"}
        raise ArtifactError(
            f"目标已存在且内容不同，拒绝覆盖：{resolved}"
            f"（existing={sha256_bytes(existing)[:12]} new={digest[:12]}）"
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    recorded = write_json(resolved, dict(payload))
    if recorded != digest:
        raise ArtifactError(f"落盘 SHA 与内存字节不一致：{resolved}")
    return {"path": str(resolved), "sha256": digest, "written": "created"}


def copy_verbatim(source: Path, target: Path, artifact_base: Path | None = None) -> dict[str, str]:
    """按字节复制并核验（协议快照等原件）。"""
    resolved = assert_within_write_roots(target, write_roots(artifact_base))
    data = Path(source).read_bytes()
    digest = sha256_bytes(data)
    if resolved.exists():
        if resolved.read_bytes() == data:
            return {"path": str(resolved), "sha256": digest, "written": "unchanged"}
        raise ArtifactError(f"快照目标已存在且字节不同，拒绝覆盖：{resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_bytes(data)
    return {"path": str(resolved), "sha256": digest, "written": "created"}


def file_digests(directory: Path, relative: bool = True) -> dict[str, str]:
    """目录下全部文件的相对路径 -> 字节 SHA256（稳定排序）。"""
    if not directory.exists():
        return {}
    items: list[tuple[str, Path]] = []
    for path in directory.rglob("*"):
        if path.is_file():
            key = path.relative_to(directory).as_posix() if relative else path.as_posix()
            items.append((key, path))
    return {key: sha256_file(path) for key, path in sorted(items)}


def seal_stage(
    stage_dir: Path,
    stage: str,
    payload: Mapping[str, Any],
    *,
    exclude: Sequence[str] = ("manifest.json",),
    artifact_base: Path | None = None,
) -> dict[str, Any]:
    """为阶段目录写自封存 manifest（逐文件 SHA + 账载 payload）。"""
    resolved = assert_within_write_roots(stage_dir, write_roots(artifact_base))
    files = file_digests(resolved)
    for name in exclude:
        files.pop(name, None)
    files = {key: value for key, value in files.items() if not key.startswith("artifacts/")}
    manifest = {
        "stage": stage,
        "generated_at": utc_now(),
        "files": files,
        "payload": dict(payload),
    }
    written = write_json_checked(resolved / "manifest.json", manifest, artifact_base)
    manifest["manifest_sha256"] = written["sha256"]
    return manifest


def publish_artifacts(
    source_root: Path,
    run_dir: Path,
    stage: str,
    names: Sequence[str],
    upstream: Mapping[str, Any],
    artifact_base: Path | None = None,
) -> dict[str, Any]:
    """把阶段工作目录原子发布到 `<run>/artifacts/<name>` 并登记逐文件 SHA。"""
    roots = write_roots(artifact_base)
    resolved_run = assert_within_write_roots(run_dir, roots)
    target = resolved_run / "artifacts"
    if target.exists():
        raise ArtifactError(f"该 run 已发布过工件，拒绝覆盖：{target}")
    staging = resolved_run / ".staging" / "artifacts"
    if staging.exists():
        raise ArtifactError(f"暂存目录已存在（上次发布未清理）：{staging}")
    staging.parent.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for name in names:
        source = Path(source_root) / name
        if not source.exists():
            raise ArtifactError(f"阶段 {stage} 缺少工作目录：{source}")
        destination = staging / name
        shutil.copytree(source, destination)
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                key = f"artifacts/{name}/{path.relative_to(destination).as_posix()}"
                files[key] = sha256_file(path)
    staging.rename(target)
    shutil.rmtree(resolved_run / ".staging", ignore_errors=True)
    return {"files": files, "upstream": dict(upstream), "published_at": utc_now()}


def require_published(camp: Path, run_id: str, name: str) -> Path:
    """校验上游 run 的发布件存在且逐文件 SHA 相符，返回只读路径。"""
    run_dir = Path(camp) / "runs" / run_id
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ArtifactError(f"上游 run 缺 manifest：{manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("payload", {}).get("artifacts", {}).get("files", {})
    prefix = f"artifacts/{name}/"
    entries = {key: value for key, value in files.items() if key.startswith(prefix)}
    if not entries:
        raise ArtifactError(f"上游 run {run_id} 未发布 {name}")
    for relative, digest in entries.items():
        path = run_dir / relative
        if not path.exists():
            raise ArtifactError(f"上游发布件缺失：{path}")
        if sha256_file(path) != digest:
            raise ArtifactError(f"上游发布件内容漂移：{path}")
    return run_dir / "artifacts" / name


def write_state(run_dir: Path, payload: Mapping[str, Any]) -> dict[str, str]:
    """写 run 级 state.json（阶段/耗时/退出项）。

    state 是**可变运行台账**（running → blocked → completed），必须允许覆盖；
    证据不可变性由 `artifacts/` 的逐文件 SHA 保证，不靠 state 冻结。
    """
    path = Path(run_dir) / "state.json"
    staging = path.with_suffix(".partial.json")
    staging.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    staging.replace(path)
    return {"path": str(path), "sha256": sha256_file(path), "written": "updated"}


def write_readiness(
    directory: Path,
    checks: Mapping[str, Any],
    *,
    data_status: str,
    allow_update: bool = False,
) -> dict[str, Any]:
    """写 readiness.json：阶段门的**唯一**机器来源（数据状态 + 逐项验收）。

    `checks` 的每项均为 {"ok": bool, "detail": str}；任何一项不成立即不可下游消费，
    与 `access_status`（只描述请求）分离。
    `allow_update=True` 仅供**未发布**的工作态续跑时覆盖上一次的自评。
    """
    payload = {
        "data_status": data_status,
        "checks": {name: dict(value) for name, value in checks.items()},
        "all_checks_ok": all(bool(value.get("ok")) for value in checks.values()),
    }
    path = Path(directory) / "readiness.json"
    if allow_update:
        staging = path.with_suffix(".partial.json")
        staging.write_text(
            json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staging.replace(path)
        return {**payload, "sha256": sha256_file(path)}
    written = write_json_checked(path, payload)
    return {**payload, "sha256": written["sha256"]}


def read_readiness(directory: Path) -> dict[str, Any]:
    """读 readiness.json（缺失即视为未就绪，不猜）。"""
    path = Path(directory) / "readiness.json"
    if not path.exists():
        return {"data_status": "missing_readiness", "checks": {}, "all_checks_ok": False}
    return json.loads(path.read_text(encoding="utf-8"))


def require_ready(camp: Path, run_id: str, name: str) -> Path:
    """下游入口：既有发布件 SHAS 全对，且上游 `readiness.json` 判定 ready。"""
    published = require_published(camp, run_id, name)
    readiness = read_readiness(published)
    if readiness.get("data_status") != "ready" or not readiness.get("all_checks_ok", False):
        raise ArtifactError(
            f"上游 run {run_id} 未就绪（data_status={readiness.get('data_status')}），拒绝下游启动"
        )
    return published


def open_run_for_resume(root: Path, run_id: str, artifact_base: Path | None = None) -> Path:
    """续跑入口：仅允许未发布、且 state 标记为 running/blocked/failed 的同一 run。"""
    roots = write_roots(artifact_base)
    target = assert_within_write_roots(root / "runs" / run_id, roots)
    if not target.exists():
        raise ArtifactError(f"续跑目标不存在：{target}")
    if (target / "artifacts").exists():
        raise ArtifactError(f"该 run 已发布工件，不得续跑覆盖：{target}")
    state_path = target / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("status") not in {"running", "blocked", "failed"}:
        raise ArtifactError(f"该 run 状态不允许续跑：{state.get('status')}")
    return target


def record_machine_hours(campaign: Path, run_id: str, payload: Mapping[str, Any]) -> dict[str, str]:
    """每次 run 落一条耗时账（不可变，按 run 归档）。"""
    directory = Path(campaign) / "ledger"
    directory.mkdir(parents=True, exist_ok=True)
    return write_json_checked(directory / f"{run_id}.json", dict(payload))


def budget_status(campaign: Path, total_hours: float) -> dict[str, Any]:
    """汇总 campaign 内全部 run 的已登记耗时（未登记的开发时间单独标注）。"""
    measured = 0.0
    runs: dict[str, float] = {}
    directory = Path(campaign) / "ledger"
    if directory.exists():
        for path in sorted(directory.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            hours = float(payload.get("machine_hours", 0.0))
            runs[path.stem] = hours
            measured += hours
    return {
        "registered_runs": runs,
        "registered_machine_hours": round(measured, 3),
        "total_budget_hours": float(total_hours),
        "remaining_hours": round(float(total_hours) - measured, 3),
        "unregistered_development_hours": "not_tracked（编码与调试未计时，不得当作 0）",
    }


def raw_year_dir(campaign: Path, year: str) -> Path:
    """年分区目录（内容寻址块存放处）。"""
    return Path(campaign) / "raw" / "stk_mins_5m" / f"year={year}"


def raw_block_path(campaign: Path, year: str, content_sha: str) -> Path:
    """内容寻址块路径。"""
    return raw_year_dir(campaign, year) / f"part-{content_sha}.parquet"


def commit_raw_block(
    frame: Any, campaign: Path, year: str, artifact_base: Path | None = None
) -> dict[str, Any]:
    """写一个内容寻址 raw 块（先写 .partial，校验通过再改名）。"""
    import pandas as pd

    directory = assert_within_write_roots(raw_year_dir(campaign, year), write_roots(artifact_base))
    directory.mkdir(parents=True, exist_ok=True)
    staging = directory / f".partial-{os.getpid()}-{utc_now().replace(':', '')}.parquet"
    frame.to_parquet(staging, index=False)
    digest = sha256_file(staging)
    target = directory / f"part-{digest}.parquet"
    if target.exists():
        staging.unlink()
        recorded = sha256_file(target)
        if recorded != digest:
            raise ArtifactError(f"同名块内容不符：{target}")
        return {"path": str(target), "sha256": digest, "rows": int(len(pd.read_parquet(target)))}
    staging.rename(target)
    return {"path": str(target), "sha256": digest, "rows": int(len(frame))}


def verify_raw_reference(campaign: Path, path: Path, expected_sha: str) -> str:
    """校验被引用的 raw 块仍然存在且 SHA 一致。"""
    resolved = Path(path)
    if not resolved.exists():
        raise ArtifactError(f"raw 块缺失：{resolved}")
    actual = sha256_file(resolved)
    if actual != expected_sha:
        raise ArtifactError(f"raw 块内容漂移：{resolved}（{actual[:12]} != {expected_sha[:12]}）")
    return actual


def summarize_inputs(files: Iterable[str]) -> dict[str, Any]:
    """文件清单摘要（数量 + 路径列表）。"""
    items = sorted(files)
    return {"count": len(items), "items": items}
