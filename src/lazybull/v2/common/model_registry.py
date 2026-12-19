"""模型版本管理模块（读写一体整移 v2/common，Q4-D / §16.1-A）

负责管理训练的机器学习模型版本，包括：
- 模型版本号自动递增
- 模型元数据记录
- 模型保存和加载

P3-T2 整移登记（原 `ml/model_registry.py`，双源并存至 v2 切换）：
- R2-02 函数内依赖闭包处置：现金流/分红列族 schema 描述（版本常量、列清单、
  `read_*_schema_version` 纯函数）唯一来源 = `v2/common/model_schema.py`，
  本模块仅依赖 common 内 schema 描述，不 import factors / train（F14 禁令）；
- S3 读路径补写副作用去除：metadata sidecar 缺失即报错（旧实现 = 静默从大注册表
  提取并补写 sidecar；影响域 = 缺 sidecar 的旧模型读取，主链路模型均有 sidecar）；
- 不在 `v2/common/__init__.py` 顶层 re-export（防 joblib/xgboost 拖入轻量导入链）；
- `common.config`（get_models_root 默认值）为配置基础设施过渡依赖（沿
  `v2/common/cost.py:11` 先例，去除节点 P4 展平）。
"""

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Dict, List, Optional

import joblib
from loguru import logger

from src.lazybull.common.config import get_models_root
from src.lazybull.v2.common.model_schema import (
    CASHFLOW_QUALITY_SCHEMA_VERSION,
    DIVIDEND_POLICY_SCHEMA_VERSION,
    VALUE_FEATURE_CANDIDATES,
    cashflow_quality_live_columns,
    read_cashflow_quality_schema_version,
    read_dividend_policy_schema_version,
)
from src.lazybull.v2.common.types import TradeDate
from src.lazybull.v2.common.xgboost_compat import (
    suppress_xgboost_pickle_warning as _suppress_xgboost_pickle_warning,
)

MODEL_MANIFEST = "value_model.json"


def model_file_digest(path: Path) -> str:
    """读取完整文件的 SHA-256。"""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _identity(registry: Path, version: int, asof: str) -> dict[str, Any]:
    if type(version) is not int or version < 1 or str(TradeDate.from_str(asof)) != asof:
        raise ValueError(f"A2.0 注册版本或截止日无效 {version} {asof}")
    meta_name = f"v{version}_metadata.json"
    meta = json.loads((registry / meta_name).read_text(encoding="utf-8"))
    weights, fields = f"v{version}_model.joblib", f"v{version}_features.json"
    if (meta["version"], meta["model_file"], meta["features_file"]) != (version, weights, fields):
        raise ValueError(f"A2.0 注册元数据与版本不一致 {registry} v{version}")
    params = meta["train_params"]
    source = params.get("shared_input", {})
    if (params.get("research_version", "A2.0"), source.get("arm", "full")) != ("A2.0", "full"):
        raise ValueError(f"模型登记了其他价值袖版本或配方 {registry}")
    if source.get("clock") != "maintenance" or source.get("asof") != asof:
        raise ValueError(f"A2.0 行业时钟或数据截止日不符 {registry} {asof}")
    columns = json.loads((registry / fields).read_text(encoding="utf-8"))
    if len(columns) != meta["feature_count"] or len(columns) != len(set(columns)):
        raise ValueError(f"A2.0 特征清单与注册数量不符 {registry}")
    pairs = {c for c in VALUE_FEATURE_CANDIDATES if c.endswith("_sz")}
    required = pairs | {c[:-3] for c in pairs}
    if required.difference(columns) or columns != [
        c for c in VALUE_FEATURE_CANDIDATES if c in columns
    ]:
        raise ValueError("A2.0 列序或 37 对行业及市值分组列不符合完整输入配方")
    return {
        "value_sleeve_version": "A2.0",
        "asof": asof,
        "version": version,
        "files": {
            name: model_file_digest(registry / name) for name in (meta_name, fields, weights)
        },
    }


def _manifest_path(registry: Path) -> Path:
    """历史批次沿用原收据，避免重试时绕过已有身份校验。"""
    path = registry / MODEL_MANIFEST
    previous = registry / "a20_model.json"
    if previous.exists():
        if path.exists():
            raise ValueError(f"同一模型目录存在两份发布收据 {registry}")
        return previous
    return path


def write_model_manifest(registry: Path, version: int, asof: str) -> Path:
    """训练已完成时固化发布收据；相同模型可重试，已有收据须一致。"""
    identity = _identity(registry, version, asof)
    path = _manifest_path(registry)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"A2.0 发布收据已存在且内容不同 {path}")
        return path
    with NamedTemporaryFile("w", encoding="utf-8", dir=registry, delete=False) as out:
        json.dump(identity, out, ensure_ascii=False, indent=2)
    temp = Path(out.name)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != identity:
                raise ValueError(f"A2.0 并发发布时收据发生变化 {path}") from None
    finally:
        temp.unlink(missing_ok=True)
    return path


def verify_model_manifest(registry: Path) -> dict[str, Any]:
    """反序列化前校验注册元数据、有序特征及权重文件。"""
    path = _manifest_path(registry)
    record = json.loads(path.read_text(encoding="utf-8"))
    if _identity(registry, record["version"], record["asof"]) != record:
        raise ValueError(f"模型发布收据或文件摘要不符 {registry}")
    return record


def publish_registry(source: Path, parent: Path) -> Path:
    """按截止日发布已校验的模型文件；同一截止日的权重一经发布即固定。"""
    record = verify_model_manifest(source)
    return _publish_record(source, parent / record["asof"], record)


def publish_version(source: Path, target: Path, version: int, asof: str) -> Path:
    """从既有注册表原子发布指定版本，重试时复核三件套完整身份。"""
    return _publish_record(source, target, _identity(source, version, asof))


def _publish_record(source: Path, target: Path, record: dict) -> Path:
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with TemporaryDirectory(dir=parent) as temporary:
            staging = Path(temporary) / "registry"
            staging.mkdir()
            for name in record["files"]:
                copyfile(source / name, staging / name)
            write_model_manifest(staging, record["version"], record["asof"])
            if verify_model_manifest(staging) != record:
                raise ValueError(f"复制期间源模型发生变化 {source}")
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if verify_model_manifest(target) != record:
        raise ValueError(f"已有同截止日模型身份与输入不同 {target}")
    return target


def _load_xgboost_native(file_path: str, model_type: str):
    """从 XGBoost 原生 JSON/UBJSON 文件加载模型。

    根据 model_type 自动选择 XGBRegressor 或 XGBClassifier。
    """
    import xgboost as xgb

    is_classification = "classification" in (model_type or "").lower()
    if is_classification:
        model = xgb.XGBClassifier()
    else:
        model = xgb.XGBRegressor()
    model.load_model(file_path)
    return model


def _warn_legacy_consensus_revision_model(
    feature_columns: list, train_params: dict, version_str: str
) -> None:
    """模型含一致预期修正列但未记录 v2 schema 版本时告警（v1 旧语义模型）。"""
    revision_cols = [c for c in feature_columns if str(c).startswith("zscore_cons_")]
    if revision_cols and (train_params or {}).get("cons_revision_schema_version") is None:
        logger.warning(
            f"模型 {version_str} 含一致预期修正列 {revision_cols}，"
            "但未记录 v2 修正 schema 版本（v1 旧语义模型）。"
            "若输入特征已重建为 v2，将存在 train/serve 语义偏差，建议停用或重训。"
        )


def _warn_legacy_cashflow_quality_model(
    feature_columns: list, train_params: dict, version_str: str
) -> None:
    """模型含现金流质量列但 schema 缺失或错版时告警。"""
    cashflow_cols = cashflow_quality_live_columns(list(feature_columns or []))
    if not cashflow_cols:
        return

    raw_version = (train_params or {}).get("cashflow_quality_schema_version")
    schema_version = read_cashflow_quality_schema_version(train_params)
    if schema_version != CASHFLOW_QUALITY_SCHEMA_VERSION:
        logger.warning(
            f"模型 {version_str} 含现金流质量列 {cashflow_cols}，"
            f"但训练 schema={raw_version!r}，当前要求 schema_v"
            f"{CASHFLOW_QUALITY_SCHEMA_VERSION}。若输入特征已重建，将存在 "
            "train/serve 语义偏差，建议停用或重训。"
        )


def _warn_legacy_dividend_policy_model(
    feature_columns: list, train_params: dict, version_str: str
) -> None:
    """模型含分红政策列但未记录 schema 版本时告警。"""
    raw_event_cols = {
        "dividend_days_to_ex_date",
        "dividend_recent_imp_ann_10d",
    }
    dividend_cols = [
        c
        for c in feature_columns
        if str(c).startswith("zscore_dividend_") or str(c) in raw_event_cols
    ]
    if not dividend_cols:
        return

    raw_version = (train_params or {}).get("dividend_policy_schema_version")
    schema_version = read_dividend_policy_schema_version(train_params)
    if schema_version != DIVIDEND_POLICY_SCHEMA_VERSION:
        logger.warning(
            f"模型 {version_str} 含分红政策列 {dividend_cols}，"
            f"但训练 schema={raw_version!r}，当前要求 schema_v"
            f"{DIVIDEND_POLICY_SCHEMA_VERSION}。若输入特征已重建，将存在 "
            "train/serve 语义偏差，建议停用或重训。"
        )


class ModelRegistry:
    """模型注册表

    管理模型版本和元数据，自动维护版本号递增
    """

    def __init__(self, models_dir: Optional[str] = None):
        """初始化模型注册表

        Args:
            models_dir: 模型存储目录
        """
        self.models_dir = Path(models_dir or get_models_root())
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.registry_file = self.models_dir / "model_registry.json"
        self.latest_version_file = self.models_dir / "latest_model_version.txt"
        self.registry: Optional[Dict] = None

        logger.info(f"模型注册表初始化完成: {self.models_dir}")

    def _ensure_registry_loaded(self) -> Dict:
        """按需加载完整注册表。"""
        if self.registry is None:
            self.registry = self._load_registry()
        return self.registry

    def _metadata_file(self, version: int) -> Path:
        """返回单模型元数据旁路文件路径。"""
        return self.models_dir / f"v{version}_metadata.json"

    def _load_metadata_sidecar(self, version: int) -> Optional[Dict]:
        """优先读取单模型元数据，避免整包加载大注册表。"""
        metadata_file = self._metadata_file(version)
        if not metadata_file.exists():
            return None

        with open(metadata_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_metadata_sidecar(self, metadata: Dict) -> None:
        """保存单模型元数据旁路文件。"""
        version = metadata.get("version")
        if version is None:
            return

        metadata_file = self._metadata_file(int(version))
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def _read_latest_version_file(self) -> Optional[int]:
        """读取最新版本旁路文件。"""
        if not self.latest_version_file.exists():
            return None

        raw_value = self.latest_version_file.read_text(encoding="utf-8").strip()
        if not raw_value:
            return None

        try:
            return int(raw_value)
        except ValueError:
            logger.warning(f"最新模型版本旁路文件损坏，忽略: {self.latest_version_file}")
            return None

    def _save_latest_version_file(self, version: int) -> None:
        """保存最新版本旁路文件。"""
        self.latest_version_file.write_text(str(version), encoding="utf-8")

    def _load_next_version_from_registry_tail(self) -> Optional[int]:
        """从注册表尾部快速读取 next_version。"""
        if not self.registry_file.exists():
            return None

        file_size = self.registry_file.stat().st_size
        tail_size = min(file_size, 8192)

        with open(self.registry_file, "rb") as f:
            if file_size > tail_size:
                f.seek(-tail_size, 2)
            tail_text = f.read().decode("utf-8", errors="ignore")

        match = re.search(r'"next_version"\s*:\s*(\d+)', tail_text)
        if match is None:
            return None

        return int(match.group(1))

    def _load_metadata(self, version: int) -> Dict:
        """按版本读取元数据（仅旁路）。

        S3（P3-T2 整移登记）：旁路缺失即报错，不再从大注册表流式提取并补写
        sidecar（旧实现的读路径写副作用；影响域 = 缺 sidecar 的旧模型读取，
        主链路模型均有 sidecar）。
        """
        metadata = self._load_metadata_sidecar(version)
        if metadata is None:
            raise FileNotFoundError(
                f"模型 v{version} 元数据旁路文件缺失: {self._metadata_file(version)}"
                "（S3：读路径不再从大注册表提取补写 sidecar；请补齐旁路或重新注册）"
            )
        return metadata

    def _load_registry(self) -> Dict:
        """加载注册表文件

        Returns:
            注册表字典
        """
        if self.registry_file.exists():
            with open(self.registry_file, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            return {"models": [], "next_version": 1}

    def _save_registry(self) -> None:
        """保存注册表到文件（不自动更新 latest_version_file，由调用方显式控制）"""
        registry = self._ensure_registry_loaded()
        with open(self.registry_file, "w", encoding="utf-8") as f:
            json.dump(registry, f, ensure_ascii=False, indent=2)

        logger.debug(f"注册表已保存: {self.registry_file}")

    def get_next_version(self) -> int:
        """获取下一个可用版本号

        Returns:
            版本号
        """
        registry = self._ensure_registry_loaded()
        return registry.get("next_version", 1)

    def register_model(
        self,
        model,
        model_type: str,
        train_start_date: str,
        train_end_date: str,
        feature_columns: List[str],
        label_column: str,
        n_samples: int,
        train_params: Dict,
        performance_metrics: Optional[Dict] = None,
    ) -> int:
        """注册新模型

        Args:
            model: 训练好的模型对象
            model_type: 模型类型（如 "xgboost"）
            train_start_date: 训练开始日期
            train_end_date: 训练结束日期
            feature_columns: 特征列名列表
            label_column: 标签列名
            n_samples: 训练样本数
            train_params: 训练超参数
            performance_metrics: 性能指标（可选）

        Returns:
            模型版本号
        """
        version = self.get_next_version()
        version_str = f"v{version}"

        # ── 保存模型文件 ────────────────────────────────────────────────
        native_saved = False

        if hasattr(model, "save_model"):
            try:
                model_file = self.models_dir / f"{version_str}_model.json"
                model.save_model(str(model_file))
                native_saved = True
                logger.info(f"模型已保存（XGBoost 原生格式）: {model_file}")
            except Exception as exc:
                logger.warning(f"XGBoost 原生保存失败，回退到 joblib: {exc}")

        if not native_saved:
            model_file = self.models_dir / f"{version_str}_model.joblib"
            joblib.dump(model, model_file)
            logger.info(f"模型已保存（joblib）: {model_file}")

            # 清理可能存在的残留 .json 僵尸文件
            stale_json = self.models_dir / f"{version_str}_model.json"
            if stale_json.exists():
                stale_json.unlink()
                logger.debug(f"已清理残留文件: {stale_json.name}")
        else:
            stale_joblib = self.models_dir / f"{version_str}_model.joblib"
            if stale_joblib.exists():
                stale_joblib.unlink()

        # ── 保存特征列表 ────────────────────────────────────────────────
        features_file = self.models_dir / f"{version_str}_features.json"
        with open(features_file, "w", encoding="utf-8") as f:
            json.dump(feature_columns, f, ensure_ascii=False, indent=2)

        # ── 记录元数据 ──────────────────────────────────────────────────
        metadata = {
            "version": version,
            "version_str": version_str,
            "model_type": model_type,
            "model_file": str(model_file.name),
            "features_file": str(features_file.name),
            "train_start_date": train_start_date,
            "train_end_date": train_end_date,
            "feature_count": len(feature_columns),
            "label_column": label_column,
            "n_samples": n_samples,
            "train_params": train_params,
            "performance_metrics": performance_metrics or {},
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_metadata_sidecar(metadata)
        self._save_latest_version_file(version)

        # ── 更新注册表 ──────────────────────────────────────────────────
        registry = self._ensure_registry_loaded()
        registry["models"].append(metadata)
        registry["next_version"] = version + 1
        self._save_registry()

        logger.info(
            f"模型已注册: {version_str}, 类型={model_type}, "
            f"训练区间={train_start_date}至{train_end_date}, "
            f"特征数={len(feature_columns)}, 样本数={n_samples}"
        )

        return version

    def _strict_metadata_check(self, metadata: Dict) -> None:
        """严格模式元数据校验（原 ``load_model`` 内校验块，§16.2-bis 提取；语句序保持）。"""
        # 严格模式：检查新版本必需的元数据字段
        required_fields = ["feature_columns", "train_params", "model_type"]
        missing_fields = []

        # 检查是否有 feature_columns（可能在单独文件中）
        features_file = self.models_dir / metadata.get("features_file", "")
        if not features_file.exists():
            missing_fields.append("feature_columns (features_file 不存在)")

        # 检查 train_params
        if "train_params" not in metadata or not metadata["train_params"]:
            missing_fields.append("train_params")

        # 检查 model_type
        if "model_type" not in metadata:
            missing_fields.append("model_type")

        if missing_fields:
            raise ValueError(
                f"旧模型（版本 {metadata.get('version_str', 'unknown')}）缺少新版本必需的元数据字段：{', '.join(missing_fields)}。\n"
                f"这些字段对于特征列一致性检查和模型推理至关重要。\n"
                f"请重新训练模型以生成包含完整元数据的新版本。"
            )

    def _load_model_file(self, version: int, metadata: Dict):
        """加载模型文件（原 ``load_model`` 内加载块，§16.2-bis 提取；语句序保持）。

        优先按 metadata 中记录的实际文件名加载，避免被残留的 .json 僵尸文件误导。
        """
        # 加载模型文件
        # 优先按 metadata 中记录的实际文件名加载，避免被残留的 .json 僵尸文件误导
        model_file = self.models_dir / metadata["model_file"]
        native_file = self.models_dir / f"v{version}_model.json"

        if model_file.exists():
            if model_file.suffix == ".json":
                model = _load_xgboost_native(str(model_file), metadata.get("model_type", ""))
            else:
                with _suppress_xgboost_pickle_warning():
                    model = joblib.load(model_file)
        elif native_file.exists():
            # metadata 中记录的文件缺失，回退到同名 .json（可能是旧格式迁移场景）
            model = _load_xgboost_native(str(native_file), metadata.get("model_type", ""))
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_file} (native: {native_file})")
        return model

    def load_model(self, version: Optional[int] = None, strict_version_check: bool = True) -> tuple:
        """加载模型

        Args:
            version: 模型版本号，None表示加载最新版本
            strict_version_check: 是否严格检查模型版本元数据（默认 True）

        Returns:
            (model, metadata) 元组

        Raises:
            ValueError: 当 strict_version_check=True 且模型缺少新版本必需元数据时
        """
        if version is None:
            latest_version = self.get_latest_version()
            if latest_version is None:
                raise ValueError("没有已注册的模型。请先使用 train_ml_model.py 训练模型。")
            version = latest_version

        metadata = self._load_metadata(version)
        metadata = dict(metadata)

        if strict_version_check:
            self._strict_metadata_check(metadata)

        model = self._load_model_file(version, metadata)

        # 加载特征列表
        features_file = self.models_dir / metadata["features_file"]
        if not features_file.exists():
            raise FileNotFoundError(f"特征列表文件不存在: {features_file}")

        with open(features_file, "r", encoding="utf-8") as f:
            feature_columns = json.load(f)

        metadata["feature_columns"] = feature_columns

        # 一致预期修正 v2 迁移告警：v1 旧语义模型含修正列但无 schema 版本记录，
        # 若输入特征已按 v2 重建，同名列将静默产生 train/serve 语义偏差。
        # 仅告警不阻断，保持存量模型推理可用；生产建议停用此类模型或重训。
        _warn_legacy_consensus_revision_model(
            feature_columns,
            metadata.get("train_params") or {},
            metadata["version_str"],
        )
        _warn_legacy_cashflow_quality_model(
            feature_columns,
            metadata.get("train_params") or {},
            metadata["version_str"],
        )
        _warn_legacy_dividend_policy_model(
            feature_columns,
            metadata.get("train_params") or {},
            metadata["version_str"],
        )

        logger.info(
            f"模型已加载: {metadata['version_str']}, "
            f"训练区间={metadata['train_start_date']}至{metadata['train_end_date']}"
        )

        return model, metadata

    def check_feature_consistency(
        self, model_metadata: Dict, available_features: List[str]
    ) -> None:
        """检查特征列一致性

        检查推理数据是否包含模型训练时使用的所有特征列。

        Args:
            model_metadata: 模型元数据（来自 load_model）
            available_features: 推理数据中可用的特征列

        Raises:
            ValueError: 当缺少必需的特征列时
        """
        if "feature_columns" not in model_metadata:
            raise ValueError("模型元数据中缺少 feature_columns 信息，无法进行特征一致性检查")

        required_features = set(model_metadata["feature_columns"])
        available_features_set = set(available_features)

        missing_features = required_features - available_features_set

        if missing_features:
            raise ValueError(
                f"推理数据缺少模型训练时使用的特征列（共 {len(missing_features)} 个）：\n"
                f"{sorted(list(missing_features))[:20]}{'...' if len(missing_features) > 20 else ''}\n"
                f"模型训练特征数: {len(required_features)}, 当前数据特征数: {len(available_features_set)}\n"
                f"请确保推理数据包含模型训练时的所有特征列。"
            )

        logger.debug(
            f"特征列一致性检查通过：模型需要 {len(required_features)} 个特征，"
            f"数据提供 {len(available_features_set)} 个特征"
        )

    def list_models(self) -> List[Dict]:
        """列出所有已注册的模型

        Returns:
            模型元数据列表
        """
        registry = self._ensure_registry_loaded()
        return registry["models"]

    def list_sidecar_models(self) -> List[Dict]:
        """仅扫描单模型元数据旁路文件列出模型（不依赖 model_registry.json）。

        用于注册表文件缺失或为空时的回退场景（如模型目录仅包含
        v{N}_metadata.json 旁路文件而未迁移整包注册表）。

        Returns:
            按版本号升序排列的模型元数据列表；损坏的旁路文件告警后跳过
        """
        models: List[Dict] = []
        for metadata_file in sorted(self.models_dir.glob("v*_metadata.json")):
            match = re.fullmatch(r"v(\d+)_metadata\.json", metadata_file.name)
            if match is None:
                continue
            version = int(match.group(1))
            try:
                metadata = self._load_metadata_sidecar(version)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning(
                    f"读取模型元数据旁路文件失败，跳过: {metadata_file.name}, 错误: {exc}"
                )
                continue
            if isinstance(metadata, dict) and metadata.get("version") is not None:
                models.append(metadata)

        models.sort(key=lambda m: m["version"])
        return models

    def get_latest_version(self) -> Optional[int]:
        """获取最新模型版本号（跳过分类器等辅助模型，仅返回主预测模型）

        Returns:
            最新主模型版本号，如果没有模型则返回 None
        """
        latest_version = self._read_latest_version_file()
        if latest_version is not None:
            # 验证该版本是主模型而非分类器
            metadata = self._load_metadata(latest_version)
            if metadata is not None:
                mt = (metadata.get("model_type") or "").lower()
                if "classifier" not in mt:
                    return latest_version
                # 是指向分类器，回退到注册表扫描
                logger.debug(f"latest_version_file 指向分类器 v{latest_version}，回退到注册表扫描")

        # 旁路文件缺失时，先尝试从注册表尾部读取 next_version 推断最新版本，
        # 避免整包加载大体积 model_registry.json
        next_version = self._load_next_version_from_registry_tail()
        if next_version is not None and next_version > 1:
            candidate = next_version - 1
            metadata = self._load_metadata(candidate)
            if metadata is not None:
                mt = (metadata.get("model_type") or "").lower()
                if "classifier" not in mt:
                    self._save_latest_version_file(candidate)
                    return candidate

        registry = self._ensure_registry_loaded()
        if not registry["models"]:
            return None

        # 从最新到最旧扫描，返回第一个非分类器模型
        for model_entry in reversed(registry["models"]):
            mt = (model_entry.get("model_type") or "").lower()
            if "classifier" not in mt:
                ver = model_entry.get("version")
                if ver is not None:
                    self._save_latest_version_file(ver)
                    return ver

        return None
