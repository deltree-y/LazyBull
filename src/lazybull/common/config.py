"""配置管理模块"""

import os
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv


class Config:
    """配置管理类

    支持从YAML文件加载配置，并支持环境变量覆盖
    """

    def __init__(self, config_path: Optional[str] = None):
        """初始化配置

        Args:
            config_path: 配置文件路径，如不提供则使用默认base.yaml
        """
        self._config: Dict[str, Any] = {}

        # 加载环境变量
        root_env = Path(__file__).resolve().parents[3] / ".env"
        if root_env.is_file():
            load_dotenv(dotenv_path=root_env, override=False)
        load_dotenv(override=False)

        # 加载配置文件
        if config_path:
            self.load_config(config_path)
        else:
            # 加载默认配置
            default_config = Path(__file__).parent.parent.parent.parent / "configs" / "base.yaml"
            if default_config.exists():
                self.load_config(str(default_config))

    def load_config(self, config_path: str) -> None:
        """加载YAML配置文件

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            self._config.update(config or {})

    def merge_config(self, config_path: str) -> None:
        """合并另一个配置文件（覆盖已有配置）

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
            self._deep_update(self._config, config or {})

    def _deep_update(self, base: Dict, update: Dict) -> None:
        """深度更新字典

        Args:
            base: 基础字典
            update: 更新字典
        """
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项，支持点号分隔的嵌套键

        Args:
            key: 配置键，支持 'data.root' 格式
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """设置配置项

        Args:
            key: 配置键，支持 'data.root' 格式
            value: 配置值
        """
        keys = key.split(".")
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def get_env(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """获取环境变量

        Args:
            key: 环境变量名
            default: 默认值

        Returns:
            环境变量值
        """
        return os.getenv(key, default)

    @property
    def all(self) -> Dict[str, Any]:
        """返回所有配置"""
        return self._config.copy()


# 全局配置实例
_global_config: Optional[Config] = None


def get_config() -> Config:
    """获取全局配置实例"""
    global _global_config
    if _global_config is None:
        _global_config = Config()
    return _global_config


def init_config(config_path: str) -> Config:
    """初始化全局配置

    Args:
        config_path: 配置文件路径

    Returns:
        配置实例
    """
    global _global_config
    _global_config = Config(config_path)
    return _global_config


def normalize_shenwan_level(level: Optional[str], default: str = "l2") -> str:
    """标准化申万行业层级配置。

    Args:
        level: 原始层级值，允许为 None
        default: 当 level 为空时使用的默认值

    Returns:
        标准化后的层级字符串（l1/l2/l3）

    Raises:
        ValueError: 当层级值不在支持范围内时抛出
    """
    normalized = str(level or default).strip().lower()
    if normalized not in {"l1", "l2", "l3"}:
        raise ValueError(f"shenwan_level 仅支持 'l1'、'l2'、'l3'，当前值: {level}")
    return normalized


def get_shenwan_level(default: str = "l2") -> str:
    """从项目级配置获取申万行业主口径层级。"""
    config = get_config()
    return normalize_shenwan_level(config.get("industry.shenwan_level", default), default=default)


def get_data_root(default: str = "./data") -> str:
    """从项目级配置获取数据根目录。相对路径基于项目根目录解析为绝对路径。"""
    config = get_config()
    raw = str(config.get("data.root", default))
    path = Path(raw)
    if not path.is_absolute():
        # 相对路径基于项目根目录解析，避免 CWD 不同导致找不到文件
        from .. import PROJECT_ROOT

        path = PROJECT_ROOT / path
    return str(path)


def get_data_path(name: str, default: Optional[str] = None) -> str:
    """从项目级配置获取数据子目录。"""
    config = get_config()
    root = Path(get_data_root())
    fallback = default or str(root / name)
    configured = config.get(f"data.{name}")
    if configured is None:
        return fallback

    normalized = str(configured).replace("\\", "/")
    default_templates = {f"./data/{name}", f"data/{name}"}
    if normalized in default_templates:
        return str(root / name)
    return str(configured)


def get_paper_root(default: Optional[str] = None) -> str:
    """CLI、钉钉与本地 LCD 共用的账户目录，相对路径统一以项目根为准。"""
    from .. import PROJECT_ROOT

    config = get_config()
    fallback = default or str(Path(get_data_root()) / "paper")
    override = os.getenv("LAZYBULL_PAPER_ROOT", "").strip()
    selected = override or config.get("data.paper", fallback)
    return str((PROJECT_ROOT / selected).resolve())


def get_paper_remote() -> Optional[str]:
    """获取远端 paper 数据 SMB 路径。

    优先读取环境变量 LAZYBULL_PAPER_REMOTE，其次读取配置 data.paper_remote。
    返回 None 表示不启用远端模式。

    Returns:
        SMB URL 字符串（如 //192.168.1.21/docker/lazybull/data/paper），或 None
    """
    env_val = os.getenv("LAZYBULL_PAPER_REMOTE")
    if env_val and str(env_val).strip():
        return str(env_val).strip()
    return get_config().get("data.paper_remote")


def get_logs_dir() -> str:
    """获取临时日志目录：仓库根 logs/（项目共识，见 CLAUDE.md §7.7）。

    临时 log 文件（终端重定向输出、loguru ``log_file``、一次性诊断脚本输出等）
    统一写入该目录，禁止写在仓库根或业务目录；目录不存在时自动创建。

    Returns:
        日志目录绝对路径
    """
    from .. import PROJECT_ROOT

    path = PROJECT_ROOT / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def get_respi_local_dir() -> str:
    """获取 LCD35 本地工作目录（日志、日内图缓存等）。

    优先环境变量 LAZYBULL_RESPI_LOCAL_DIR，否则读取配置 data.respi_local，
    默认 /tmp/lazybull_lcd35。

    Returns:
        本地目录绝对路径
    """
    env_val = os.getenv("LAZYBULL_RESPI_LOCAL_DIR")
    if env_val and str(env_val).strip():
        local_dir = str(env_val).strip()
    else:
        local_dir = str(get_config().get("data.respi_local", "/tmp/lazybull_lcd35"))

    path = Path(local_dir)
    if not path.is_absolute():
        from .. import PROJECT_ROOT

        path = PROJECT_ROOT / path
    source = str(get_paper_remote() or get_paper_root()).replace("\\", "/").rstrip("/")
    if source.rsplit("/", 1)[-1] != "paper":
        path = path / sha256(source.encode("utf-8")).hexdigest()[:16]
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def get_models_root(default: Optional[str] = None) -> str:
    """获取模型目录，默认派生自 data.root/models。

    注意：这是 models 根目录（factor_exclude_list.json 等全局训练输入所在地），
    各模型家族应使用各自子目录——选股模型用 get_stock_selection_models_root，
    风控/terminal_loss 传各自子目录。
    """
    return default or str(Path(get_data_root()) / "models")


def get_stock_selection_models_root(data_root: Optional[str] = None) -> str:
    """获取选股模型目录：{data_root}/models/stock_selection（与 risk/terminal_loss 平级）。

    Args:
        data_root: 数据根目录；None 时读取配置 data.root。
            注意入参语义是 data 根目录，与 get_models_root(default=完整目录) 不同。
    """
    root = Path(data_root) if data_root else Path(get_data_root())
    return str(root / "models" / "stock_selection")


def get_ml_train_runs_csv(data_root: Optional[str] = None) -> str:
    """获取选股训练运行日志路径：{选股模型目录}/ml_train_runs.csv（随模型目录迁移）。"""
    return str(Path(get_stock_selection_models_root(data_root)) / "ml_train_runs.csv")


def get_reports_root(default: Optional[str] = None) -> str:
    """获取报告目录，优先读取 data.reports。"""
    return get_data_path("reports", default=default)


def get_tushare_settings() -> Dict[str, Any]:
    """获取 TuShare 默认配置。

    Returns:
        max_retries / retry_delay / rate_limit : 基础限频参数
        download_concurrency : 下载脚本的并发线程数 (1=串行)
        rate_limit_error_keywords : 识别"限流"异常的错误关键字
        retry_rate_limit_sleep : 命中限流关键字时的长等秒数
    """
    config = get_config()
    kw = config.get(
        "tushare.rate_limit_error_keywords",
        ["每分钟", "访问", "频次", "rate", "limit", "频率", "429", "超过"],
    )
    return {
        "max_retries": int(config.get("tushare.max_retries", 3)),
        "retry_delay": float(config.get("tushare.retry_delay", 1.0)),
        "rate_limit": int(config.get("tushare.rate_limit", 500)),
        "download_concurrency": int(config.get("tushare.download_concurrency", 1)),
        "rate_limit_error_keywords": [str(k).lower() for k in kw],
        "retry_rate_limit_sleep": float(config.get("tushare.retry_rate_limit_sleep", 15.0)),
    }


def get_cost_settings() -> Dict[str, float]:
    """获取交易成本默认配置。"""
    config = get_config()
    return {
        "commission_rate": float(config.get("costs.commission_rate", 0.0001954)),
        "min_commission": float(config.get("costs.min_commission", 5.0)),
        "stamp_tax": float(config.get("costs.stamp_tax", 0.0005)),
        "slippage": float(config.get("costs.slippage", 0.0005)),
        "capital_retention_ratio": float(config.get("costs.capital_retention_ratio", 0.0)),
        "pendding_capital_retention_ratio": float(
            config.get("costs.pendding_capital_retention_ratio", 0.3)
        ),
    }
