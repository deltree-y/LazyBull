"""纸面交易展示与格式化公共能力（P4-T2 迁移件，D6 形态）。

本体自 ``src/lazybull/paper/reporting.py`` 逐字迁入，仅改本注记与 import 改指
（相对导入改绝对路径）；函数体/公式/文本输出逐字不变。钉钉五符号与持仓快照的
旧导入路径由 ``src/lazybull/paper/reporting.py`` re-export 壳保持
（docs/plans/v2/p4_implementation_plan_20261026.md §3-D6），壳保留至旧链路
物理删除。迁移件继续只读消费旧 paper 层部件（storage/runner/runtime/models，
data/paper 布局），属已登记的只读过渡依赖。
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd
from loguru import logger

from src.lazybull.common.config import get_stock_selection_models_root
from src.lazybull.data import DataLoader, Storage, ensure_clean_data_for_date
from src.lazybull.ml.model_registry import ModelRegistry
from src.lazybull.paper.models import normalize_trade_reason
from src.lazybull.paper.runner import PaperTradingRunner
from src.lazybull.paper.runtime import PaperTradeExecutionResult
from src.lazybull.paper.storage import PaperStorage
from src.lazybull.v2.hosts.paper.instruction_format import (
    build_instruction_rows,
    format_instruction_table,
)


@dataclass
class PaperPositionSnapshot:
    """纸面交易持仓快照。"""

    trade_date: str
    runner: PaperTradingRunner
    stock_names: Dict[str, str]
    prices: Dict[str, float]
    positions_df: pd.DataFrame
    cash: float
    total_cost: float
    total_value: float
    total_profit: float
    total_assets: float
    round_pnl_pct: float
    total_pnl_pct: float
    initial_capital: float
    rebalance_info: str


# format_model_info 输出长度上限：钉钉单条消息约 2 万字节上限，中文按 3 字节算，
# 2000 字符是安全值；超长回复会被钉钉 API 拒绝导致用户端"无回复"。
# 输出内容本身只含精选关键信息，此上限仅作防御兜底。
MODEL_INFO_MAX_CHARS = 2000
# 单个训练参数值的展示截断长度（超长值通常是内嵌列表/清单，展示无意义）
_MODEL_INFO_PARAM_VALUE_MAX_CHARS = 80
# 训练参数白名单：钉钉 model 命令只展示关键超参，其余省略
# （train_params 可能内嵌大清单/诊断字段，全量展开会撑爆单条消息）。
_MODEL_INFO_KEY_PARAMS = (
    "algorithm",
    "task",
    "objective",
    "eval_metric",
    "label_transform",
    "n_estimators",
    "best_iteration",
    "early_stopping_rounds",
    "early_stopping_metric",
    "max_depth",
    "learning_rate",
    "subsample",
    "colsample_bytree",
    "gamma",
    "reg_alpha",
    "reg_lambda",
    "min_child_weight",
    "tree_method",
    "device",
    "winsorize_p",
    "ensemble_seeds",
    "ensemble_weight_mode",
)


def _find_model_meta(models: List[Dict], version: int) -> Optional[Dict]:
    """在模型元数据列表中按版本查找单条记录。"""
    for model in models:
        if model.get("version") == version:
            return model
    return None


def format_model_info(models_dir: Optional[str] = None) -> str:
    """获取当前配置使用的模型信息。"""
    storage = PaperStorage()
    config = storage.load_config()
    if not config:
        return "未找到配置文件，请先编辑 data/paper/config.yaml 或运行 config 命令设置配置。"

    registry = ModelRegistry(models_dir=models_dir or get_stock_selection_models_root())
    registry_models = registry.list_models()
    # 旁路元数据文件独立扫描：registry 与 v{N}_metadata.json 可能不同步
    # （如 registry 为陈旧整包、实际使用模型仅有 sidecar），需按版本回退取用。
    sidecar_models = registry.list_sidecar_models()

    target_version = config.get("model_version")
    target_meta = None
    if target_version is not None:
        # 注册表优先；注册表不含该版本时回退旁路元数据文件
        target_meta = _find_model_meta(
            registry_models, target_version
        ) or _find_model_meta(sidecar_models, target_version)
    else:
        # 未指定版本：以 latest_model_version.txt（get_latest_version）为准，
        # 旁路缺失时回退注册表/旁路文件中的最新一条。
        latest_version = registry.get_latest_version()
        if latest_version is not None:
            target_meta = _find_model_meta(
                registry_models, latest_version
            ) or _find_model_meta(sidecar_models, latest_version)
        if target_meta is None:
            candidates = registry_models or sidecar_models
            target_meta = candidates[-1] if candidates else None

    if target_meta is None:
        if target_version is not None:
            available_versions = sorted(
                {m["version"] for m in registry_models} | {m["version"] for m in sidecar_models}
            )
            # 数百个版本号会撑爆单条消息，只展示最近若干个
            if len(available_versions) > 10:
                available_text = (
                    f"可用版本共 {len(available_versions)} 个，"
                    f"最近 10 个: {available_versions[-10:]}"
                )
            else:
                available_text = f"可用版本: {available_versions}"
            return f"未找到版本 {target_version} 的模型。{available_text}"
        return "没有已注册的模型。请先使用 train_ml_model.py 训练模型。"

    lines = []
    version_label = target_meta["version_str"]
    if target_version is None:
        version_label += " (最新)"
    lines.append(f"当前模型: {version_label}")
    lines.append(f"  模型类型: {target_meta.get('model_type', '未知')}")
    lines.append(
        f"  训练区间: {target_meta.get('train_start_date', '?')} ~ {target_meta.get('train_end_date', '?')}"
    )
    lines.append(f"  特征数量: {target_meta.get('feature_count', '?')}")
    lines.append(f"  训练样本: {target_meta.get('n_samples', '?')}")
    lines.append(f"  标签列: {target_meta.get('label_column', '?')}")
    lines.append(f"  创建时间: {target_meta.get('created_at', '?')}")

    train_params = target_meta.get("train_params", {})
    if train_params:
        lines.append("  训练参数(关键):")
        shown_count = 0
        for key in _MODEL_INFO_KEY_PARAMS:
            if key not in train_params:
                continue
            value_text = str(train_params[key])
            if len(value_text) > _MODEL_INFO_PARAM_VALUE_MAX_CHARS:
                value_text = value_text[: _MODEL_INFO_PARAM_VALUE_MAX_CHARS - 3] + "..."
            lines.append(f"    {key}: {value_text}")
            shown_count += 1
        omitted_count = len(train_params) - shown_count
        if omitted_count > 0:
            lines.append(f"    (其余 {omitted_count} 个参数省略)")

    performance = target_meta.get("performance_metrics", {})
    if performance:
        lines.append("  性能指标:")
        for split in ["validation", "test"]:
            split_data = performance.get(split, {})
            if isinstance(split_data, dict) and split_data:
                ic = split_data.get("ic") or split_data.get("rank_ic")
                rank_ic = split_data.get("rank_ic")
                r2 = split_data.get("r2")
                rmse = split_data.get("rmse")
                parts = []
                if ic is not None:
                    parts.append(f"IC={ic:.4f}")
                if rank_ic is not None:
                    parts.append(f"RankIC={rank_ic:.4f}")
                if r2 is not None:
                    parts.append(f"R2={r2:.4f}")
                if rmse is not None:
                    parts.append(f"RMSE={rmse:.4f}")
                if parts:
                    lines.append(f"    {split}: {', '.join(parts)}")

        for split in ["validation_daily", "test_daily"]:
            split_data = performance.get(split, {})
            if isinstance(split_data, dict) and split_data:
                rankic_mean = split_data.get("daily_rankic_mean")
                rankic_ir = split_data.get("daily_rankic_ir")
                top30_return = split_data.get("top30_return_mean")
                parts = []
                if rankic_mean is not None:
                    parts.append(f"DailyRankIC={rankic_mean:.4f}")
                if rankic_ir is not None:
                    parts.append(f"IR={rankic_ir:.4f}")
                if top30_return is not None:
                    parts.append(f"Top30Ret={top30_return:.4f}")
                if parts:
                    lines.append(f"    {split}: {', '.join(parts)}")

    if config.get("model_version_b") is not None:
        weight_a = config.get("ensemble_weight_a", 0.5)
        lines.append("")
        lines.append("集成模式: 双模型 Ensemble")
        lines.append(f"  模型A: v{config.get('model_version', '最新')} (权重 {weight_a})")
        lines.append(f"  模型B: v{config['model_version_b']} (权重 {1 - weight_a})")

    text = "\n".join(lines)
    if len(text) > MODEL_INFO_MAX_CHARS:
        text = text[: MODEL_INFO_MAX_CHARS - 30] + "\n...(内容过长已截断)"
    return text


def load_position_snapshot(
    trade_date: str,
    runner: Optional[PaperTradingRunner] = None,
) -> PaperPositionSnapshot:
    """加载持仓快照。"""
    active_runner = runner or PaperTradingRunner(verbose=False)
    corrected_trade_date = active_runner._correct_trade_date(trade_date)
    # 查看/打印持仓前确保当日 clean 数据存在（缺失时自动下载），
    # 避免因缺数据直接抛异常退出。
    try:
        ensure_clean_data_for_date(
            active_runner.storage,
            active_runner.loader,
            active_runner.cleaner,
            active_runner.client,
            corrected_trade_date,
        )
    except Exception as exc:
        logger.warning(f"补齐 {corrected_trade_date} 的 clean 数据失败: {exc}")
    loader = DataLoader(active_runner.storage, verbose=False)
    daily_data = loader.load_clean_daily_by_date(corrected_trade_date)
    if daily_data is None or daily_data.empty:
        raise ValueError(f"无法加载 {corrected_trade_date} 的价格数据")

    prices = {}
    for _, row in daily_data.iterrows():
        price = row.get("close")
        if pd.isna(price) or float(price) <= 0:
            price = row.get("pre_close")
        if pd.isna(price):
            continue
        price_val = float(price)
        if price_val > 0:
            prices[row["ts_code"]] = price_val
    stock_names = loader.build_stock_names_dict()
    positions_df = active_runner.broker.get_positions_detail(
        prices, corrected_trade_date, stock_names
    )

    storage = PaperStorage()
    config = storage.load_config()
    initial_capital = (
        config.get("initial_capital", active_runner.account.initial_capital)
        if config
        else active_runner.account.initial_capital
    )
    cash = active_runner.account.get_cash()

    if positions_df.empty:
        total_cost = 0.0
        total_value = 0.0
        total_profit = 0.0
    else:
        total_cost = float(
            positions_df["买入成本"].sum()
            + (positions_df["持仓股数"] * positions_df["买入均价"]).sum()
        )
        total_value = float(positions_df["当前市值"].sum())
        total_profit = float(positions_df["浮动盈亏"].sum())

    total_assets = cash + total_value
    total_pnl_pct = (
        (total_assets - initial_capital) / initial_capital * 100 if initial_capital > 0 else 0.0
    )
    round_pnl_pct, _, _ = active_runner.broker.calculate_round_pnl_metrics(
        total_assets=float(total_assets),
        total_cost=float(total_cost),
        total_profit=float(total_profit),
    )

    return PaperPositionSnapshot(
        trade_date=corrected_trade_date,
        runner=active_runner,
        stock_names=stock_names,
        prices=prices,
        positions_df=positions_df,
        cash=float(cash),
        total_cost=total_cost,
        total_value=total_value,
        total_profit=total_profit,
        total_assets=float(total_assets),
        round_pnl_pct=round_pnl_pct,
        total_pnl_pct=total_pnl_pct,
        initial_capital=float(initial_capital),
        rebalance_info=_get_rebalance_status(corrected_trade_date),
    )


def format_positions_mobile(
    trade_date: str,
    runner: Optional[PaperTradingRunner] = None,
) -> str:
    """生成手机友好的持仓 Markdown 文本。"""
    try:
        snapshot = load_position_snapshot(trade_date, runner=runner)
    except Exception:
        return f"无法加载 {trade_date} 的价格数据"

    total_sign = "+" if snapshot.total_pnl_pct >= 0 else ""
    round_sign = "+" if snapshot.round_pnl_pct >= 0 else ""

    lines = [
        f"持仓概览 ({snapshot.trade_date})",
        f"总资产: {snapshot.total_assets:,.0f}",
        f"现金: {snapshot.cash:,.0f} | 市值: {snapshot.total_value:,.0f}",
        f"本轮: {round_sign}{snapshot.round_pnl_pct:.2f}% | 总: {total_sign}{snapshot.total_pnl_pct:.2f}%",
    ]
    if snapshot.rebalance_info:
        lines.append(snapshot.rebalance_info)
    lines.append("")
    lines.extend(
        format_next_day_instructions(
            snapshot.trade_date,
            runner=snapshot.runner,
            stock_names=snapshot.stock_names,
        ).splitlines()
    )
    lines.append("---")

    if snapshot.positions_df.empty:
        lines.append("当前无持仓")
        return _md_join(lines)

    df_sorted = snapshot.positions_df.sort_values(by="收益率(%)", ascending=False)
    for index, (_, row) in enumerate(df_sorted.iterrows(), 1):
        code_display = row["股票代码"]
        if "(" in code_display and code_display.endswith(")"):
            ts_part = code_display[: code_display.index("(")]
            name_part = code_display[code_display.index("(") + 1 : -1]
            code_display = f"{name_part}({ts_part})"

        pnl_pct = row["收益率(%)"]
        pnl_sign = "+" if pnl_pct >= 0 else ""
        lines.append(f"{index}. {code_display}")
        lines.append(f"   {row['持仓股数']:.0f}股({row['买入均价']:.2f}->{row['当前价格']:.2f})")
        lines.append(f"   {pnl_sign}{pnl_pct:.2f}% ({pnl_sign}{row['浮动盈亏']:,.0f})")

    return _md_join(lines)


def format_next_day_instructions(
    trade_date: str,
    runner: Optional[PaperTradingRunner] = None,
    stock_names: Optional[Dict[str, str]] = None,
) -> str:
    """格式化下一交易日待执行买卖指令（等宽表格：名称/数量/权重/T0 收盘/涨跌停/金额）。"""
    active_runner = runner or PaperTradingRunner(verbose=False)
    corrected_trade_date = active_runner._correct_trade_date(trade_date)
    next_trade_date = active_runner._get_next_trade_date(corrected_trade_date)

    if not next_trade_date:
        return "下一交易日指令: 无后续交易日"

    instructions = active_runner.paper_storage.load_instructions(next_trade_date) or []

    lines = [f"下一交易日指令 ({next_trade_date})"]
    if not instructions:
        lines.append("无待执行买卖指令")
        return "\n".join(lines)

    sell_instructions = [
        instruction for instruction in instructions if instruction.action == "sell"
    ]
    buy_instructions = [instruction for instruction in instructions if instruction.action == "buy"]
    lines.append(f"卖{len(sell_instructions)}笔 买{len(buy_instructions)}笔")

    loader, daily_frame = _load_instruction_context(active_runner, corrected_trade_date)
    resolved_stock_names = stock_names
    if resolved_stock_names is None:
        resolved_stock_names = _build_stock_names(loader) if loader is not None else {}

    if sell_instructions:
        lines.append("")
        lines.append("卖出-")
        lines.extend(
            format_instruction_table(
                build_instruction_rows(
                    sell_instructions,
                    action="sell",
                    stock_names=resolved_stock_names,
                    daily_frame=daily_frame,
                ),
                "sell",
            )
        )

    if buy_instructions:
        lines.append("")
        lines.append("买入-")
        lines.extend(
            format_instruction_table(
                build_instruction_rows(
                    _normalized_buy_items(buy_instructions),
                    action="buy",
                    stock_names=resolved_stock_names,
                    daily_frame=daily_frame,
                ),
                "buy",
            )
        )

    return "\n".join(lines)


def _normalized_buy_items(instructions: List[Any]) -> List[Dict[str, Any]]:
    """买入指令 → 展示项（原因按旧口径归一化，去掉重复补位标签）。"""
    return [
        {
            "ts_code": instruction.ts_code,
            "shares": instruction.shares,
            "target_weight": instruction.target_weight,
            "reason": normalize_trade_reason(instruction.reason),
        }
        for instruction in instructions
    ]


def _load_instruction_context(
    runner: PaperTradingRunner, trade_date: str
) -> tuple[Optional[DataLoader], Optional[pd.DataFrame]]:
    """加载指令展示所需的 T0 行情（只读；失败仅告警，价格列降级为 ``-``）。"""
    storage = getattr(runner, "storage", None)
    if storage is None:
        return None, None
    try:
        loader = DataLoader(storage, verbose=False)
    except Exception as exc:  # noqa: BLE001 - 展示层降级：加载失败不阻断指令清单
        logger.warning(f"指令展示初始化数据加载失败: {exc}")
        return None, None
    try:
        daily_frame = loader.load_clean_daily_by_date(trade_date)
    except Exception as exc:  # noqa: BLE001 - 展示层降级：缺 T0 行情不阻断指令清单
        logger.warning(f"指令展示加载 T0({trade_date}) 行情失败: {exc}")
        daily_frame = None
    return loader, daily_frame


def format_trade_result(result: PaperTradeExecutionResult) -> str:
    """生成手机友好的交易执行结果 Markdown。"""
    lines: List[str] = [f"交易执行完成 ({result.corrected_date})", ""]

    stop_loss_count = len(result.stop_loss_actions)
    pending_sell_count = len(result.pending_sell_actions)
    t1_buy_count = sum(1 for action in result.t1_actions if action["action"] == "buy")
    t1_sell_count = sum(1 for action in result.t1_actions if action["action"] == "sell")

    lines.append(f"止损: {'无触发' if stop_loss_count == 0 else f'{stop_loss_count}笔'}")
    lines.append(f"延迟卖出: {pending_sell_count}笔")
    if result.t1_actions:
        lines.append(f"T1执行: 买{t1_buy_count}笔 卖{t1_sell_count}笔")
    else:
        lines.append("T1执行: 无待执行指令")

    if result.t0_targets:
        lines.append(f"T0信号: {len(result.t0_targets)}个新目标(明日执行)")
    elif result.t0_status == "already_run":
        lines.append("T0信号: 今日已执行过")
    elif result.t0_status == "not_rebalance_day":
        lines.append("T0信号: 非调仓日")
    elif result.t0_status.startswith("error:"):
        lines.append(f"T0信号: 执行失败 - {result.t0_status[6:]}")
    elif result.t0_status == "no_targets":
        lines.append("T0信号: 调仓日但未生成目标(数据可能不足)")
        if result.feature_error_detail:
            lines.append(f"原因: {result.feature_error_detail}")
        if result.missing_factors:
            lines.append(f"缺失因子: {', '.join(result.missing_factors)}")
    else:
        lines.append("T0信号: 非调仓日或无新目标")

    if result.protected_stocks:
        lines.append(f"盈利延续保护: {len(result.protected_stocks)}只")

    rebalance_info = _get_rebalance_status(result.corrected_date)
    if rebalance_info:
        lines.append(rebalance_info)

    if result.missing_factors:
        total_factor_count = 5
        loaded_count = total_factor_count - len(result.missing_factors)
        lines.append("")
        lines.append(f"⚠ 因子覆盖: {loaded_count}/{total_factor_count}")
        lines.append(f"缺失: {', '.join(result.missing_factors)}")

    _append_trigger_section(lines, "止损卖出", result.stop_loss_actions, result.stock_names)
    _append_protected_section(lines, result.protected_stocks, result.stock_names)

    if result.pending_sell_actions:
        lines.append("")
        lines.append("--- 延迟卖出 ---")
        for index, action in enumerate(result.pending_sell_actions, 1):
            name = result.stock_names.get(str(action["ts_code"]), "")
            lines.append(f"{index}. {name}({action['ts_code']})")
            status = action.get("status", "")
            if status:
                lines.append(f"   量{action.get('shares', '?')}, {status}")
            else:
                lines.append(f"   量{action.get('shares', '?')}")
            lines.append(f"   因{action.get('reason', '未知')}")

    if result.t1_actions:
        t1_buys = [action for action in result.t1_actions if action["action"] == "buy"]
        t1_sells = [action for action in result.t1_actions if action["action"] == "sell"]
        lines.append("")
        lines.append("--- T1 今日操作明细 ---")
        if t1_buys:
            lines.append("买入-")
            for index, action in enumerate(t1_buys, 1):
                name = result.stock_names.get(str(action["ts_code"]), "")
                lines.append(f"{index}. {name}({action['ts_code']})")
                weight_str = _extract_weight(str(action.get("reason", "")))
                parts = [f"量{action['shares']}"]
                if weight_str:
                    parts.append(weight_str)
                lines.append(f"   {', '.join(parts)}")
        if t1_sells:
            lines.append("")
            lines.append("卖出-")
            for index, action in enumerate(t1_sells, 1):
                name = result.stock_names.get(str(action["ts_code"]), "")
                lines.append(f"{index}. {name}({action['ts_code']})")
                lines.append(f"   量{action['shares']}, 因{action['reason']}")

    if result.t0_instructions:
        buy_instructions = [
            instruction for instruction in result.t0_instructions if instruction.action == "buy"
        ]
        sell_instructions = [
            instruction for instruction in result.t0_instructions if instruction.action == "sell"
        ]
        lines.append("")
        lines.append("--- T0 明日交易指令 ---")
        if buy_instructions:
            lines.append("买入-")
            for index, instruction in enumerate(buy_instructions, 1):
                name = result.stock_names.get(instruction.ts_code, "")
                lines.append(f"{index}. {name}({instruction.ts_code})")
                weight_str = _extract_weight(instruction.reason, instruction.target_weight)
                parts = [f"量{instruction.shares}"]
                if weight_str:
                    parts.append(weight_str)
                lines.append(f"   {', '.join(parts)}")
        if sell_instructions:
            lines.append("")
            lines.append("卖出-")
            for index, instruction in enumerate(sell_instructions, 1):
                name = result.stock_names.get(instruction.ts_code, "")
                lines.append(f"{index}. {name}({instruction.ts_code})")
                lines.append(f"   量{instruction.shares}, 因{instruction.reason}")
    elif result.t0_targets:
        lines.append("")
        lines.append("--- T0 明日目标 ---")
        for index, target in enumerate(result.t0_targets, 1):
            name = result.stock_names.get(str(target["ts_code"]), "")
            lines.append(f"{index}. {name}({target['ts_code']})")
            lines.append(f"   权{target['target_weight']:.2%}, 因{target['reason']}")

    lines.append("")
    lines.append("---")
    try:
        snapshot = load_position_snapshot(result.corrected_date, runner=result.runner)
        lines.append(f"持仓: {len(snapshot.positions_df)}只 | 现金: {snapshot.cash:,.0f}")
        lines.append(f"总资产: {snapshot.total_assets:,.0f}")
        total_sign = "+" if snapshot.total_pnl_pct >= 0 else ""
        round_sign = "+" if snapshot.round_pnl_pct >= 0 else ""
        lines.append(
            f"本轮: {round_sign}{snapshot.round_pnl_pct:.2f}% | 总: {total_sign}{snapshot.total_pnl_pct:.2f}%"
        )
    except Exception:
        lines.append(
            f"持仓: {len(result.runner.account.get_positions())}只 | 现金: {result.runner.account.get_cash():,.0f}"
        )

    # 附加下一交易日买卖计划（与纸面交易 positions 看齐）
    try:
        lines.append("")
        next_day_text = format_next_day_instructions(
            result.corrected_date,
            runner=result.runner,
            stock_names=result.stock_names,
        )
        lines.extend(next_day_text.splitlines())
    except Exception:
        pass

    return _md_join(lines)


def _build_stock_names(loader: DataLoader) -> Dict[str, str]:
    """从 stock_basic 构建股票名称映射。"""
    return loader.build_stock_names_dict()


def _md_join(lines: List[str]) -> str:
    """拼接钉钉 Markdown 行文本。"""
    result = []
    for line in lines:
        if line.strip():
            result.append(line + "  ")
        else:
            result.append("")
    return "\n".join(result)


def _extract_weight(reason: str, target_weight: float = 0.0) -> str:
    """从文本中提取权重。"""
    if target_weight > 0:
        return f"权{target_weight:.2%}"
    match = re.search(r"权重[=:]([\d.]+)", reason)
    if match:
        return f"权{float(match.group(1)):.2%}"
    return ""


def _append_protected_section(
    lines: List[str], protected_stocks: List[str], stock_names: Dict[str, str]
) -> None:
    """追加盈利延续保护区块（钉钉端保持紧凑，避免消息过长）。"""
    if not protected_stocks:
        return

    max_items = 8
    lines.append("")
    lines.append("--- 盈利延续保护 ---")
    for index, ts_code in enumerate(protected_stocks[:max_items], 1):
        name = stock_names.get(ts_code, "")
        label = f"{name}({ts_code})" if name else ts_code
        lines.append(f"{index}. {label}")

    remaining = len(protected_stocks) - max_items
    if remaining > 0:
        lines.append(f"其余 {remaining} 只已省略")


def _get_rebalance_status(trade_date: str) -> str:
    """计算已持仓交易日和距下次调仓剩余交易日。"""
    try:
        paper_storage = PaperStorage()
        rebalance_state = paper_storage.load_rebalance_state()
        config = paper_storage.load_config()
        if rebalance_state is None or config is None:
            return ""

        last_date = rebalance_state.get("last_rebalance_date")
        rebalance_freq = config.get("rebalance_freq", 20)
        if not last_date:
            return ""

        storage = Storage()
        loader = DataLoader(storage, verbose=False)
        trade_cal = loader.load_clean_trade_cal()
        if trade_cal is None:
            return ""

        trade_dates = trade_cal[trade_cal["is_open"] == 1]["cal_date"].tolist()
        if last_date not in trade_dates or trade_date not in trade_dates:
            return ""

        last_idx = trade_dates.index(last_date)
        current_idx = trade_dates.index(trade_date)
        days_held = current_idx - last_idx
        days_remaining = max(0, int(rebalance_freq) - days_held)
        return f"已持 {days_held}d 剩 {days_remaining}d"
    except Exception:
        return ""


def _append_trigger_section(
    lines: List[str],
    title: str,
    actions: List[Dict[str, object]],
    stock_names: Dict[str, str],
) -> None:
    """追加风控触发明细区块。"""
    if not actions:
        return

    lines.append("")
    lines.append(f"--- {title} ---")
    for index, action in enumerate(actions, 1):
        name = stock_names.get(str(action["ts_code"]), "")
        lines.append(f"{index}. {name}({action['ts_code']})")
        parts = [f"量{action['shares']}"]
        can_execute = action.get("can_execute")
        if can_execute is not None:
            parts.append("可执行" if can_execute else "跌停无法卖")
        lines.append(f"   {', '.join(parts)}")
        lines.append(f"   因{action['reason']}")
