#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Walk-forward 薄入口脚本。"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.lazybull.common.logger import setup_logger
from src.lazybull.ml.walk_forward.backtest import run_oos_backtest
from src.lazybull.ml.walk_forward.cli import (
    _normalize_selected_split_indices,
    parse_walk_forward_args,
)
from src.lazybull.ml.walk_forward.reporting import (
    build_daily_topk_detail_df,
    chain_nav_splits,
    write_walk_forward_holdings_snapshot,
    write_walk_forward_topk_details,
    write_walk_forward_trade_details,
)
from src.lazybull.ml.walk_forward.runner import (
    _filter_splits_by_selected_indices,
    run_walk_forward,
)
from src.lazybull.ml.walk_forward.summary import write_walk_forward_summary
from src.lazybull.ml.walk_forward.training import (
    SEED_ENSEMBLE_KEEP_MIN_MODELS,
    SEED_ENSEMBLE_KEEP_TOP_RATIO,
    _align_to_trade_date,
    _build_ensemble_sub_models,
    _build_main_board_codes,
    _build_split_training_candidate,
    _evaluate_train_result_val_daily,
    _filter_to_main_board,
    _resolve_ensemble_seeds,
    _seed_model_sort_score,
    _select_ensemble_validation_result,
    _train_model_on_window,
    compute_offset_windows,
    execute_deploy_training,
    execute_split_training,
)


def _v2_plan(args: argparse.Namespace, data: Path, spec) -> tuple:
    from scripts.train_ml_model import native_training_plan
    from src.lazybull.v2.train.value_frames import quote_path
    from src.lazybull.v2.train.walk_forward.utils import generate_walk_forward_splits_by_count

    cal, dates, plan = native_training_plan(data, args.final_date, args.batch_id, spec)
    cutoff, batch = plan["deploy_asof"], plan["batch"]
    if args.initial_capital <= 0:
        raise ValueError(f"初始本金必须为正 {args.initial_capital}")
    splits = generate_walk_forward_splits_by_count(
        cal,
        args.split_count,
        cutoff,
        spec.train_window_months // 12,
        args.test_window_months,
        spec.holding_period_days,
        end_at_cutoff=True,
    )
    missing = [d for d in dates if d >= splits[0].train_start and not quote_path(data, d).is_file()]
    plan.update(
        capital=args.initial_capital,
        missing_clean_daily=missing,
        windows=[asdict(split) for split in splits],
    )
    return cal, dates, cutoff, batch, missing, plan


def run_v2(
    args: argparse.Namespace,
    project: Path = project_root,
    *,
    data_root: Path | None = None,
) -> Path | dict:
    from scripts.train_ml_model import NativeTrainingBatch
    from src.lazybull.common.config import get_data_root
    from src.lazybull.v2.hosts.backtest.replay import run_oos_backtest
    from src.lazybull.v2.hosts.paper.daily_assembly import PRICE_LOOKBACK_DAYS
    from src.lazybull.v2.sleeves import get_sleeve_spec
    from src.lazybull.v2.sleeves.value.spec import A20_POLICY
    from src.lazybull.v2.train.walk_forward.backtest import BacktestHostParams
    from src.lazybull.v2.train.walk_forward.data_state import training_batch
    from src.lazybull.v2.train.walk_forward.orchestrator import (
        OrchestratorHostConfig,
        V2WalkForwardOrchestrator,
    )

    data = Path(data_root if data_root is not None else get_data_root()).resolve()
    spec = get_sleeve_spec("value")
    config = spec.build_model_config()
    cal, dates, cutoff, batch, missing, plan = _v2_plan(args, data, spec)
    if args.plan_only:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan
    if missing:
        raise FileNotFoundError(f"缺少必需行情分区 {missing[:10]}")
    out = data / "walk_forward" / batch
    deployed = out / "deploy/registry"
    with training_batch(out, plan, project, data) as complete:
        if complete:
            return deployed
        native = NativeTrainingBatch(data, out, dates, spec, cutoff)
        bt = BacktestHostParams(
            bt_top_n=spec.top_n,
            bt_rebalance_freq=spec.holding_period_days,
            bt_initial_capital=args.initial_capital,
            bt_max_weight_per_stock=A20_POLICY["max_weight_per_stock"],
            bt_max_per_industry=A20_POLICY["max_per_industry"],
            bt_sell_timing=A20_POLICY["sell_price"],
            position_sizing=A20_POLICY["position_sizing"],
            kelly_vol_window=A20_POLICY["kelly_vol_window"],
            kelly_max_leverage=A20_POLICY["kelly_max_leverage"],
            stagger_tranches=A20_POLICY["stagger_tranches"],
            price_lookback_days=PRICE_LOOKBACK_DAYS,
        )
        host = OrchestratorHostConfig(
            str(data),
            str(out),
            backtest=bt,
            domain=spec.domain,
            domain_markets=native.markets,
            sleeve_identity=native.identity,
            batch_run_id=batch,
            backtest_runner=run_oos_backtest,
            model_publication=native.publish,
            training_input_files=native.frames.consumed_files,
            completed_deployment=deployed.exists(),
            value_input_reader=native.frames.eligible,
        )
        runner = V2WalkForwardOrchestrator(
            host,
            registry=native.registry,
            storage=native.storage,
            loader=native.loader,
            frozen_through=cutoff,
            trade_calendar=cal,
        )
        runner.run(
            config,
            args.split_count,
            cutoff,
            native.trainer,
            native.store,
            test_window_months=args.test_window_months,
            deploy_train=True,
        )
    return deployed


def main():
    """主函数。"""
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--engine", choices=["v2"])
    selected, _ = selector.parse_known_args()
    if selected.engine == "v2":
        parser = argparse.ArgumentParser(description="v2 价值袖滚动训练与折外回测")
        parser.add_argument("--engine", required=True, choices=["v2"])
        parser.add_argument("--final-date", required=True)
        parser.add_argument("--split-count", type=int, default=14)
        parser.add_argument("--test-window-months", type=int, default=6)
        parser.add_argument("--initial-capital", type=int, default=1_000_000)
        parser.add_argument("--batch-id")
        parser.add_argument("--plan-only", action="store_true")
        args = parser.parse_args()
        setup_logger(log_level="INFO")
        result = run_v2(args)
        if not args.plan_only:
            print(f"v2 价值袖部署候选已登记 {result}")
        return
    if {"-h", "--help"}.intersection(sys.argv[1:]):
        print("现行 v2 价值袖的训练与折外回测参数请见 --engine v2 --help。")
    args = parse_walk_forward_args()
    run_walk_forward(args)


if __name__ == "__main__":
    main()
