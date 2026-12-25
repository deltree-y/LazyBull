# LazyBull 项目契约与 AI 编码代理指南

> A股量化研究与回测框架（价值红利方向）
> 当前版本 v0.211.101

> 本文件是项目**唯一权威契约库**（2026-12-25 由原 `CLAUDE.md` 与 `AGENTS.md` 合并）。
> 历史入口 `CLAUDE.md` 与 `.github/copilot-instructions.md` 仅保留薄指路；
> 中文优先：注释、文档、提交信息、与用户交流均使用中文；
> 改动前必须通读本文件，实现与契约冲突时以本文件为准。

## 1. Copilot 快速执行规则（最高优先级）

**以用户最初的问题为准，跑偏立即停止并提醒（2026-12-21 用户裁决）**

- 适用于所有会话，包括续接、上下文压缩和跨会话交接。先明确用户最初要解决的问题和期望交付，保留后续补充的约束。只有用户明确改变目标时才替换原目标。
- 新增验证、重跑或转向其他任务前，先判断结果能否改变原问题的结论、推进交付或解除实际阻碍。已有证据足以回答的部分先回答。不得仅因 `PARTIAL`、旁支缺证或新增优先级标签反复加验、推迟原任务。
- **一旦发现跑偏，立即停止偏离方向的工作，并在继续操作前主动提醒用户。** 说清原问题、偏到哪里、目前能回答什么、回到原问题的最短下一步。原目标清楚且已获授权时直接回到原任务。需要改变目标或扩大范围时，等用户明确决定后再做该分支。

**固定项目目录（2026-12-06 用户约定）**　本机项目根目录固定为 `D:\my_pro\LazyBull`。研究、编码、测试和回放都在此目录进行。禁止另建项目级目录、仓库副本或 Git 工作树。历史归档放在项目内的 `data/backup/`，临时核验放在 `temp/`。

### 1.1 语言要求
- 所有注释、回答、进度更新统一使用中文。

### 1.2 修改前后要求
1. 修改前：先阅读本文件，理解架构和约束。
2. 修改后：若实现与本文不一致，必须同步更新本文件。
3. 修改后：若涉及代码改动，更新以下文件。
   - CHANGELOG.md
   - README.md
   - pyproject.toml（版本号）
4. README.md 只承载项目介绍与使用文档，**不包含 changelog**；所有版本变更记录一律写入 CHANGELOG.md。
5. **大规模改动前置确认（2026-12-25 用户裁决）**：代码增/删/改预计超过 1,000 行时，动手前必须先向用户说明改动范围、理由与目的，获用户确认后再执行。

### 1.3 版本号规则
- **功能完全落地前只递增小版本号**（0.127.0 -> 0.127.1；含分阶段实现的功能：Phase 1/2/3/4 各自
  只算同一功能的一部分，直到最终验证/接线全部完成才递增大版本号）。
- 功能完全落地后才递增大版本号（示例: 0.15.x -> 0.16.0）。
- Bugfix/优化/重构：递增小版本号（示例: 0.15.1 -> 0.15.2）。

---

## 2. 项目定位

- 项目名称：LazyBull
- 核心目标：A股量化研究、训练、回测、纸面交易一体化
- 策略方向：价值红利
- v2 研究袖的 A2.0、A1.9 及后续 B/C/D 版本映射见 [研究袖版本对照](docs/guide/research_sleeve_versions.md)。编制研究方案、回测表及交接材料时按该页引用。
- Python 版本：^3.12
- 包管理：Poetry
- TuShare 积分：8000
- 数据源：TuShare Pro 为主（辅以 akshare、efinance）；Token 经 `.env` 的 `TS_TOKEN` 注入（python-dotenv 加载）
- 长期无人值守优先；研究数据取得与取数边界见 §5「新增研究数据的取得方式」「A 袖因子池的结构化取数边界」
- 交易边界前提：A 股现货、非杠杆；不考虑打新/新股配售等制度性随机收益（详见 §5）

---

## 3. 目录职责（结构化索引）

### 3.1 核心代码目录

| 路径 | 职责 |
|---|---|
| src/lazybull/common | 配置、日志、日期、成本、TradingConfig |
| src/lazybull/data | TuShare 客户端、分区存储、懒加载、清洗、clean 批量构建 build_clean、ensure 自动补齐、按年分区 raw（dividend_raw / holdertrade_raw / repurchase_raw / top10_floatholders_raw / top_inst） |
| src/lazybull/factors | 因子库（技术、量价、行业、基本面、另类数据、高积分因子、风控因子 risk/ 子包、股东增减持 holdertrade、股票回购 repurchase、**十大流通股东 top10_floatholders**） |
| src/lazybull/features | 特征工程、120日预热、截面缓存、因子补齐、freshness 缓存修复、批量流水线 pipeline |
| src/lazybull/quality | 数据质量扫描、规则判定、Parquet 快照与静态 HTML 报告 |
| src/lazybull/ml | **旧生产训练与注册（生产未切换）**；T5 后共享件唯一来源在 v2/common、训练/WF 新落点见 v2/train |
| src/lazybull/backtest | 回测引擎、T0/T1 执行链路、动态 Top-N、Kelly 仓位、评估面板 eval_panel |
| src/lazybull/trading | 回测/纸面共享决策核心（买入计划、卖出规则、仓位计算） |
| src/lazybull/signals | MLSignal 与 EnsembleSignal，Top-N 排序与门控（含 A5 下行风险惩罚路由后处理，默认关） |
| src/lazybull/risk | 止损、止盈、风控模型（PositionRiskModel/label_builder）、期末异常亏损模型 terminal_loss 子包（labels/dataset/mother_section/coverage_audit/block_stats/train/model/artifacts）、持仓期动态退出模型 per_stock_exit 子包（evaluate/labels/features/dataset/coverage_audit/train/model/artifacts；**S3 已判定终止，引擎接入不实施**）、风控因子预计算 precompute（因子本体归 factors/risk） |
| src/lazybull/portfolio | 组合与行业约束、权重处理 |
| src/lazybull/paper | 纸面交易主链路、账户、券商、存储、共享 runtime/reporting/performance |
| src/lazybull/universe | 选股域 |
| src/lazybull/v2 | v2 契约区实现（子模块较多，明细见表下条目） |
| src/lazybull/live | 实盘接口预留 |
| src/lazybull/drv | 树莓派硬件显示驱动 |
| src/lazybull/data/fund_market_sync.py | 场内 ETF 日线、复权因子年度分区、基金基础信息、就绪核对及来源回执 |
| src/lazybull/v2/core/accounting/defensive_etf_book.py | 防御 ETF 物理账本与 A2.0 双桶自然现金流协调 |
| src/lazybull/v2/hosts/paper/defensive_etf_support.py | 纸面防御 ETF 账本装配、指令和联合估值投影、完整代恢复 |

**`src/lazybull/v2` 子包一览**

- **store**：P1 数据底座（data_store / manifest / panel_builder / panel_reconcile / column_groups / normalized / labels_builder / replay_compare / ledger_validate）与 P3 前迭代（write_lock / manifest_wal / reconcile_rules / row_domain / label_refresh / store_identity）
- **common**：protocols 协议层、rules 共享纯函数、date_utils、cost、trade_status、suspend_calendar、xgboost_compat、feature_utils、trading_config、table_schema、chain_metrics、eval_utils、freshness、model_registry、model_schema
- **evidence**：runs_loader（契约 §9 硬校验）、runs_convert、signal_ruler、fingerprint_keys、runs_schema、标定与重抽样
- **core**：P2a 内核（decision / accounting / execution / signal）
- **hosts**：backtest（runtime / replay / reporter / runs_writer / panel replay 适配）、native_engine（P4 T3 单袖合并边界）、paper（P4 T2 纸面宿主）、testbed（P5b 虚拟时钟试车场 + T4/T5 referee/drawdown + T6 rehearsal，产物仅落 `data/paper_shadow/p5b_testbed`，运行手册 `docs/guide/p5b_testbed_runbook.md`）
- **reporting**：P6 报告系统 T0.5~T5（contracts / deps / validation / 只读快照 / 驾驶舱 / 实验 / 趋势 / 自包含渲染与安全校验）
- **train**：P3 训练适配与 WF 编排（core / data_adapter / frame_cache / eval / run_logger / trainer + walk_forward）
- **sleeves**：value 袖 spec

### 3.2 脚本目录

| 路径 | 职责 |
|---|---|
| scripts/download_raw.py | 下载原始数据（另类数据集含 `--download stk_holdertrade` / `repurchase` / `top10_floatholders`） |
| scripts/update_basic_data.py | 更新基础信息 |
| scripts/build_clean_features.py | 清洗/构建特征（薄入口；核心在 data/build_clean.py 与 features/pipeline.py；支持 `--enable-holdertrade-features` / `--enable-repurchase-features`） |
| scripts/quality_dashboard.py | 全历史数据质量静态看板 |
| scripts/train_ml_model.py | 单次训练 |
| scripts/train_terminal_risk_model.py | 期末异常亏损风控模型训练（terminal_loss 第一阶段：标签+离线模型；默认 ModelRegistry 版本化保存，--fixed-name 为 WF 折目录固定名覆盖模式；三段 Train/Val（早停）/ES（评估）；--feature-set full\|core\|ic_admit 与 --objective binary\|rank_pairwise 消融位） |
| scripts/summarize_terminal_risk_wf.py | terminal_risk WF 汇总（summary.csv + 按 _d*/_lr* 消融后缀分组调参分 tuning_scores.csv + 跨 batch 台账 tuning_history.csv；固定名别名缺失时回退 v{N}_report.json / v{N}_metadata.json） |
| scripts/analyze_terminal_risk_gate.py | terminal_risk 门禁区间重判（折级自举 + 逐折分块 moving-block 区间，产物 gate_ci.csv / gate_ci_block.csv） |
| scripts/walk_forward.py | 滚动训练 |
| scripts/compare_walk_forward.py | 实验对比与稳定性汇总（薄入口，CLI + re-export） |
| scripts/compare/fold_subset.py | 折子集链式对比逻辑：加载/校验（折集合+逐折窗口+数据态）/子集指标/逐折明细 |
| scripts/compare_wf_fold_subset.py | 折子集链式对比（薄入口）：省时消融实验（`--selected-split-indices`）与基线在**同一折子集**上的可比对照 |
| scripts/analyze_factor_health.py | 选股因子体检（薄入口；CLI + 编排 `scripts/factor_health/` 子包） |
| scripts/factor_health/ | 因子体检子包（constants/scan/analysis/report/diagnose）：覆盖率、逐日截面 RankIC（分年+regime）、相关矩阵聚类、模型使用度与候选清单/排除清单输出；diagnose 提供偏 IC（增量信息）、覆盖-标签差与使用度稳定性 |
| scripts/analyze_factor_diagnosis.py | 因子诊断 v2（薄入口）：偏 IC / 覆盖显著性 / 使用度稳定性 → 《数据改良候选清单》（含预期效应量级与“14 折 MDE≈5pp”可检出性标注） |
| scripts/audit_model_columns.py | 模型列集审计（薄入口，v0.121.0）：逐版本 `*_features.json` → 列集配置分组 / 配置差异对比 / 漂移台账 / 出现频次 / 跨来源（部署 vs 折）差异 |
| scripts/materialize_factor_health_snapshot.py | 体检快照物化（v0.124.0；`--with-holdertrade` / `--with-repurchase` / `--with-top10fh` 家族登记表）：把「特征清单 + 运行时派生列」物化到独立临时数据根（目录联接复用生产 clean/raw/models），并驱动体检 + 诊断，使运行时派生家族可被扫描且不碰生产数据 |
| scripts/model_audit/ | 模型列集审计子包（constants/columns/report）：只读特征清单，不写回模型或特征产物 |
| scripts/compare/ | 实验对比分析子包（constants/loading/aggregate/scoring/metrics_desc/detail_display/excel/report） |
| scripts/ana/analyze_factor_importance.py | 因子重要性分析 |
| scripts/ana/analyze_factor_stability.py | 指定模型版本并展开集成子模型的因子使用稳定性分析 |
| scripts/ana/analyze_signal_execution_gap.py | 分析信号日 Top30、实际买入与真实持仓收益的转化损耗 |
| scripts/ana/analyze_exit_selection_value.py | 持仓期动态退出评估（per-stock exit 第一/二层判据）：域内 ρ、选择增量 vs 随机对照、块自举；支持台账回检与分数表现算 fwd_k，中文表头） |
| scripts/paper_trade.py | 纸面交易入口（config/run/positions/real/model-info/adjust） |
| scripts/bot_service.py | 钉钉机器人交易服务（复用纸面交易共享链路） |
| scripts/respi/lcd35_display.py | 树莓派 3.5寸 LCD 主入口 |
| scripts/respi/lcd35 | 3.5寸 LCD 模块化组件 |
| scripts/respi/set_backlight.py | LCD 背光亮度调节 |
| scripts/batch_walk_forward.ps1 | 批量滚动训练 |
| scripts/batch/batch_terminal_risk_wf.ps1 | terminal_loss 风险模型滚动 WF（研究型，**14 折与选股 OOS 逐一对齐**，覆盖 2018-11-26~2025-12-12；输出根 `data/walk_forward/terminal_risk_wf_oos14`；汇总门禁；每折 --fixed-name 固定名产物；三段 Train/Val/ES：`ValStart = EsStart − $val_months_list 月`、`TrainStart = ValStart − $train_window_years_list 年`；ES 末端 = `min(bt_end, 下一窗首日−1)` 保证互不重叠；对齐规则的存在理由：`select_fold_for_date` 取 `val_end ≤ date` 中最大者 ⇒ 只有 ES 对齐窗首日才能保证窗前无前视、窗内不换模；消融配置项 `$train_window_years_list` / `$val_months_list` / `$eval_metric_list` / `$random_state_list`，数组即消融，后缀 `_w{N}y` / `_v{N}m`（恒追加）/ `_em*`（多值追加）/ `_s{N}`） |
| scripts/batch_train.ps1 | 批量训练 |
| scripts/batch_backtest.ps1 | 批量回测 |
| scripts/batch_paper_trade.ps1 | 批量纸面交易 |
| scripts/ana/analyze_drawdown.py | 回撤归因分析 |
| scripts/analyze_policy_sidecar.py | terminal_loss 政策旁路（P2-1）：持仓快照打分 → 风险台账/触发清单/阈值扫描（中文表头） |
| scripts/calibrate_exposure_gate.py | terminal_loss 暴露门控 E2（P2-2）：校准段拟合阈值或滚动分位阈值 → 三臂（E2/纯regime/纯分数）离线评估；`--export-table` 另导出引擎可读系数表（按交易日历补齐缺口），产物中文表头落 `<batch>/暴露门控E2[_滚动{W}日]/` |
| scripts/batch/batch_policy_sidecar.ps1 | 政策旁路批量打分入口（P2-1）：按 **WF batch**（`data/walk_forward/batches/*`）选择快照打分，参数 `-ListBatches` / `-Batch` / `-Arms` / `-PHi` / `-PAbs` / `-NoDayPct` / `-NoMissed`；产物落 `<batch>\policy_sidecar<arm>\`，日志落仓库根 `logs/` |
| scripts/summarize_exit_wf.py | 持仓期动态退出 WF 汇总（S3）：只读盘落证据重算逐折第一层判据（复用 `evaluate.py`），按超参签名（`k/fs/mcw/s`）分组判定；产物 `退出WF逐折.csv` / `退出WF分组判定.csv` |
| scripts/batch/batch_exit_model_wf.ps1 | 持仓期动态退出 WF 批量（S3）：季度 ES 窗口 10 折（2023Q3..2025Q4），`Val = EsStart − 3 月`、`Train = ValStart − 12 月`；逐折 `--fixed-name` 落 `data/models/per_stock_exit/folds/<折>_k5_v3m`，日志落 `logs/`，跑完自动汇总。**结论：第一层不通过 → S4/S5 不实施**（R-005） |
| scripts/v2_p1/ | v2 P1 数据底座构建/对账/验收脚本（backfill_panel 全历史回填 / reconcile_panel 严格门+归因门对账 / verify_immutable_partitions 不可变分区校验 / bench_panel_perf 性能门 / shadow_path_acceptance 影子通路验收 / recover_manifest manifest 显式恢复（P3 前新增，dry-run 默认） 等；验收结论见 `docs/reports/v2_p1_final_report_20261006.md`） |
| scripts/v2_p2a/ | v2 P2a 内核搬运验收工具（replay_b0 B0 批次驱动 / input_manifest 门 1 输入哈希清单 / check_replay_closure_diff 门 2 代码态闭包 diff / compare_replay_vs_b0 门 3/4/5 指纹·成交·净值比对；八道门终态见实施规划 §15.2） |
| scripts/v2_p3_pre/ | v2 P3 前工程义务工具（migrate_store_manifest 行域迁移 / update_daily_store 逐日日更与标签追赶、受控恢复 / verify_store_iteration + verify_iteration_parts 真实验收：日更 forming、历史影子 sealed/性能、幂等与故障门；均默认 dry-run，生产写入须单独授权 --execute） |
| scripts/v2_p3/ | v2 P3 T5 验收工具（t05b_* 隔离根/指纹/证据；t5_arm_runner 三臂批驱动；t5_compare_gates 三道比较边；run_data_impact_attribution F11 归因；replay/replay 预算；验收专用不入生产链路） |
| scripts/v2_p6/ | P6 报告系统阶段工具（T0.5：build_corpus 合成标准/压力语料 / reference_generator 固定合成参考件 / measure_report 5 冷+5 热打开测量 / measure_generation 5 次完整进程 / freeze_t05_contracts 契约冻结与开工基线 / run_t05_acceptance P6-M0.5 可复跑验收；T1~T5：run_t1~run_t5_acceptance 各阶段可复跑验收 + build_t2/t3/t4_corpus 分面语料 + **check_real_golden 真实 P5b 三族 golden 独立核验（非 pytest）**；验收专用不入生产链路，Playwright 只许验收侧） |

### 3.3 其他目录

| 路径 | 职责 |
|---|---|
| tests | 测试（50+） |
| configs | 配置文件 |
| data | raw/clean/features（含 v2 P1：`features/panel` 热区 / `features/panel_archive` 冷区；P3 前起追加 ≥20260703 日更段 structural 分区）/labels（v2 P1 标签 3 表；P3 前起日更段初建一律 forming、专用刷新才可 sealed）/models（stock_selection/risk/terminal_loss 三平级模型家族 + factor_exclude_list.json）/paper/reports/walk_forward/frozen_reference/v2_p1（P1 冻结验收基准，3,518 分区）/v2_p3（T5 三臂与 B0' 证据根）/runs（v2 runs 契约结构正式出口，P2a 起；批次目录含 batch_meta/summary/chain_nav/folds/*）/backup/v2_p3_pre（P3 前 run 级同代快照：manifest/bak/WAL/受影响文件） |
| docs | 文档（按类别归档：contracts / data / experiments / guide / glossary / PR / reports + 本地 plans / review；顶层仅 roadmap / BREAKING_CHANGES / terminal_loss_risk_register 三份治理文档；规范见 §5「文档归档规范」） |
| logs | 临时日志目录（项目共识：临时 log 统一写这里，已 gitignore，见 7.7；唯一入口 `common/config.py::get_logs_dir()`） |
| temp | 临时文件目录（项目共识：临时脚本/中间产物都放这里，已 gitignore，见 7.7） |
| examples | 示例 |
| .env | 敏感环境变量 |
| pyproject.toml | Poetry 配置 |

---

## 4. 核心数据流（Copilot 重点理解）

### 4.1 离线训练与回测链路

1. TuShare API -> scripts/download_raw.py -> Storage(raw, 按日期分区 Parquet)
2. scripts/build_clean_features.py（DataLoader + FeatureBuilder，120日预热）
3. 标签过滤模式（二选一）
   - --horizon 20：single 模式，仅主 horizon 非空过滤
   - --horizons 5 10 20：all 模式，所有 horizons 同时非空
4. 输出特征统一含 y_ret_5/y_ret_10/y_ret_20，schema 保持一致
5. 公告型 PIT 因子保留原值并新增 freshness_days
6. Storage(features/cs_train, 含标签)
7. scripts/train_ml_model.py 或 scripts/walk_forward.py -> XGBoost + data/models/stock_selection/model_registry.json（版本化注册）
8. MLSignal（Top-N + 门控）-> 回测引擎（backtest_runtime 工厂 / walk_forward OOS）-> 报告
9. walk-forward OOS 按 split 导出成交与执行归因 -> analyze_signal_execution_gap.py

### 4.2 纸面交易链路（自动补齐）

1. scripts/paper_trade.py run
2. ensure_features_for_date（features/ensure.py）
3. ensure_basic_data -> ensure_clean_data_for_date -> ensure_raw_data_for_date
4. 自动补齐原始数据：daily、adj_factor、suspend、stk_limit、moneyflow、daily_basic、stock_st、margin_detail
5. _load_factor_data 增量补齐因子
   - fina_indicator -> fina_indicator_vip
   - stk_holdernumber -> stk_holdernumber
   - forecast -> forecast_vip
   - margin_detail -> margin_detail
   - cyq_perf -> cyq_perf
   - express -> express_vip
   - fund_portfolio -> fund_portfolio
   - cashflow -> cashflow_vip
   - income -> income_vip（分红支付率归母净利润）
   - moneyflow_hsgt -> moneyflow_hsgt
   - top_list -> top_list
   - report_rc -> report_rc
   - consensus_revision：由 report_rc 衍生（无额外下载）
   - dividend -> dividend（分红送股，按 ann_date 年分区；PIT 见分红政策因子契约）
   - stk_holdertrade -> stk_holdertrade（股东增减持，按 ann_date **年分区**；因子由 `--enable-holdertrade-features` 控制，见因子契约）
   - repurchase -> repurchase（股票回购，按 ann_date **年分区**；因子由 `--enable-repurchase-features` 控制，见因子契约）
6. FeatureBuilder.build_features_for_day -> Storage(features/cs_infer, 无标签, 含 freshness_days)
7. MLSignal 输出交易指令

### 4.3 钉钉机器人链路

1. scripts/bot_service.py（trade/pos/model/paper；positions 为 pos 兼容别名）
2. 复用 src/lazybull/paper/runtime.py 与 reporting.py
3. 与 paper_trade.py 共用交易执行、持仓和估值数据；钉钉持仓用紧凑分列渲染。
4. `trade` 默认 `next`；`pos` 默认取当前纸面账户最后一次交易日，无记录时提示。
   `pos` 概览用初始资金与查询日总资产计算累计收益，基准采用 TuShare `index_daily`
   的中证 A100（`000903.SH`），以账户起始日昨收和查询日收盘计算价格收益。
   基准按单指数单日分页取到空页、去重并核对唯一精确记录，缺数显式降级。

### 4.4 数据分层（三层 Parquet 分区）

- **raw**：TuShare 原始数据；`trade_cal`/`stock_basic` 单文件，行情类按日 `YYYY-MM-DD.parquet`，公告类按年 `YYYY-12-31.parquet`。
- **clean**：去重（`ts_code`+`trade_date`）、复权价格（`*_adj`）、可交易标记（`tradable`/`is_st`/`is_suspended`/`is_limit_up`/`is_limit_down`）。
- **features**：`cs_train/`（含 `y_ret_5/10/20`）与 `cs_infer/`（无标签），按交易日 `YYYYMMDD.parquet`，两层 schema 必须一致。
- **统一日期契约**：各层日期字段统一 `YYYYMMDD` 字符串；涨跌停/停牌标记仅由 cleaner 层生成。

---

## 5. 核心设计模式

- **v2 防御 ETF 物理双桶契约（阶段一）**。
  - 新 `paper` 账户模板默认采用 `80/10/10`，即 80% A2.0 股票、10% `511260.SH` 十年国债 ETF、10% `518880.SH` 黄金 ETF。
  - 关闭 `defensive_etf` 时，纯股票链路与 100% A2.0 逐位一致。
  - 双桶仅使用场内现货，非杠杆。
  - ETF 以 100 份整手在开盘撮合，免印花税。
  - 现金分红与份额拆分前后资产误差小于 `1e-4` 元。
  - 1 月和 7 月以股票批次自然到期卖出的现金流再平衡，设置 1% 死区和 100 元股票现金缓冲，零强拆在途股票。
  - 生效后，账户就绪门核对 ETF 当日与上一交易日行情和复权因子。
  - 纸面联合持仓、现金和估值仍经完整代发布，CLI、钉钉和 LCD 展示复用已发布估值。
  - B2.0 研究回放仅列为历史证据包（证据等级 H）。

- **v2 价值袖 A2.0（2026-12-09）**。
  - 当前价值袖规格使用行业维护时间代理及完整 37 对表示。
  - 训练、折外回测与纸面经 `PanelDataStore.load_value_inputs` 读取同日截面。
  - 训练保留原标签母域，推理使用当时可证资格。
  - 三种子 42／61／82 经同一 v2 信号模型评分。
  - 当日收盘后生成排名，独立纸面账户按明确训练截止日选模。
  - 该账户在每个成功提交日（含无成交日）发布引擎日终 NAV，半提交恢复取同一权威日终值。
  - 既有账户继续依原协议在成交日投影 NAV。
  - 运行命令和账户口径见[价值袖训练与纸面验证](docs/guide/v2_value_paper.md)。

- **新增研究数据的取得方式（2026-12-19 用户澄清，更新 2026-11-19 口径）**。
  - 目标是上线后长期无人值守。
  - 按是否需要持续更新区分来源，日、周、季、年等任何周期的外部更新均须走 TuShare 等稳定、可自动调用的结构化接口，验证实际更新频率、分页完整性、重试和故障恢复。
  - 上线后的例行运行不得依赖网站文件、网页解析、人工导出或定期手工维护，包括故障兜底。
  - 一次取得即可长期复用的历史底表或固定资料，允许从网站下载、一次性导入或自行生成。
  - 留存原件或可复算的生成规则与输入、来源、取得时间、覆盖区间、版本及摘要，可离线恢复。
  - 混合来源须划清历史与增量边界，记录何时实际可用，禁止把后来获知的信息倒填到过去。
  - 仍限个人可公开免费使用或公开标价的外部来源，记录依据，采购沿用用户预算与授权，排除询价代取。
- **A 袖因子池的结构化取数边界（2026-11-24 冻结，2026-12-19 澄清）**。
  - 持续更新的行情、财报、资格、披露时点、修订核对及其真实数据验算仍用可追溯的结构化 raw 或获准的正式结构化接口。
  - 一次性底表适用上一条，例如已归档的申万历史分类，须在结构化入库及来源核验后使用。
  - 自行生成的规则或数据须标明推导依据，不得冒充当时可得的外部事实。
  - 网页正文、公告 PDF、搜索摘要、截图和人工摘录不能替代持续更新接口或成为这类数据的验算依据。
  - 接口说明仅用于字段解释。
  - 既有冻结实验仍执行各自原协议，见 [A 袖结构化数据续行协议](docs/experiments/a_full_source_rebuild_structured_continuation_20261124.md)。
- **阶段二 E4-B（2026-12-19，v0.211.97）**。
  - A2.0 正常日更在原 `ensure_value_day` 锁内以原字节冻结申万历史与码表，经 TuShare 正式 HTTPS 分页取得 SW2021 码表和当前成分。
  - 实际上海观察时刻不晚于当日收盘且纳入日可证时才在当日可见，盘后顺延，历史修订和旧版行业键沿用原解析。
  - 不可变观察代先发布，整日回执另行钉住实际视图与展示摘要。
  - 采集失败只登记缺口并沿用可信证据，结构损坏停止相关发布。
  - 模型、纸面／回测的可选行业上限和持仓展示共用按日视图，默认行业上限不变。
  - 历史档案写保护与恢复见[值袖指南](docs/guide/v2_value_paper.md#申万行业日更与恢复)，实施边界见[E4-B 原生接入协议](docs/plans/v2_stage2_e4b_sw_tushare_native_protocol_20261219.md)。
  - 12 月 21 日实际截面、正式首次生效日及经济影响分别跟踪，P7 与 E4-A 冻结证据保留，聚类替换与 48 次重训计划终止。
- 交易边界契约（项目前提，2026-09-21）：本项目只考虑 **A 股现货、非杠杆** 交易；**禁止**引入期权、股指期货、融资融券、杠杆 ETF/分级基金等一切杠杆或衍生品工具。任何方案、实验与收益/回撤评估都必须在此前提下进行；不得把加杠杆、衍生品对冲等叠加计算计入可行方案的收益或回撤改善。
- 收益来源边界契约（2026-09-22）：**不考虑打新/新股配售等制度性随机收益**——中签是随机分布、依赖账户规模与制度假设、不可回测复现；任何策略的收益/回撤评估只基于二级市场现货交易本身，禁止把打新收益计入策略能力或用于达标评估。
- 分区存储：按日期分区 Parquet，降低内存占用。
- 懒加载：DataLoader 与 MLSignal 首次使用再加载。
- 自动补齐：纸面交易自动补齐 raw/clean/因子数据。
- 工厂模式：SignalFactory、ModelRegistry（含旁路 metadata）。
- 前置信号门控：legacy/composite/disabled 三模式。
- 统一配置：TradingConfig dataclass 统一脚本参数。
- 数据结构：Position/Order/Fill/TargetWeight 使用 dataclass。
- 统一日期契约：raw/clean/features 各层日期字段统一为 YYYYMMDD 字符串。
- 账户展示契约：纸面交易与 LCD 的起始日解析和自然日复合年化仅允许在 `paper/performance.py` 实现，禁止脚本复制公式；
  - 周期图使用真实 NAV 总资产，同日取最后记录，不按当前持仓倒推历史、不填补缺行。
  - LCD 调仓倒计时复用 `trading/stagger.py` 排期，分批识别 anchor 与 last_scheduled。
  - SMB 缓存有效期 180 秒，远端亮屏时段持续按需同步，盘外 10 分钟刷新；
  - 读取失败保留有效快照，不能伪装为空仓。
  - LCD 日内图只接受**当日**实时快照（日线/已发布估值回退快照或非当日快照一律跳过，行情时间晚于当前时间视为旧日残留也跳过）；
  - 当日图不得被更早交易日或更少点数覆盖（upsert 拒绝降级、落盘拒绝缩点）；
  - 盘中（交易日 9:30-15:00）固定显示日内图（无采样点用空图占位），收盘后保留当日图直到周期图补齐当日再切换。
- 数据质量截止契约：质量扫描只使用显式 `--end-date` 或现有 `raw/daily` 最新分区作为权威截止，不得按当前日期或交易日历外推下载缺口；覆盖率按各层有效起点与配置尾差计算，分区级缺失仅展示，错误门禁使用扫描区间行数加权缺失率。
- 集成验证契约：多偏移/多种子集成仅使用晚于全部训练及早停截止日的共同未见 calibration；参与子模型筛选的 calibration 不复用为独立验证集。
- 因子裁剪实验契约：生产清单 `data/models/factor_exclude_list.json`；
  - 候选实验用 `--factor-exclude-file` 独立清单；
  - `factor_prune` 启用时清单缺失/非法必须报错，禁止静默降级全因子训练。
  - 裁剪对 `zscore_x` / `zscore_x_sz` **成对联动删除**——"孪生去重"实验不可用该机制（实测 49 列清单实删 82 列、A-B 实验 A≡D）；
  - 要"只删一侧"必须另设特征集开关并重新预登记。
- 因子体检契约（v0.119.0）：输出五类候选（低覆盖/跨期翻号/弱信息/几乎未用/同簇冗余）+ 排除清单 JSON（`exclude_factors`）；**候选只是实验输入不是裁剪依据**（市场级截面常数不参与截面 IC 判定、负 IC ≠ 坏因子）；采纳必须经 WF A/B（预登记判据 + 噪声带）；只读不写回。
- 因子诊断契约（v0.120.0）：产出《数据改良候选清单》（覆盖缺口/无增量信息/有信号未用/使用不稳/缺失携带信息/口径退化）；
  - **偏 IC（控制簇代表后的秩残差）才是"冗余"硬定义**；
  - 覆盖缺口先判根因、不得默认"补数据"；
  - 每条须标注预期效应量与可检出性（14 折 MDE≈5pp 标尺；列级 0~1pp 不可判定，只能登记、不得据此开 WF 实验）。
  - （注：「MDE≈5pp」为 v1 冻结前估计；v2 F7 修订窗口按密网格功效标定把净值层 MDE 实测定稿为 **12pp**——5pp 检出仅 20%、8pp 50%，见 v2 方案 §3.5。）
- 净值判据噪声带契约（v0.120.0）：仅换种子 14 折实测 ΔCAGR −3.62pp / Δ夏普 −0.144 / **ΔMaxDD −0.59pp** ⇒ CAGR/夏普可检出下限 5~8pp、**ΔMaxDD 作主判据**；
  - MDE ∝ 1/√n（折数）、1/√k（种子组），加折/加种子性价比低；
  - 效应 < 噪声带（列级 0~1pp）不得用 WF 追。
  - （注：「可检出下限 5~8pp」被 v2 F7 实测取代——+8pp 检出仅 50%（半功率点）、+12pp 85% 达 80% 阈值；ΔMaxDD 主判据地位不变，但裁决域限定为回撤型改进，见 v2 方案 §5 功效适用域。）
- 可用性标记契约（v0.121.0）：结构性缺失（一致预期/两融资格/基金持仓/业绩快报）显式化统一由 `factors/availability.py` 提供、**只能运行时派生**（禁止写回 cs_train/cs_infer）；
  - 语义 = 任一来源列非空 → 1；
  - 训练侧 `prepare_training_data(enable_availability_markers=...)`、推理/OOS 侧在缺失列补齐**之前**派生（否则静默 NaN / KeyError）；
  - 开关入 `train_params` 与 summary、与家族因子开关解耦。
  - 实测（14 折单臂）不通过判据 ⇒ **不采纳**；
  - 但 gain 份额合计 ≈0.78% 属列集扰动带内**不可判定**，**不得**读作"可得性信息无用"；
  - 后续载体走样本域/标签而非再加 0/1 列。
- 列集审计契约（v0.121.0）：`scripts/audit_model_columns.py` 只读各版本 `*_features.json` 回答「掉列 vs 换配置」；同一模型目录会累积多套配置（实测 60 个版本只有 12 套列集），逐版本 diff **不得**直接当掉列证据（先做配置分组）；「间断出现」列区分开关驱动与缺失率门禁；只读不写回。
- 信号层筛选契约（v0.122.0）：`scripts/compare_wf_signal_metrics.py` 用逐日 Top-K 做**同日配对**差分 + **交易日分块自举**（块长必须小于交易日数），输出 Δ平均持有期收益/Δ命中率区间；
  - **不含成本/调仓/Kelly/路径，只作筛选**（先过信号层再跑全量净值 A/B，最终裁决以链式净值判据为准）；
  - 两臂交易日集合不一致必须报错。
  - 首轮标定噪声带 = Δ收益 **±10 bps（≈±9%）**、Δ命中率 ±0.6pp；
  - **「加列」默认带稀释成本**（colsample 摊薄，裁剪 −24.9%、加 4 列 −9.5%）——新因子/数据源先过尺子（相对降幅 ≥9% 才值得跑 A/B），禁止用单臂净值口径追列级效应。
- 国内数据源默认直连。自建 HTTP 请求统一走 `common/data_network.py` 的 `domestic_session` 或 `domestic_request`，第三方 SDK 内部请求走 `sdk_network`，接入新 SDK 时须核实其实际访问域名并补离线代理测试。禁止仅在脚本入口清理进程代理或设置全局 `NO_PROXY=*`。钉钉消息等非数据请求沿用原网络设置。
- TuShare 分页读取契约（v0.123.0）：接口普遍有**单次请求行数上限**且**超限不报错**（默认只回最新 N 行）⇒ 凡新增/改造拉取必须：
  - ① 翻页读到返回空（触顶页继续翻，`max_pages` 兜底告警）；
  - ② 分页后**全字段去重**（跨页重复实测 ≈1.8%）；
  - ③ 完整性用「分页合计 == 小窗口独立拉取合计」断言；
  - ④ 总量上限接口（如 `report_rc` 100k）走自适应二分。
  - **禁止以"单次调用成功"作为数据完整依据**；
  - 单页上限/offset 语义/跨页重复必须写进数据集契约。
- 新增数据集 raw 存储契约（v0.124.0）：存储布局必须在方案阶段（`docs/*_pit_audit.md` 或计划文档）写定并登记（分区维度与粒度/文件命名/水位字段/增量回拉窗口/去重口径）；**默认按年分区**（`data/raw/<dataset>/YYYY-12-31.parquet`），仅有实测理由才改；实现与方案不一致必须先改方案再改代码。
- repurchase 数据集契约（v0.125.0）：raw 按 `ann_date` 年分区；
  - 单页 2000 且超限静默（不翻页丢 67%）⇒ `limit=2000`+offset 翻页；
  - 无自然唯一键 ⇒ `(ts_code, ann_date, proc)` 多行明细保留、聚合在因子层；
  - PIT 锚点只有 `ann_date`（缺失 0%）；
  - 水位 = 分区内最大 `ann_date`、回拉 3 天；
  - 非法/缺失 `ann_date` 剔除并告警；
  - **单列缺失不得当零值**（口径在因子层写定）。
  - 审计见 `docs/data/repurchase_pit_audit.md`。
- top10_floatholders 数据集契约（v0.127.0）：raw 按 `end_date`（报告期）年分区；
  - 单页 6000 且超限静默 ⇒ `limit=6000`+offset 翻页；
  - 跨页重复 0 但仍全字段去重；
  - 唯一键 `(ts_code, end_date, ann_date, holder_name)`，同键多行**必须留到因子层取 `hold_amount` 最大行（禁止求和/按行取前 N）**；
  - `ann_date` 缺失 0% ⇒ **无需版本状态机**；
  - **禁用 `start_date/end_date` 参数**（增量按 `period`）；
  - 水位 = 分区内最大 `end_date`，刷新 = 回拉最近 2 个已存报告期 ∪ 区间内尚无数据的报告期（**缺口补齐**，缺一期即永久空洞）；
  - 非法/缺失 `end_date` 剔除并告警。
  - 审计见 `docs/data/top10_floatholders_pit_audit.md`。
- top10_floatholders 因子契约（v0.127.1，口径见 `docs/data/top10_floatholders_pit_audit.md` §6）：6 值列（`tfh_top10_ratio`/`tfh_top1_ratio`/`tfh_inst_ratio`/`tfh_inst_count`/`tfh_social_security_flag`/`tfh_concentration_chg`）+ `tfh_freshness_days` + 哨兵 `tfh_schema_v1`。
  - **长线机构 = `holder_type` 整串相等白名单 6 类**（社保/年金/保险类，实测 4.66% 行），基金类与资管/券商/信托**不纳入**，**禁止模糊子串**。
  - 聚合：同键多行取 `hold_amount` 最大行、组内取金额前 10、`hold_float_ratio` 缺失行按 0 贡献跳过、`tfh_top1_ratio` 取组内 max、环比对齐上一已存报告期（不用 `hold_change`）。
  - **PIT = `ann_ord ≤ T` 最新披露**；
  - **状态保留 + freshness、不做硬断崖**。
  - **填充语义与事件族相反**：有披露 ⇒ 真实值（0 有效），未披露（新股）⇒ **NaN、禁止填 0**；
  - 哨兵全行写当前版本。
  - **容器 = 报告期面板**（全历史 ~27 万行）；
  - 训练/OOS 用 `derive_top10fh_columns` 一次性对齐，`build_top10fh_lookup_by_date` 仅限短区间（>260 交易日报错）。
  - **接线 = 运行时派生四侧**（训练/OOS 评估/OOS 回测/纸面），**不写回 cs_train**；
  - 开关 `--enable-top10fh-features`（启用未传面板必须报错）；
  - 本轮无列集开关。
  - **Phase 3/4：家族终结**——仅 `tfh_concentration_chg` 有强信息（IC +0.0156、t=+13.12、6/7 年同号、家族内外正交）；
  - 单列 A/B **不通过 ⇒ 不采纳、家族终结**（信号 Δ −18.08 bps 三区间全负；净值 ΔMaxDD −5.24pp、逐折 8/14）——**不再开新臂、禁止消融位搜索**；
  - 重开需新信息且重新预登记（`docs/reports/top10fh_wf_ab_result.md`）。
- top_inst（龙虎榜机构席位，v0.127.9，**已终结**）：raw 按 `trade_date` 年分区；
  - 单页 2000 超限 ⇒ 逐日 offset 翻页；
  - 清洗必须先做——行列笛卡尔展开**禁止按行求和**、`buy`/`sell` 列互换时**`net_buy` 是唯一可靠锚**、单日榜优先、机构专用行 sum；
  - 采集须"按年分块写盘 + 断点续传"。
  - 接线已落地（`--enable-top-inst-features`，默认关），但 **WF A/B 不通过 ⇒ 不采纳、家族终结**（信号 +6.77 bps 不显著；ΔMaxDD −3.07pp、逐折改善 0/6）⇒ **不再开新臂、禁止消融位搜索**；
  - 再启仅限新载体（席位身份结构）或新标签域（事件域短窗）且需重新预登记（`docs/reports/top_inst_wf_ab_result.md`）。
- 数据态血缘契约：每次 walk-forward 运行由 `v2/train/walk_forward/data_state.py`（唯一来源；`ml/walk_forward/data_state.py` 为生产未切换期旧实现）采集代码态（git commit + 脏标记）与数据态（关键 raw 数据集最新分区、cs_train 最新分区、dividend 覆盖状态摘要），完整快照落盘为汇总同目录 `data_state_{wf_run_id}.json`，摘要列并入 summary CSV；
  - 数据态 ID 为排除运行标识与采集时间后的稳定指纹。
  - 采集失败仅告警不阻断训练。
  - 对比工具（`scripts/compare/data_state.py`）按数据态 ID 分组，同一对比表混入多个数据态必须显式告警；
  - 配置差异只在同一数据态内比较，跨数据态结论需冻结数据态复跑确认。
- 选股域契约（C 臂已终结，v0.127.15）：**域定义单一来源 `universe/domains.py`**（注册表封闭，未知域名 fail-fast；`--stock-domain` 为超参签名维度入 `train_params` 与 summary，禁止跨取值并组比较）。
  - `markets` 同时作用于训练股票池与回测 universe；
  - **市值上下限只作用于 MLSignal 推理过滤**（训练侧维持"宽域学排序"现状）。
  - 成交额下限（5000 万）与剔金融**不随域变化**。
  - **C 族 A/B 终局（2026-09-26）：不采纳、族终结**——C1（main_small，skip 复用生产模型）：ΔCAGR +2.32pp 但 ΔMaxDD **−7.39pp**、2024-01 折内恶化 9.03pp、最差单日 −8.58%（崩盘段判据三败）；
  - C2（main_gem 必须全折重训）：ΔCAGR **−5.12pp** / ΔMaxDD **−5.91pp**、最差单日 −10.46%。
  - 机制：**扩域收益是「低位反弹期权」、代价是「崩盘放大器」，净值不对称**。
  - **不再开新臂（含 C3），重开仅限新信息（扩域专属崩盘期风控载体）且需新预登记**。
  - 产物层结论：当前架构（主板域 + Top20 + Kelly + e2online_r）即该信号体系的实践最优配置。
- 链式绩效契约：Walk-forward CAGR 必须按同一 split 内有效相邻收益区间数做几何年化；
  - 各 split 重复的起始净值点不计入交易日数。
  - 链式 Sharpe 必须基于 split 内日超额收益计算，日志与对比报表统一复用 `v2/common/chain_metrics.py`（唯一来源；`ml/walk_forward/chain_metrics.py` 为 re-export shim，生产未切换）。
- 折子集对比契约（v0.119.0）：省时消融实验（`walk_forward.py --selected-split-indices`）与基线必须在**同一折子集**上比较，统一走 `scripts/compare/fold_subset.py`（入口 `scripts/compare_wf_fold_subset.py`）：折集合、逐折窗口（`test_start`~`test_end`）、数据态 ID 任一不一致必须报错终止；
  - 子集指标必须把净值归一化到子集起点后复用 `v2/common/chain_metrics.py`（`ml/walk_forward/chain_metrics.py` 为 re-export shim），禁止脚本自建年化公式；
  - 逐折指标按折内起止净值计算。
- 混合标签契约：仅在训练期动态混合 `neu_y_ret_N` 与 `y_ret_N`，不写回特征分区；混合必须先于截面标签变换，权重 0 保持原训练路径。
- 交易归因契约：执行归因仅旁路记录计划槽位、实际买入和失败原因，不参与候选选择、资金计算或成交判断。
- 分批调仓契约：`top_n` 表示组合总持仓数；
  - `stagger_tranches=K` 仅将总槽位和预算拆成 K 批，不放大最终持仓数；
  - 非整除周期按周期比例均匀取整排期。
  - K 必须不超过 `top_n` 与 `rebalance_freq`；
  - 纸面状态分别记录实际执行日与已履行计划日，漏批逐日追赶最早未完成批次，配置变化从当前成功 T0 重建 anchor；
  - T1 买入失败按原排名同日顺延，卖出失败继续延期。
- 到期日契约：持有期到期统一为持有 `rebalance_freq-1` 个交易日时 T0 生成卖出信号、T+1 执行日恰为持有期满当天开盘（实际买入日 B 后第 `rebalance_freq` 个交易日开盘），日常到期兜底路径与调仓路径必须保持同一到期时点；
  - 回测与纸面共用 `trading/sell_rules.py::is_holding_period_exit_due`（阈值 `max(1, holding_period-1)`），禁止任何一侧自行重算阈值。
- 期末异常亏损任务契约（terminal_loss，方案 `docs/plans/terminal_loss/terminal_loss_risk_model_plan.md`）：标签 `R = open_adj(E)/open_adj(T+1)-1`、`Y = 1[R < -k·σ·√h]`，端点价格只用于事后标签绝不入特征；
  - `sigma_daily_20` 严格日历对齐（停牌不压缩、零波动/缺失标记不可用），独立计算不进标准流水线；
  - pct_* 基于标签过滤前完整母截面先排名后筛行；
  - manifest 33 列冻结，缺整列必须报错禁静默缩减；
  - 样本权重 = 1/期限网格大小（组内归一，尺度策略 A 入元数据）；
  - 阶段分割 `label_end_date < 下一段起点`；
  - 标签四态互斥（valid/immature/endpoint_missing/sigma_unavailable），停牌端点缺失不得标安全，E 日跌停保留标签并标 execution_blocked；
  - 全网格分块构建 + 预登记抽样（`every_n_days` 3→1 已登记），禁止未登记变更；
  - **跨 `end=` 属不同签名禁止混组**。
  - **早停段与评估段分离（v0.109.0）**：早停只用 Val 段，ES 段只作报告与门禁；
  - 签名含 `valm=`（旧产物 `valm=0` 带乐观偏差，不得并组）；
  - 折目录后缀恒含 `_v{N}m`。
  - 调参分口径：按 `_d*`/`_lr*`/`_w*`/`_v*`/`_s*` 后缀 × meta 签名（含 random_state、`s=`/`wy=`、`valm=`；meta 为权威）分组；
  - **多种子/多窗口必须独立判定，禁止跨种子/窗口并组取最小**（集成须以"平均预测"为单一对象单独评估）；
  - `tuning_score = 0.5×组内 lift 几何均值 + 0.5×最小值`；
  - 同后缀不同签名拆行禁混比；
  - pred_bias 仅展示不进分数。
- 涨跌停契约：is_limit_up/is_limit_down 仅允许在 cleaner 层生成，features 层只复用不重算。
- 事件衰减契约：`state_keep_event_decay` 策略下，训练侧与推理侧（MLSignal/OOS 评估）必须按同一衰减函数（`v2/common/freshness.py`；`ml/train_core/freshness.py` 为 re-export shim，生产未切换）与模型记录的训练参数（`train_params.freshness_strategy` / `event_freshness_half_life_days`）复现指数衰减；
  - 新增衰减逻辑只允许落在该公共模块。
- report_rc 身份与增量契约：唯一研报键为 `ts_code + report_date + org_name + author_name + report_title`，预测行键额外包含 `quarter`；
  - 离线、ensure 与因子聚合必须复用 `data/report_rc.py`，缺少任一身份列必须明确失败，不得降级为弱键。
  - 单日查询必须按 2000 行分页，历史回补以目标 `trade_date` 为锚取近六年，年度累计超限必须按日期自适应二分；
  - 当前年度分区从最大 `report_date` 次日续传并合并，不得以分区存在作为当年完整标志。
- 一致预期因子契约：`cons_eps_revision_30d` 保持全预测期口径，按报告日中值计算近 30 日相对此前 90 日的有界对称修正率；
  - EPS/目标价训练列必须使用当日未复权 `close` 归一化，FY-1 独立保留。
  - 基础与修正状态最多保留 365 日并由公共 freshness 逻辑衰减，禁止恢复 90 日硬断崖。
  - 启用任一一致预期训练开关时对应构建 schema 必须完整，模型 metadata 必须记录全部特征开关。
- 一致预期修正因子契约（v2 重做）：修正因子 EPS 必须使用 `eps` 列并按绝对财年分组（锚定年 FY1 与 FY0 按窗口内有效 eps 覆盖报告日数多者优先，持平取 FY1），禁止回退净利润口径、混合预测期或跨年混合不同绝对财年；
  - `cons_eps_dispersion` 为同日同财年研报级分歧度，`cons_eps_revision_accel` 按真实日历天数斜率，`cons_rating_upgrade_ratio` 真实读取 `rating`；
  - 已删除 `cons_revision_target_upside`；
  - 哨兵列 `cons_revision_schema_v2` 由 handler 对当日全截面恒写当前版本号（含无数据股票），语义重做时递增哨兵值；
  - 训练入口校验哨兵列缺失、NaN 或版本不符必须失败；
  - 缺 eps 列必须明确失败不得静默零因子。
- 北向口径契约：2024-08-19 前净买入仅写入 `north_net_buy*`，之后成交额仅写入 `north_turnover*`，非所属口径为 0；禁止同一特征列跨两种经济语义，`north_turnover_flag` 仅作口径指示。
- 纸面全空列放行与缓存失效契约（v0.211.98）：纸面配置 `allow_all_empty_features`（`signal_penalty` 区块，**默认 false**；经 `PAPER_CONFIG_TO_V2` 白名单入 `TradingConfig`）开启后，信号层 `_check_feature_quality` 把「整列全空」从硬拒降为 WARNING 并按缺失值参与预测（XGBoost 原生处理 NaN），**其余拒绝原因一律不变**；
  - 关闭时必须与基线逐位一致，回测/OOS 默认不开（实验数据必须洁净）。
- A2.0 已发布基础截面由整日回执或申万专用引用固定，读取不得覆盖。
  - 未发布的旧缓存保留全空列与 `refresh_fingerprint` 检查。
  - 纸面日更即使已有回执也要对全空 FCF 复查现金流，旧期补录经 `observed_revisions` 按观察日之后的交易日可见，同版唯一补值不得掩盖非空冲突。
  - CLI 和 Bot 的 `live` 路径可复用 `features/a20_inputs/` 的合格未衰减输入，必须验证回执、模型、配方、列序、行情历史、板块、行业视图、可见公告与缓存完整性。
  - 训练、离线回测不读此缓存，纸面每次重做质量检查、评分与交易决策。
  - 恢复见[价值袖纸面指南](docs/guide/v2_value_paper.md#纸面输入缓存与回执恢复)。
- 现金流因子版本化 PIT 契约（schema v3）：可用时间取 `f_ann_date`（缺失回退 ann_date），版本键为 `(ts_code, end_date, f_ann_date)`，同键冲突按 TuShare `update_flag=1` 最新语义确定；
  - TTM 必须由当前期、去年同季度和去年 Q4 的版本事件共同驱动，任一依赖修订都在可用日重算当前期。
  - `fcf`/`fcf_yield` 采用 TuShare `free_cashflow`；
  - 默认加载两年预热；
  - 训练入口校验稳定列名 `cashflow_quality_schema_v2` 的值等于当前版本 3；
  - cashflow_vip 季度及公告日查询均按 6400 分页，近 8 季度每日刷新，首次及每 90 天全历史复查且失败不得推进水位。
  - **ensure 侧增量/修订刷新/季度批量三条路径同样必须显式传 `CASHFLOW_DEFAULT_FIELDS`**——该接口默认字段集不含 `free_cashflow`/`net_profit`，缺省会写出整列为空的分区（实测 2026Q3 分区 5,602 行仅 3 行有 `free_cashflow`），经 `fcf` → `fcf_yield` → `zscore_fcf_yield` 传导后被信号层质量门拒绝预测；
  - `fcf` **不得**照搬 `ocf_to_profit` 的 sparse 状态回退（历史各季度覆盖率 86%~99.9%，缺失属数据源滞后而非结构性稀疏）。
- 风控百分位契约：PositionRiskModel 的 `pct_*` 必须先按完整同日股票截面生成，再筛单股或持仓；禁止在持仓子集内重排，也禁止单股缺失时以 NaN 冒充截面百分位。
- 分红政策因子契约（schema v3）：仅 `div_proc=实施` 行入因子；
  - 状态因子统一在 `ex_date` 生效，首次实施公告至除息前不改变分红历史。
  - 支付率只使用 income 合并报表 `n_income_attr_p`，可用日取 `f_ann_date`（缺失回退 ann_date），版本键为 `(ts_code, end_date, f_ann_date)`。
  - `dividend_days_to_ex_date` 为自然日 0~30，上市满一年且窗口内无已公告除息事件为 31；
  - 该列与 `dividend_recent_imp_ann_10d` 以原始稠密值入模。
  - 逐股 dividend 覆盖状态持久化为 `data/empty/pending/failed`；
  - raw 合并后必须在去重和分年落盘前剔除并告警缺失或非法 `ann_date`，禁止生成伪日期分区。
  - 哨兵列 `dividend_schema_v1` 当前值为 3；
  - 可选因子缓存按实际构建开关校验，训练入口校验缺失/NaN/版本不符必须失败。
  - dividend 下载必须显式请求 `base_share` 字段（TuShare 默认不返回该列），因子构建缺 base_share 列必须明确失败并提示重下，禁止静默零总额产出全 NaN 支付率。
- stk_holdertrade 数据集契约（v0.123.0）：raw 按 `ann_date` 年分区；
  - 单页 3000 且超限不报错 ⇒ `limit=3000`+offset 翻页；
  - **无自然唯一键**（整行重复 24.7%）⇒ 全字段去重、`(ts_code, ann_date)` 多行明细保留（聚合在因子层）；
  - **无 `begin_date/close_date`**，PIT 锚点只能 `ann_date`；
  - 水位 = 分区内最大 `ann_date`、回拉 3 天；
  - 非法/缺失 `ann_date` 剔除并告警（禁止伪年分区）。
  - 审计见 `docs/data/stk_holdertrade_pit_audit.md`。
- stk_holdertrade 因子契约（v0.124.0）：只认 `ann_date`，窗口一律**自然日**开区间 `(T−W, T]`（30/90 日）；
  - **比例列同公告日求和、增/减披露 flag 取 max**（禁止按行计数）；
  - 幅值一律 `change_ratio`（**禁止** `change_vol × avg_price`）；
  - 查询表只输出 90 日内有公告股票，消费侧对窗口外**显式填 0** 保证 8 列全覆盖（**不得**被 0.6 缺失率门禁整删）；
  - `ht_freshness_days` 保持 NaN；
  - **不做公共事件衰减**（窗口滑动即衰减）。
  - 哨兵 `holdertrade_schema_v1`=1。
  - 列集**双处单一来源**：`factors/holdertrade.py::HOLDERTRADE_COLS` 与 `v2/train/core/constants.py::HOLDERTRADE_FEATURE_COLUMNS` 必须同步（有测试锁定；唯一来源，`ml/train_core/constants.py` 为兼容 shim，生产未切换）。
  - `--enable-holdertrade-features` 默认关、训练两侧同时给出。
  - **WF A/B（两轮 full/core）：不通过、家族终结**——A1 ΔMaxDD −6.52pp（逐折 5/14）、A2 信号 −11.25 bps ⇒ **不再开新臂、禁止消融位搜索**（`docs/reports/holdertrade_wf_ab_result.md`）。
- repurchase 因子契约（v0.126.0，口径定稿 `docs/data/repurchase_pit_audit.md` §6.1）：**最小列集** 4 值列 + 新鲜度 + 哨兵 `repurchase_schema_v1`（值 1）：`rp_amount_to_mv_90d`/`rp_amount_to_mv_180d`（**执行类增量金额** ÷ 流通市值）、`rp_exec_flag_90d`、`rp_price_headroom`（窗口内 `high_limit ÷ VWAP − 1`）、`rp_freshness_days`；
  - 窗口自然日开区间 `(T−W, T]`（90/180），PIT 锚点只有 `ann_date`。
  - **执行类 `amount` 累计口径必须取增量**（增量 = 本行 − 上一有效执行类行；更小/首行 = 新计划；NaN ⇒ 0 且不更新基线），**按 `(ann_date, end_date)` 双键排序**，**禁止窗口内直接求和**（否则同笔回购重复计 10 倍+）。
  - 非执行类行（预案/股东大会通过）**不进强度列**；
  - 金额缺失不兜底，整列空报错；
  - VWAP = `amount×10 ÷ vol`。
  - **0 填充**：查询表只输出 180 日内有公告股票，其余显式填 0（不得被门禁整删）；
  - `rp_price_headroom=0` 混同"无公告/无有效上限"。
  - **不做计划级版本化**（延后）；
  - `停止` 不计状态语义、金额仍计入（登记在案）。
  - **接线 = 运行时派生四侧**（训练/OOS 评估/OOS 回测/纸面），不写回 cs_train/cs_infer；
  - 开关 `--enable-repurchase-features`（启用未传表报错）；
  - 列集开关 `--repurchase-feature-set {full,headroom}`（签名维度）。
  - **Phase 3/4：家族终结**——仅 `rp_price_headroom` 有跨期稳定信息（IC +0.0104、t=+7.90、7/7 年同号、居全表 59 百分位）；
  - 单列 A/B **不通过**（信号 −12.19 bps 超门槛；ΔMaxDD +2.58pp 但逐折仅 7/14）⇒ **不采纳、不再开新臂、禁止消融位搜索**（`docs/reports/repurchase_wf_ab_result.md`）。
- stk_holdertrade 运行时派生契约（v0.124.0）：本族列**默认不写入特征分区**（不做 cs_train 全量重建），走**运行时派生**（同可用性标记先例）：训练侧构建查询表（`build_holdertrade_runtime_lookup`，全折共用）→ `prepare_training_data(holdertrade_lookup=...)` 在特征清洗前拼接（已存在列不覆盖）；
  - OOS 评估（`split_training.py`）/ OOS 回测（`backtest.py`）/ 推理（`ensure`）同样派生（否则 KeyError 或被静默补 NaN）；
  - 启用开关未传查询表必须报错。
  - 确需物化列才用 `build_clean_features.py --enable-holdertrade-features`，**禁止**默认依赖分区列或静默跳过旧缓存。
- 运行时派生家族的体检扫描契约（v0.124.0）：体检/诊断只读分区 ⇒ 运行时派生列必须经 `scripts/materialize_factor_health_snapshot.py` 物化到**独立临时数据根**（clean/raw/models 目录联接复用），**禁止**为体检重建生产特征分区。
  - 使用度只认 `_model.joblib`；
  - `_model.json`（Booster）落盘时使用度为"缺失"，**不得读作"未被使用"**（见 `docs/reports/holdertrade_factor_health.md`）。
- 因子归属契约：因子构建统一归入 `src/lazybull/factors/`；风控模型专用因子放 `factors/risk/` 子包（因子本体与预计算入口），`risk/` 仅保留风控逻辑（PositionRiskModel/label_builder/precompute 调度）。新增因子必须遵循此归属，避免因子逻辑散落于脚本或 risk 模块。
- 早停指标契约：实现统一落在 `v2/train/core/eval.py`（唯一来源；`ml/train_core/eval.py` 为兼容 shim，生产未切换）。
  - 整段 `neg_rank_ic`、逐日 `rank_ic_daily` 与排序目标 `ValPooledAUCStopping` 共存；
  - `rank_ic_daily` 分组经 `make_neg_rank_ic_daily` 注入，指标对象**必须可 pickle**（XGBoost wrapper 会存入模型，闭包会触发 PicklingError，必须用模块级类/函数）；
  - df 行序与 X_val 不一致必须报错禁静默降级；
  - `min_best_iteration` 下限仅告警与标记，不得改模型行为。
  - terminal_loss 早停口径由 `TerminalLossTrainConfig.eval_metric` 决定（`logloss` 默认 / `rank_ic_daily`，未知取值报错），**口径入签名（`em=`）禁止跨口径混组**；
  - `sample_weight_eval_set` 时 callable 必须接受并忽略 `sample_weight`。
- terminal_loss 特征集与训练目标契约（v0.111.0/v0.113.0）：`--feature-set {full,core,core_state,ic_admit}` 与 `--objective {binary,rank_pairwise}` 是**超参签名维度**（`fs=`/`obj=`，禁止跨值并组比较）。
  - `STATE_FEATURES = [log_total_mv, pledge_ratio_decayed]` 由 cs_train 母截面提供、**恒随训练矩阵**（缺列硬报错），但**不并入冻结 manifest**（`full` 保持 33 列）；
  - 未纳入候选（`is_loss`/`turnover_percentile`/`pb`）方向跳段翻转，加列必须重新验证、不得静默扩展。
  - **`core_state` 已 8 折实测否定（2026-09-14），不得默认启用**；
  - **不得靠继续加列追 2024H1 缺口**（小于流程自身扰动带），合法路径只有预登记加长 ES 段或接受并登记为数据 regime 限制。
- 风险登记契约（terminal_loss，2026-09-14）：研究门禁的已知偏差与数据 regime 限制统一登记在 `docs/terminal_loss_risk_register.md`，条目必须含事实/根因/影响量化/缓解措施/复审条件，复审后更新状态但保留历史。
  - **缺口小于流程自身扰动带的失败不得作为“模型不可用”结论，也不得据此继续做特征/配置搜索**。
  - **R-001（2024H1 折 daynorm bd10/20 缺 0.0006/0.0058、dayauc 缺 0.0063/0.0142，raw 全过）当前状态：accepted**，缓解落在政策层（设计见 `docs/plans/terminal_loss/terminal_loss_policy_layer_plan.md`：双条件门控 + regime 分段阈值 + 事件驱动复核）。
- 政策旁路契约（terminal_loss P2-1，v0.114.0）：逐日持仓快照由 `backtest/holdings_snapshot.py` 只读记录（引擎默认关闭、OOS 回测显式开启），**不得写回任何持仓状态、不得参与买卖判断**（开关对成交与净值逐位一致）；
  - 旁路产物**一律中文表头**（内部键与中文列名唯一来源 `common/sidecar_schema.py`，缺列硬报错）。
  - 离线打分（`risk/terminal_loss/policy_sidecar.py` + `scripts/analyze_policy_sidecar.py`）必须遵守：
  - ① 只用“该日期时 Train/Val 都已结束”的折模型（ES 段可用于评估），区间外日期跳过并告警；
  - ② 事后标签经 `labels.build_terminal_loss_labels` 按折自己的 `k`/`h_max` 生成后按 (T, 股票, h) 关联，禁止复制公式；
  - ③ σ 用 `compute_sigma_daily_panel`；
  - ④ 截面分位必须在**完整同日截面**内算；
  - ⑤ `剩余持有交易日` 超 [1, h_max] 直接报错；
  - 模型 `feature_names` 中 cs_train 不可得列（如 `full` 的 `pct_*`）必须明确报错。
  - 覆盖：折 ES 窗连续区间（2022-07 起）OOS 日；
  - 动态延期不在本表口径内。
  - **两轮实测（2026-09-14）**：
  - ① 个股截面分位退出**不可用**（持仓域 AUC 0.57–0.59、lift 1.2–1.4、可避免损失合计为负），不得作为退出规则；
  - ② 无条件“日均可得分阈值”组合减仓**三批（top_n=10/15/20）已判终止**，仅保留**条件结构** `市场波动≥上 1/3 × 当日组合平均风险高`（纯市场波动分层对照无效），使用必须带“纯 regime / 纯模型分数”两条对照臂，判据只能是降低平均亏损日频率（不得声称降低 MaxDD/尾部损失）。
  - `ic_admit` 只许用**训练段**筛列、只抽日不抽行（每 5 交易日取完整截面），必含 `remaining_intervals`/`sigma_daily_20`，选中列与 IC 值随折落盘。
  - 排序目标只学当日截面排序（`rank:pairwise` + `qid=trade_date`），分数不是概率：**必须带 Val 段 isotonic 校准器**才能输出 `p_loss`（缺校准器直接报错，禁止脚本分支或把分数当概率；校准器随 artifact 持久化，`MODEL_ARTIFACT_VERSION` 保持 1）。
  - **目标×指标合法组合必须显式枚举（`train.ALLOWED_METRICS`，v0.112.0）**：binary → `logloss`/`rank_ic_daily`；
  - rank_pairwise → `auc`（默认，自实现池化回调，与门禁 `auc_lift` 同向）/`ndcg`（仅对照，易饱和）；
  - 逐行 callable **不得**用于排序目标（实测 IndexError）；
  - `--eval-metric` CLI 默认按目标解析（binary→logloss、rank→auc），单一规则非多层回退。
  - **排序输出必须保留全分辨率（v0.112.2）**：`IsotonicRegression` 大样本会把拟合压成极少档位，禁止把 `calibrator.transform` 当最终 `p_loss`，必须经 `model.py::_restore_ranking_resolution`（档内恢复严格序，幅度 ≤2e-9），校准输入/输出走 float64。
  - **auc 早停不得交回内置 ranking 评估（v0.112.1）**：内置按 query group O(n_g²) 成对展开（6 个月 Val 实测 29.7 亿 > 21.47 亿、8 折 rank 臂全灭）⇒ 用 `ValPooledAUCStopping`，训练完成后 booster 必须**物理裁剪到停点**（模型本体即停点模型；预测不得依赖 wrapper 隐式截断、不得使用停点后多跑的树）。
- pct_* 母截面契约（v0.108.0）：分母必须来自 `build_mother_section`（从 `clean/daily` 重建**标签过滤前完整同日截面**），**禁止用 cs_train 当分母**（实测分母窄约 10%）；
  - 基列复用特征流水线同一实现。
  - 历史窗口 `MOTHER_HISTORY_MONTHS = 7` 与特征流水线一致；
  - 停牌复牌敏感 ⇒ 停牌跨度超窗必须按需回补前收（`_attach_resumption_returns` 向前找前一可用行、`list_date` 排除新股），**禁止靠无限加长窗口回避**。
  - 与 cs_train 同名列逐值校验（容差 1e-6），**窗口级**判定：超容差行占比 >1e-4 或单列最大差 >0.05 ⇒ 实现漂移报错；
  - 否则告警并登记 `mother_section_validation.outliers`（**不得用"日占比"当判据**——同行差异会在后续 20 日窗口连续重现；无交集行必须报错）。
  - 训练行不在母截面域内必须报错、禁止 NaN 冒充；
  - `add_pct_features` 先丢弃已有 pct_* 再重算；
  - `build_training_matrix` 强制传母截面（不做隐式回退）；
  - 分块构建必须用 `MotherSectionCache` 复用折内窗口（禁止逐块重建），缓存窗口为目标日超集、越界报错。
- 覆盖审计契约（v0.108.0）：训练报告必须含 `coverage_audit`——各 label_status 按 h 占比（分块构建用 `LabelCoverageAccumulator` 累计后算比率，禁止平均块内比率；含 execution_blocked 计数）、缺失组 vs valid 组代理画像与截面分位桶条件事件率、`endpoint_delayed` 敏感性；
  - 缺失占比 ≥1% 时必须补 delayed 敏感性；
  - 占比与代理差异必须报告，禁止静默丢弃端点缺失样本。
- 门禁区间契约（v0.108.0）："组内 lift 最小值 ≥ 1.1"是点估计门禁，不得单独作为进入第二阶段的充分依据（区间口径由 `analyze_terminal_risk_gate.py` 补充）。
  - **分组选择必须显式可见**：默认 `--select latest`（刚跑完的那批）、`--select best` 只作调参口径不能默认、`--signature` 优先级最高；
  - 每次运行必须回显选中签名与折目录。
  - 折级自举只反映"换一批制度"（抽不到比观测最小值更差的折），最差折是否达标只能用逐折 moving-block 区间回答；
  - 块长不得 ≥ 可用交易日数（必须报错或跳过，禁止静默缩小块长）；
  - 成对比较必须共用同一日期块抽样且两组键逐行对齐（`block_paired_delta`），禁止只比较两条独立区间是否重叠。
  - **双判据（v0.110.0）**：raw（`p_loss`）与 daynorm（`p_loss_daypct`）必须**并列登记**、共用阈值且都满足"逐折区间下限 > 阈值"（实测两口径失败折不同，禁止据单一口径宣布通过/不通过）。
  - **第三判据 dayauc（v0.112.0）**：`dayauc`（`auc_lift = 2×AUC`，随机=1）只作交叉验证、**不得单独宣布通过或绕过两个 lift 判据**；
  - 新增判据必须对基线同样重算。
  - `--score-mode {both,raw,daynorm,dayauc,all}`；
  - `gate_ci.csv` 含 `metric` 列；
  - `--block-jobs` 按折并行必须与串行**逐位等价**。
- 模型目录契约：`data/models` 按模型家族分平级子目录——选股 `stock_selection/`（model_registry.json / latest_model_version.txt / ml_train_runs.csv 随目录，路径统一经 `common/config.py::get_stock_selection_models_root / get_ml_train_runs_csv`）、风控 `risk/`、terminal_loss `terminal_loss/`；
  - 新增家族禁止平铺根目录；
  - `factor_exclude_list.json` 固定在 models 根。
  - terminal_loss 模型**任何模式都必须经 ModelRegistry 版本化注册**（v2 侧注册表唯一来源 `v2/common/model_registry.py`；旧 `ml/model_registry.py` 生产未切换保留）。
  - `save_terminal_loss_artifacts`，model_type 固定 `xgboost_terminal_loss`，**禁止含 "classifier" 子串**——`get_latest_version` 会跳过该子串导致取不到 latest；
  - `--fixed-name` 只表示**额外**写固定名别名（可覆盖），禁止恢复"只写固定名、下次训练即覆盖"旧行为；
  - ES 逐行预测随模型落盘（门禁重采样依赖）。
- 公告类 PIT 加载窗口契约（v0.108.2）：PIT 前向填充型公告数据必须从**全量历史起点**加载（禁止按批次预热窗口传下界）；
  - `pledge_stat` 季频用 `data/loader_announcement.py::ANNOUNCEMENT_PIT_LOOKBACK_START`（"20100101"）作下界、上界仍传 `end_date`；
  - 离线与纸面必须同步（窗口过短会使某季度分区取不到、质押列整列缺失被静默零填充）；
  - `share_float` 窗口维持原状（属待决策）。
- cs_train 局部重建契约（v0.108.2）：不得用局部重建覆盖生产 `cs_train` 分区（`macd_*`/`turnover_percentile`/`vol_regime_percentile`/`mkt_ma250_ratio`/`days_to_unlock` 依赖加载窗口长度，局部重建必然产生非陈旧性数值位移）；
  - 确需重建先冻结并登记窗口口径，校验时把"窗口差异"与"数据修订"分开归因。
- 暴露门控 E2 契约（terminal_loss P2-2，v0.116.0）：政策门的**校准与评估必须成对**——阈值只在校准段拟合、评估段套用，两段重叠直接报错；
  - 非 valid 标签行剔除并告警，同日 `市场波动状态` 不唯一直接报错，层内校准日数低于下限拒绝校准，降暴露系数必须落于 (0, 1]。
  - **两种阈值口径不得混组比较**：`--threshold-mode fixed`（固定校准段阈值）与 `rolling`（滚动分位，阈值只用 `[t−W, t−1]` 窗口）；
  - 口径必须落进逐日表的 `阈值口径` 列与臂标签。
  - **三臂必须并列报告**：E2（regime×层内分数）、纯 regime、纯模型分数，缺任一对照臂无法证明增量（实测：纯 regime 触发在更安全的日子）。
  - 判据只能是**降低平均亏损日频率与幅度**，不得以 MaxDD/尾部损失为判据；
  - `收益项/成本项/净增量` 是一阶代理（台账事后收益是持有期口径、逐日行重叠），**幅度不可读作净值**（实测相差一个数量级），组合级净值必须由 P2-3 shadow 模式回测给出（乐观 T+1 口径含开盘跳空伪影，只能读方向）。
  - 新增因子/表结构必须同步 `common/sidecar_schema.py`（生产者/消费者同源，缺列硬报错）。
- 暴露覆盖契约（terminal_loss P2-3 shadow，v0.117.0/118.0）：引擎侧只允许两件事——
  - ① **买入预算基数**乘信号日暴露系数（`backtest/exposure_override.py`；调仓与补齐两条买入路径都要乘，否则降暴露会被补齐买回）；
  - ② **每日判定后按比例主动减仓**（`backtest/exposure_trim.py`）。
  - 系数表两列 CSV（`日期, 暴露系数`，落于 (0,1]；缺失日按 1.0 计数告警）；
  - 引擎默认关闭（表为 None）必须**逐位一致**。
  - **导出表必须按交易日历补齐台账缺口并顺延前一状态**（台账缺 13%；不补则规则大半不生效）；
  - 文件名 **ASCII**。
  - **主动减仓（v0.118.0）**：每日判定 `持仓市值 > λ×组合总值 + 3% 容差` → T0 生成卖单、**T+1 开盘**对全部持仓按同比例部分卖出（整手取整、剩余不足一手整仓卖出），**不做个股选择**；
  - 已在整仓卖出队列（到期/止损）的股票跳过、整仓优先；
  - **停牌/跌停不进延迟订单队列**（会被放大成清仓），改由次日重判。
  - 减仓把**存量**暴露在 T+1 降到 λ 附近，买入缩放保证**增量**不买回。
  - **对称回补（P2-4）**：`backtest/exposure_replenish.py`——**新调仓计划生成日不干预并清零释放额**；
  - 两次调仓间按 `回补额 = min(可用现金, 未回补释放额, λ_t×组合总值 − 持仓市值)` 排队、T+1 开盘按**市值比例**加仓（不做个股选择），不可买入/未花完额度**退回**、次日重判；
  - **不重置买入日**；
  - **不得**用 `unfilled_slots` 当条件（会让回补永不生效）。
  - `--exposure-replenish` 仅在给出 `--exposure-table` 时生效。
  - **建仓折扣回补（A3 v2）**：λ<1 的预算折扣按实际成交额记入释放额（`成交额 × (1/λ − 1)`），开关 `--exposure-budget-discount-replenish`（**必须与 `--exposure-replenish` 同用**、双重校验），**默认关、逐位一致**；
  - **A/B 裁决（2026-09-25）：不采纳、关闭**（机制判据达成但 ΔMaxDD −1.14pp、ΔCAGR ≈ 0 ⇒ "λ 恢复 ≠ 风险解除"）。
  - **回撤侧总扫描结论（2026-09-19，`docs/reports/terminal_loss_drawdown_sweep_result.md`，工具 `scripts/analyze_drawdown_sweep.py` 口径同 R-004 §7/§8）**：回撤维度只在冻结表导出 + 同 λ 序列内成立；
  - 收益维度不可外推（滞留驱动）；
  - W/q_score 不稳健、容差 3%→6% 逐值相同；
  - C1 对称回补「生效但代价可见」（Δ收益 −5.41pp、ΔMaxDD 几乎不变）；
  - **2026-09-20 回补转正为默认臂 `e2online_r`**（R-007 §7，可一键切回）；
  - D1 止损对照不通过 ⇒ 政策层有增量；
  - 附登记：`policy_lambda` 台账的 `weight_sum/holdings` 是政策面板口径**非真实持仓**（持仓快照为权威），逐日状态类诊断须先做台账-快照双源对照。
  - **已知代价**：未回补时减仓现金最长拖累约一个调仓周期。
  - **不再开新臂、禁止消融位搜索**；
  - **R-004 已降级 `mitigated-frozen-table-only`**（见 P2-5 条目）。
- 暴露政策在线现算契约（terminal_loss P2-5，v0.127.4）：`λ_t` 由「折模型 + 当日持仓 + 当日截面」现算（`risk/terminal_loss/exposure_online.py`，**复用离线实现、禁止复制公式**）；
  - 系数表退化为可选缓存/导出，**改过任何影响持仓的配置必须重新导出、禁止复用旧表**。
  - 硬口径：① **引擎语义 S1** = λ 用**判定时点持仓**（与"买入预算 × 信号日 λ"一致；与离线收盘后口径**不逐位相等**，差异只登记不得声称等价）；
  - ② **同日单次评估**（provider 缓存首次结果）；
  - ③ **未成熟日仍在面板**（丢掉会让滚动窗口缺日/阈值不同），成熟后按 `valid` 过滤；
  - ④ `set_exposure_policy(provider)` 须实现 `multiplier_for(date, holdings)`（传其他对象直接 TypeError），**默认关闭逐位一致**；
  - ⑤ `--exposure-policy` 与 `--exposure-table` **互斥**（同时给出报错）；
  - ⑥ 表导出必须写 meta（策略口径+模型来源+指纹+生效起点），运行时打印来源、缺失告警。
  - **配置入口**：`scripts/batch/batch_walk_forward.ps1` 的 `$exposure_arm_list` + `$policy_model_root/$policy_arm_suffix`；
  - 命令行参数退化为单臂覆盖（给出任一暴露参数即忽略清单），`-NoExposure` = 一键基线臂，回补/容差无政策源直接报错。
  - **PS1 默认臂 = `e2online_r`**（E2-滚动250、λ=0.5、在线、**回补开**、不裁剪覆盖；R-007 §7 转正；注释保留可切回 `neutral`/`e2online` 对照臂）。
  - **适用范围**：WF OOS 回测（`v2/train/walk_forward/backtest.py`；旧 `ml/walk_forward/backtest.py` 生产未切换保留）+ **纸面**（`paper/exposure_policy.py`；判定日 λ 在 **T1 执行前**评估对齐 S1；减仓/回补指令**追加**到既有 T+1 指令文件；特征源 `cs_infer`；状态落 `data/paper/state/exposure_policy.json`（指纹/版本不符清空告警；数据类异常降级顺延）；配置 = `data/paper/config.yaml` 的 `exposure` 区块，默认 `null` 全关）；
  - **纸面 serving 模式（v0.127.12）**：`date > val_end` 即判定、折集 ES 窗外继续用最新可用折（`policy_fold` 可固定折）；
  - 预热面板 `<model_root>/paper_warmup/state.json`（面板为空才恢复；**折模型重训后必须重新生成**；面板按需延展、夹紧 `clean/daily`）；
  - 模式/pin 不入指纹、回测侧逐位不变；
  - `backtest_runtime.py` 工厂仍未接线。
  - **`--policy-coverage-start` = 只抑制动作、不抑制历史**（生效日前仍打分/入面板/累积阈值，λ 恒 1.0，抑制日计入 `pre_coverage_trigger_days`）。
  - **在线口径复核结论（2026-09-19）→ R-004 降级 `mitigated-frozen-table-only`**：冻结表 ΔMaxDD +1.02pp vs 在线 −0.15pp（5/446 日 λ 翻转改写路径）⇒ 政策层保留**可选能力（默认关）**、**不得以回撤改善为由启用**；
  - **ΔMaxDD 主判据只限同一 λ 序列内比较、不得跨实现互换**。
  - **P1.5 迁移前裁决（2026-10-01，方案 F8）：退役**——生效时点 = v2 切换日（迁移期默认臂不变）；
  - 迁移目标 = B0 neutral；
  - 裁决报告 `docs/reports/p15_policy_layer_adjudication_20261001.md`；
  - 台账 `H-P1.5-adjudication-conclusion-20261001` 含重开条件。
- 纸面配置清理与模板契约（v0.127.10/11）：`data/paper/config.yaml` 只保留纸面实际消费的键；
  - 已下线功能历史区块（holding_management / weakness_exit / equity_curve / market_regime / industry / signal_gate / time_stop_loss_* / stop_loss_trailing_*）由 `paper/storage/config.py::RETIRED_CONFIG_KEYS/PREFIXES`（`is_retired_config_field`）在**所有保存/生成路径**统一剔除并记日志；
  - **整块键（如 `signal_gate`）必须精确键登记**；
  - `SECTION_DEFAULT_EXTRAS` 对 `exposure` 系列缺键补默认（null/false 即关闭）；
  - `downside_penalty`/`downside_penalty_column`（A5）为正式 `signal_penalty` 区块（不得落 `extra:`）；
  - `exposure` 区块为暴露政策唯一入口；
  - `policy_fold`（null=自动最新可用折）/`policy_warmup_file`（null=约定 `<model_root>/paper_warmup/state.json`）为 v0.127.12 新键。
- 新增功能不持续累积大文件, 尽量保持新增功能对应新增文件, 确保核心架构不持续腐化.
- 持仓期动态退出契约（per-stock exit，v0.119.0~v0.122.0）：在**已选出的持仓域内**输出"退出优先级"，作为选股模型"1 次预测、等待 20 日"的动态补充；
  - 方案 `docs/plans/per_stock_exit/per_stock_exit_model_plan.md`。
  - 实现：`risk/per_stock_exit/{evaluate,labels,features,dataset,coverage_audit,train,model,artifacts}.py` + `scripts/ana/analyze_exit_selection_value.py` + `scripts/train_per_stock_exit_model.py`。
  - **硬口径**：前瞻收益一律 `fwd_k = open_adj(t+1+k)/open_adj(t+1)-1`（不得用 t 日价格）；
  - 标签在**同日持仓域**内减中位数+分档；
  - **四态互斥**（`window_shorter_than_k` > `immature` > `endpoint_missing` > `valid`，`剩余持有 <= k` 必须剔除）；
  - ρ 与选择增量均在当日持仓域内算；
  - 区间一律**交易日分块自举**。
  - **特征**：33 列冻结 manifest 剔除 1 列登记共线（`expected_vol_over_horizon`）→ 38 列；
  - 新增 6 列（`held_days`/`open_ret_since_entry`/`rel_ret_5`/`rel_ret_20`/`weight_in_book`/`rank_in_book`）由组装器**唯一产出**（上游重复提供报错）；
  - `sample_weight = 1/k` 只做**常量校验**（`XGBRanker.fit` 带 `qid` 时是**组权重**，禁止直传）；
  - `pct_*` 走完整母截面。
  - **训练**：`qid=trade_date` 组内排序（`rank:pairwise`）、正类 = **最差桶**（`worst_bucket_labels`）、`score` **越大越该先退出**（不得反用）；
  - 早停**只允许** `ValPooledAUCStopping`（`worst_auc`，未知取值报错；禁止交回 XGBoost 内置 ranking 评估），booster **物理裁剪到停点**；
  - 排序分数无概率语义 ⇒ **不接校准器**（`predict_proba` 直接报错）；
  - `--feature-set` 6 取值（`full`/`frozen_only`/`no_time`/`no_pnl`/`no_rel`/`no_book`）是**超参签名维度**；
  - 超参默认值唯一来源 `ExitTrainConfig`。
  - 产物 `data/models/per_stock_exit/`，`model_type=xgboost_per_stock_exit`（**不得**含 `classifier`），**任何模式都必须经 `ModelRegistry` 注册**（`--fixed-name` 只额外写别名）；
  - ES 逐行预测随模型落盘；
  - 签名隔离 `task=exit_rank`/`label=relk5`，禁止与 terminal_loss 产物并组比较。
  - **S3 终局（10 折季度 WF）：第一层判据 2/10（阈值 66.7%）→ 不通过**，符号跨折翻转（折间 ρ 均值 −0.0242）→ 按方案 §10 **终止**：不实施引擎接入与纸面链路，**禁止**用 `--feature-set` 消融位搜索替代判据；
  - 结论"**持仓域内不存在跨窗口稳定的个股退出排序信号**"（R-005）。
  - terminal_loss 分数在本域排序与收益**反向**，**不得**用于个股层面选择；
  - 日后仅当**新信息**（新数据源/新标签目标域）才允许重开且需重新预登记。
  - 批量/汇总：`scripts/batch/batch_exit_model_wf.ps1` + `scripts/summarize_exit_wf.py`（产物 `退出WF逐折.csv`/`退出WF分组判定.csv`）。
- 低波惩罚契约（A5 路由型下行风险惩罚，v0.127.8）：**排序后处理载体**（不改训练列集、不碰 colsample 稀释通道）——`score' = 分位(score) − λ×风险分位`，实现单处 `signals/downside_penalty.py`；
  - 风险方向白名单单处定义（`downside_vol_20` 越大越危险；`cvar_95_20` 越负越危险，取 sign 后统一为"越大越危险"）；
  - 分位缺失按截面中位 0.5 并计数；
  - **λ=0 严格 no-op（与基线逐位一致）**；
  - 缺列必报错；λ 冻结网格 {0, 0.25, 0.5}（CLI choices 强制）。
  - 母截面两处（**禁止混用结论**）：执行侧 = 当日候选域（`MLSignal.generate_ranked/generate`）；
  - OOS 评估明细侧 = 评估域（`split_training.evaluate_test_window`，与既有尺子同域）。
  - 开关：`--downside-penalty` / `--downside-penalty-column`（walk_forward + `paper_trade.py config`；`TradingConfig`/`signal_factory` 透传；Ensemble 子信号各自应用）；
  - λ>0 时返回分数为分位分数（消费方只依赖排序，语义变化已登记）。
  - 配套 `--skip-training-eval`（v0.127.8）：skip 模式补跑 OOS 评估（**不注册模型、不写训练台账**），供复用旧模型实验；
  - **B0' vs B0 忠实性**：skip-eval 与全量训练路径的逐日明细与链式净值必须逐位一致（实测 100% 同码 / 净值逐值同）。
  - **Phase 4 结论（2026-09-21，报告 `docs/reports/downside_penalty_wf_ab_result.md`）：不通过 ⇒ 不采纳**——主臂 dv025（λ=0.25）信号层 **Δ −43.43 bps（Top20，相对 −47.1%）**，三块长区间全负 [−72.5, −17.2]；
  - 净值层 ΔCAGR −5.62pp / ΔMaxDD +0.89pp（逐折 10/14）/ Δ夏普 −0.188 ⇒ 判据 1 止损；
  - **机制根因 = rank 空间相减在 λ=0.25 即强倾斜**（Top20 重叠仅 26.8%、换入 14.6 只/日）。
  - **开关保持默认关；不再开新臂、禁止消融位搜索**（不补 λ 档、不换列、不改分位口径）；
  - 日后仅当**新参数化/新载体**才允许重开且需重新预登记。
- 准入判据反转契约（v2，v0.200.1）：新袖子/新信号入口门槛 = **独立存活**三件套——
  - ① 独立夏普区间（判据须经 P5a-1 自洽性标定：A vs A 换种子判"不可区分"、A vs A+12pp 平移判"可检出"（F7 起，平移档与 MDE 定稿 12pp 对齐），基准袖过不了的判据不得用于裁决）；
  - ② 与存量袖子低相关——三口径（全样本/调仓频收益/崩盘段条件相关）+ **区间上界 <0.3**（点估计噪声 ±0.07~0.10，0.2 与 0.4 统计上不可区分）；
  - ③ 有明确容量。
  - **不再问"对主模型有没有增量 IC"**（四轮家族全败已证"列入口"堵死）。
  - **多重比较控制**：进入裁决的假设必须在假设台账登记**候选池分母 + α 预算**（每次检验消耗 α/pool，Bonferroni 口径；超预算候选只作探索性登记、不得进裁决）；
  - 家族终结后重开必须引用新信息并 supersedes 旧条目。
  - **v2 契约区**（`docs/contracts/`，**P0 已于 2026-10-01 逐份确认通过、正式生效**）：架构方案 F6（`v2_architecture_plan.md`，= v1.12，含 P5a-1 R-09 合成臂构造修正；
  - 原名 `*_frozen.md` 已随单文件制更名，**方案持续演进、F 系列 append-only 登记**，"冻结版"仅指裁决依据版本）+ **F7 已生效**（= v1.13：§5 一次性修订窗口执行——主判据功效适用域 / MDE 袖内净值 12pp 定稿 / 准入判据
  - ①档位 2pp→12pp，两轮评审收口）+ **F8 已生效**（= v1.14，P1.5 裁决执行登记：e2online_r 退役、迁移目标 B0，两轮评审收口）/ 协议 F7（F6 = v0.7 内容零变更载体合并；
  - F7 = P1 R3-10 勘误：manifest_version 语义 = schema 版本、内容身份由新增 manifest_fingerprint 承载，2026-10-06 登记即生效；§11 对照表 22/22）/ runs 产物契约 / events-state schema / 假设台账 schema / 净额化冻结 / 基线冻结（B0/B1）；
  - **方案与协议自 F6（2026-10-01）起实行单文件制**——契约文件本身即唯一载体，原 `docs/plans/` 双轨工作稿已退役（历史版本备份于 `docs/plans/v2/backup/`）；
  - 修订流程 = 直接在契约文件修订 → 头部版本表登记草案行 → 评审通过改「生效」并 commit（**生效才 commit**，git 历史只保留生效版本；裁决引用「F 版本号 + commit」），禁止恢复双轨工作稿；
  - 术语库唯一数据源 `docs/glossary/terms.yaml`（新术语首次引入必须同步登记五件）；
  - 复杂度 hook = `scripts/check/check_complexity.py`（棘轮基线 `scripts/check/complexity_baseline.json`，只缩不扩、新增硬超限即失败）。
  - **P5a-1 交付物（v0.203.x）**：runs 读入桥 `v2/evidence/runs_loader.py`（契约 §9 八条不变量全量硬校验）/ 一次性转换器 `runs_convert.py`（列集对齐 + 转换报告落盘 + lot_id/daily 标注性重建）/ 信号层尺子 `signal_ruler.py`（Top-K 配对差分 + 分块自举；点估计判据口径沿历史四轮）/ 指纹键唯一承载 `fingerprint_keys.py` + 契约列集唯一来源 `runs_schema.py`；
  - A3 验收 `scripts/v2_p5a1/verify_runs_recalc.py`（3 历史批转换-读入-重算与报告逐项一致）。
  - **P5a-2 交付物（v0.203.5）**：台账历史回填 10 族 20 条（台账 25 条；R-005 欠账注明）/ 入场点敏感度报告（`scripts/v2_p5a2/run_entry_sensitivity.py` + `docs/reports/p5a2_entry_sensitivity_20261002.md`，实测宽度 IQR 4.6~5.2pp < MDE 12pp ⇒ 爬坡立项门素材倾向不立项）/ 标定脚本 `--out-name`+`--sections`+`--purpose`（F7 待办偿还，分节产物可原位产出）；
  - 方案 F9（P5a-2 执行登记，已生效 2026-10-02，两轮评审收口）。
  - **P2a 前置对账（v0.204.3，F10）**：「在用全域」可验证机制执行完毕（两条主链路 import 闭包静态 196 + factor_registry 动态加载 4 = 在用 200 模块，守恒 249 = 200 + 49；钉钉链路 163 ⊂ 主链路核对通过；清零判定通过 ⇒ **P2a 可开工**）；
  - **PositionRiskModel 裁决不迁移**（2026-10-06 用户裁决：无主链路消费方——唯一引用 = 离线训练脚本 `scripts/train_position_risk_model.py`，推理/OOS/纸面无 `models/risk` 加载点；本体随 §4.7 退役评审处置、评审前视为在用但无消费方禁止新增投入）；
  - **保留/退役链切分（F10R-3）**：`risk/precompute` 的 **22 个基础风险因子**链（本体 `factors/risk`）仍在生产、随 store 迁移；
  - `pct_*` 截面百分位派生（`position_risk.py::_ensure_pct_columns` + 训练侧 `_add_pct_features`）与无引用孤儿 `factors/risk/position_features.py` 属模型专用能力、随本体不迁移。
  - **sidecar_schema（F10R-2）**非政策专用——持仓快照 / WF 报告 / 政策链三方共享，快照列名与中文表头迁 v2 公共表结构模块唯一来源、政策专用键随 F8 退役。
  - **可复核底稿（F10R-4）**：`scripts/check/check_inuse_closure.py`（守恒退出码 + JSON 输出）+ 测试 `tests/test_check_inuse_closure.py`（真实仓棘轮 196/200/49，P2a 迁移后显式更新基线）+ 底稿 `tests/fixtures/inuse_closure_baseline_20261006.json`（进版本控制、测试逐集合比对）；
  - 首轮评审 R1~R4 处置见报告 §9；
  - 证据 `docs/reports/v2_p2a_inuse_audit_20261006.md`。
  - **P2a 内核搬运收口（v0.205.0，F11 后首个阶段闸门）**：旧回测内核纯搬运落位 `v2/core/{decision,accounting,execution,signal}` + `v2/hosts/backtest`（组装体 `core/execution/engine.py` 7 mixin 原序组合）+ `v2/common/rules` 共享纯函数 + 协议层 12 协议；
  - 退役摘除 = 3 个 exposure mixin + downside_penalty 挂载（λ>0 fail-fast，退役符号扫描 0 残留）；
  - §4.4 提取式拆分 15 处（新路径硬超限 0、基线键零新增）；
  - **B0 重放八道门全 PASS**（成交 3,214 行 9 列逐位一致、链式净值 1,714 行 max|Δ|=0.0、指纹 95 键 × 14 折、归因预算消耗 0；批次 `data/runs/p2a_b0replay_20261008_144307_d79f3f`）；
  - runs 契约正式出口 `hosts/backtest/runs_writer.py` + 验收工具 `scripts/v2_p2a/`；
  - **生产链路未切换**（v2 内核经 P2b/P3/P4 推进接入）；
  - 执行登记 = 实施规划 `docs/plans/v2/p2a_implementation_plan_20261006.md` §9~§16（本地），MVP 总账 v6（P2a 收口时点）余量 = 编码 24~27 单元 / 机器 9~10.5h。
  - **P2b 单袖合并器收口（v0.206.0，F12/F9 后阶段闸门）**：`core/decision/portfolio_merger.py` 交付 A1 单袖目标直通 + S6 单袖指令透传，混合袖 fail-fast；
  - hosts 只读适配器 + core 内部过渡端口接入归一化之后、批次限权之前，`BacktestEngine.merge_port=None` 类级默认关闭，`calculate_nav` 归账本层唯一派生；
  - `scripts/v2_p2b/` 提供双臂重放、冻结输入/实际工作树核验与三条比较边。
  - **14 折终验三边全 PASS**（关闭 vs P2a runs 精确 / 关闭 vs 旧 B0 raw / 开启 vs 关闭全产物精确），批次 `p2b_t5_{closed,enabled}_20261017_203508`；
  - 关闭真实 merge 计数全 0，开启逐折 12/13 交替、总计 175；
  - 全量 pytest 2863 绿，差异归因消耗 0。
  - **生产链路仍未切换**；
  - 多袖净额化/虚拟账本/三恒等式/订单级真实接线归 P6.5，纸面同源与过渡件删除归 P4。
  - 执行登记 = 实施规划 `docs/plans/v2/p2b_implementation_plan_20261016.md` §12~§17（本地），MVP 总账 v8（P3 前 T0.5 已生效）余量 = 编码 24~27 单元 / 机器 8.15~9.65h。
  - **P3 前工程义务收口（v0.207.0，F13 后首个阶段闸门）**：日更双通路（冻结段 label_filtered ≤20260702 / 日更段 structural ≥20260703，结构性初建一律 forming）+ 标签专用刷新（E20=idx(T)+21 精确端点、forming→sealed 唯一路径、意图/完成恰一次 append-only 审计、分级恢复）落地；
  - P1 §7.4 六项闭环——store 无行为变化拆分（write_lock/manifest_wal，`PanelDataStore` 公共签名 25 项不变）、归因登记单源 reconcile_rules、ti 前置回溯、manifest `.bak` 原子备份与 dry-run 显式恢复、字节指纹 fail-closed 契约反例、一次性脚本退役；
  - 行域迁移 13,802 个登记仅元数据、parquet 零改动、repairs 707 条逐项保留。
  - 真实验收 B/C/D 分次授权全过：真实日更 20260703/20260731 forming + Q6 键集精确相等锚；
  - 历史影子 20 日 forming→sealed 与 P1 原 sealed raw+neu 60 表逐值精确一致（8.83s ≤ 60s，build_features_data=0，幂等与六场景故障门全过）；
  - ti 块头分层判据（§19.9 用户批准判据级修订）；
  - strict/attrib 小窗口对账 PASS、全历史读性能双口径 ≤×1.5；
  - 生产追加 21 日全 forming（panel 3,248→3,416、labels 各 3,518→3,539，冻结段与 cs_train/cs_infer 零写入）。
  - 停止规则 #7 → §19.9 闭环（T4 机器授权口径经用户裁决放宽至 8h）。
  - **生产链路仍未切换**——现役训练/回测/纸面仍走 cs_train/cs_infer 与旧内核；
  - v2 panel/labels 供 P3 只读消费，P3 开工硬门与训练适配契约见实施规划 §6。
  - 执行登记 = 实施规划 `docs/plans/v2/p3_pre_label_refresh_store_t0_plan_20261017.md` §14~§20（本地），MVP 总账 v10（P3 前收口）余量 = 编码 24~27 单元 / 机器 4.9~6.4h。
- 分阶段提交契约（v2 F13，2026-10-18 用户裁决）：后续阶段默认采用 **T0.5 治理文档独立生效提交 + T1~T5 实现代码一次收口提交**；
  - 逐 task 闭合不等于逐 task 提交。
  - P2a 全阶段单次提交仅属当时用户明确批准的阶段例外，后续其他拆分方式须先获用户批准并登记内容身份与引用方式；
  - 提交后在本地执行登记补记 SHA 与工作树状态，不为文档自指 SHA 另造提交。
  - P3 前阶段 T1~T5 实现将以一次收口提交承载（提交身份在提交后补记于本地实施规划 §20，本文不预写 SHA）。
  - 权威条文 = `docs/contracts/v2_architecture_plan.md` §4.11。
- 检视意见文档契约（2026-10-01；**2026-10-08 扩展**）：所有检视 / 评审意见类文档（对方案、契约、代码、实验结果的审阅记录）统一归入 `docs/review/` 下的**阶段 / 主题子目录**（v2 按阶段：`v2_p0/`、`v2_p1/`、`v2_p15/`、`v2_p2a/`、`v2_p5a1/`、`v2_p5a2/` …；非 v2 主题按 `<主题>/`；新阶段随首份评审建目录），**`docs/review/` 根下禁止直接放文件**，禁止散落仓库根或业务目录；
  - **文件名必须包含「评审对象 + 评审专家名（或专家独有 ID）」**（建议 `<评审对象>_<动作/轮次>_<评审专家>_<YYYYMMDD>.md`，示例 `v2_p2a_task5_recheck3_reviewer2_20261008.md`），避免不同专家的评审输出重名。
  - **评审独立性**：评审专家评审时**不得阅读其他评审专家的意见**（含同批次、同对象的他评文档），必须独立思考、独立形成意见。
  - **意见处置（作者侧）**：评审意见**不必然正确**——作者必须**逐条**分析后决定是否接纳，**不接纳（或部分不接纳）必须给出详细明确的原因说明**（含证据 / 事实依据），禁止默认全盘接受或默默忽略。
  - review 文档为 append-only 记录（修订 = 追加新条目或新文件；**唯一例外 = 文件 / 目录迁移时的路径字符同步修订**，不改意见内容与结论）；
  - 处理情况以被审文档为准，不回写 review 文档。
  - **评审发起权（2026-10-20 用户裁决）**：所有独立评审（各阶段 task 评审、复核、收口评审及任何其他独立评审）一律由用户发起，评审时机、对象与专家配置均由用户决定；
  - **AI 代理禁止自行发起或召集独立评审**——实现方完成实现与自验后，只能向用户报告「可评审状态」并等待用户发起；
  - 评审发起后 AI 按指示提供被审材料、逐条甄别处置意见并登记。
  - **除非用户特别指明**（2026-11-06 增补）：用户在当轮任务提示词中明确要求"由实现方启动评审"时，该指令即构成当轮授权——实现方可在自验后自行召集两位独立评审专家并按需分配互不重叠的评审侧重，但**必须**在处置文档首段登记「用户授权来源 + 日期 + 原话摘要」，且专家独立性、append-only、逐条甄别登记等其余条款一律不变；
  - 该授权**仅对当轮任务有效**，不改变本条默认口径，后续任务仍须重新请示。
  - **复审召集权（2026-11-09 用户裁决，硬契约）**：由用户**手工召集**的评审（含用户自行邀请的外部专家，如 `docs/review/v2_p65/p65_t1_code_review_codex_20261109.md`），其**复审同样只能由用户召集**——AI 完成修复与自验后只报告「可复审状态」，**禁止自行召集任何复审**（含重新召集此前的两位专家），也不得用"另找专家复核"替代用户召集；
  - 作者侧只做逐条甄别、修复、登记处置与证据准备。
  - **P7 T5 例外（2026-11-13 用户授权）**：该 task 的任务书 `docs/plans/v2/p7_t5_prompt_20261113.md` 明确要求「由执行代理启动 2 位独立评审专家并完成评审-整改-复核闭环（不设固定轮次、最多 5 轮、整改期不跑全量 pytest）」，故 **T5 的评审与复审均按该任务书由实现方召集**，首份处置文档须登记授权来源与原话摘要；
  - **该授权仅对 T5 有效**，不改变本条的默认口径。
- P3 T5 验收契约（v0.208.0）：三臂 = 臂
  - ① legacy×cs_train / 臂
  - ② v2×cs_train / 臂
  - ③ v2×panel；
  - **G-code** = 逐折指纹逐位 + 成交逐笔 + 链式净值 1e-6 + top-k 辅证；
  - **G-data** = 臂
  - ③ vs B0'（ΔCAGR ±8pp 严格大于、ΔSharpe 记录、ΔMaxDD 零容忍 + 归因出口）；
  - **F11 归因闭合** = a 节差异 100% 词表分类且无拒绝项 + 输出级一致性（零输入⇒零输出、逐折对应）；
  - **回归边** = 冻结旧模型 + P2b `legacy_bypass` 复跑 vs `p2b_t5_closed_20261017_203508` 成对精确。
  - **闭市排除日**窄口径（北向 `north_net_buy` 全空，本次 6 日）两侧集合必须完全一致，其余拒绝/缺日仍 FAIL，闭市判定读取绑定跑前身份（读取门：单次读取→校验该字节→解析同一缓冲，缺失候选被读取/快照外实读/读时替换即拒，台账=实际解析字节）。
  - F11 结构白名单复用 `CYQ5_COLUMNS`/`CYQ5_LAST_DAY`/`SCHEMA_EVOLUTION_END`；
  - D-11 伴随稀疏单点仅 strict 分类器 fallback 放行且仅限归因门第六类（词表无类）缺口，归因门明确类越界（D-14 专项三上限/D-04 登记窗）保留否决效力不得兜底（R2-T5AE-R1-01，F16 草案），不放开密集/窗外/超幅。
  - 三臂证据根 `data/frozen_reference/v2_p3/`；
  - **生产链路仍未切换**（v2 panel/labels 供 P4 消费）。
- 纸面账户重建契约（v0.211.85）：`paper_trade.py adjust reset-t0` 在 v2 下 = **清空账户、恢复初始状态**（与 legacy 语义一致）——删除权威 `engine_state.bin` 与全部派生产物（`state/`、`trades/`、`nav/`、`runs/`、`pending_buys/`、`pending_sells/`、`instructions/`），**保留 `config.yaml` 与写锁文件 `.write.lock`**，使下一次 `run --trade-date <day>` 的日期成为新 T0 起点；
  - 远端只读模式拒绝执行。
  - 重建后账户从 `initial_capital` 现金与空持仓开始，`get_authority_last_date()` 回到 `None`。
  - `state_service.reset_v2_t0` 保留为内部工具（只清未执行信号/延迟队列、不动权威日期），不再由 CLI 暴露。
- P4 T2 纸面宿主恢复与就绪门契约（v0.208.6，2026-10-28 复审处置）：`PaperStateStore` 同一实例仅持锁线程可重入，其他线程/进程 fail-fast，活跃文件锁心跳防 stale 误抢占；
  - 权威快照顶层 `paper_generation` 持久化原 run_kind/date，同日或次日首次恢复均须先补齐旧代发布标记。
  - 已发布完整 trades/NAV 行不得因成本或 initial_capital 配置变化回溯改写，仅缺失/身份不符时补建并告警。
  - freshness 缺省策略与 MLSignal 同为 `state_keep_event_decay`，cs_infer 回退值必须按 ts_code 合入最终输入，集成按子模型实际策略/列集求并集；
  - derived 必须同时具有族声明、完整列名生产者与最终有效产出，禁止族名/前缀声明即来源。
  - 协议 `PaperHost.run_t1` 现行版 = F12（引擎真实行情记账为权威，fills 仅提交前核对）。
- P4 生产切换契约（v0.208.36，切换执行 2026-10-31）：**纸面生产默认链路 = v2**（`data/paper/config.yaml` 的 `extra.engine: v2`，经 `v2/hosts/paper/config_adapter.py::resolve_engine` 解析；键缺失缺省仍 legacy = 隔离/回滚形态）。
  - 切换入口唯一 = `scripts/paper_trade.py config --engine v2 --switch-evidence <收口证据目录> --authorize-production-switch`，由 `v2/hosts/paper/entrypoints.py::assert_production_switch_allowed` 校验门 1/5/6/7/8 全过 + 当时显式用户授权；
  - 账户权威 = `state/engine_state.bin`（sha256 留档），旧布局文件为投影。
  - 回滚只认 D11 三步程序（翻键 → 恢复 exposure 块/校验模型根与预热 → 迁移工具双向校验）+ `state/rollback_manifest.json`，**禁止陈旧账户直连**。
  - **F24-A2（2026-11-08）起观察期概念取消**：原「观察期 ≥4 自然周且 ≥一个大版本」与真实日历 SLA（连续 10 交易日准点 100%）判据**删除**，M1 出口改历史等效证据（`SLA_SIM` 10 日回放 + 门 7 故障注入 + 隔离根跨状态回滚演练）+ 上线后监控义务；
  - 旧链保活期内 `terminal_risk` 模型根与 `paper_warmup` 预热文件仍不得清理，`data/paper_backup_pre_v2_20261031` 与 `data/paper_legacy_pre_switch_20261031` 不得删除（删除须用户裁决）；
  - **禁止宣称「真实日历验证通过」或「生产运行已验证」**。
  - 证据口径：切换事实以 `data/frozen_reference/v2_p4/t5_release_final_20261031/switch_result.json` + `t5_closure_status.json` 为准，`closeout_status.json` 的 `user_switch_authorized` / `final_commit_completed` 为 false 系缺 `authorization.json` / `commit_status.json`（待补，不得据此断言未授权/未提交）。
- 纸面估值口径契约（v0.209.9，2026-11-05；修 P4 迁移把最新截面价格写成历史业务日净值的缺陷）：`engine_state.bin` 的 `portfolio_values` = **逐业务日收盘估值**的历史序列（NAV 曲线源，`_last_rebalance_nav` / 买入预算基数也读它），其末日行必须与 `nav.parquet` **同业务日行**同值（cash / position_value / total_value，容差 1e-6）；
  - 「某一行情日的当前市值」只能走只读旁路 `state/valuation_preview.json`（`build_valuation_preview`，显式带 `market_date` + `authority_last_date`），**禁止**写进 `portfolio_values` 或 `nav.parquet`。
  - **迁移估值三来源按优先级收敛且全部绑定账户最后处理日**：
  - ① 旧 `nav.parquet` 同日行逐位沿用（已发布历史事实，**不重估**，现金不符即 fail-fast）→
  - ② 显式冻结输入（`market_date` 必须 = 业务日，否则报错）→
  - ③ 按**业务日** clean 截面复算（分区缺失 fail-fast，**禁止回退最新截面**）；
  - 已存在日期的行一律不覆盖，只在无同日行时追加。
  - 持仓有效性（tradable/is_st/停牌）仍按最新截面采集，与估值时点解耦。
  - `PaperStateStore.check_consistency` **第三腿** = `nav.parquet` 末行 ↔ 权威同日行比对：同日行缺失 ⇒ fail-fast；
  - 数值不一致 ⇒ warning + 返回 `"nav_divergence"`（**只暴露不修复**——两侧都可能承载已发布事实，静默改写任一侧都会伪造历史），须先出授权修正程序（前后 diff + 当日收盘复算证据）再推进日跑。
  - 故障实例：2026-10-31 迁移把 `20261029` 收盘价写成 `20260603` 净值行，两载体差 98,754.00（现金/持仓一致，纯估值时点错位，全持仓同期 −16.45%）。
  - **历史行修正程序**（唯一入口 `scripts/v2_p4/t5_nav_row_repair.py`，默认 dry-run）：只改权威末日行 `portfolio_value`/`capital`/`market_value`，日期/持仓/现金/账本/`nav.parquet` 全不动；
  - 落盘前须过三重独立校验（业务日 `clean/daily` 逐股复算 + `nav.parquet` 同日行交叉 1e-6 + 操作者显式期望值一致），原字节备份 `<证据目录>/engine_state.before.bin` 可整字节回滚，落盘用整日写锁 + sha256 比较交换，事后自动跑 `check_consistency` 与第三腿。
  - **禁止**绕过该工具直接改 `engine_state.bin` 数值（会失去备份与三重校验）。
  - `20260603` 行已于 2026-11-05 按此程序修正（证据 `data/frozen_reference/v2_p4/t5_nav_row_repair_20261105/`）。
- **P6 T1 已收口（v0.209.22，2026-11-06）**：独立评审与整改链条全部闭合——2026-11-05 六轮 44 条 +
  2026-11-06 复审 9 条（4 P1 + 5 P2）+ 复审 1 的 4 项残留，累计 **53 条全部处置**；复审 2 判通过、
  0 新增业务缺陷。收口验证：定向 **141 passed**、全量 **5269 passed / 0 failed**、复杂度双口径
  `exit=0`、`flake8` 全清、生产根零写；证据 `data/reports/p6/validations/research/p6_t1_closure_20261106/`。
  **T1 交付面冻结**：`src/lazybull/v2/reporting/**` 的投影/审计/封存语义不再接受功能性改动，
  需要变更须重新走独立评审；T2~T4 只能**消费**（按下方 T1 契约传参），不得就地改判据。
- P6 T1 复审整改契约（v0.209.21 增补；**链完整性与目录证据两处硬口径以本条为准**）：
  ① **链校验必须完整**——每族声明原生必需链键（T4/T5 报告与判定表：`manifest_sha256`/
  `calibrator_sha256`/`thresholds_sha256`/`holdout_sha256`/`power_sha256`；T6 判定表另含
  `rehearsal_report.json_sha256` 与 `rehearsal_report.md_sha256`），**空链/缺必需键/无载体的幽灵键
  一律 fail**；`calibrator_sha256` 的载体是 `manifest.files.calibrator.sha256`；被链引用的非 JSON
  产物（`report.md`）纳入存在性门；缺文件按区返回 invalid（**禁止抛裸异常**）；② **“新目录”判据
  必须有目录集合证据**——`snapshot_tree` 返回 `FileTree`（dict + `dirs`），绑定前缀在扫描前
  **已存在（含空目录）**即 fail；`new_prefixes` 非空而缺目录证据直接 `ValueError`（禁止默认
  “不存在”）；③ **完整代门禁覆盖指令区**——record `invalid` 时指令区 `invalid` + `gate_reason_code`，
  不得给出 `authority_verified`；④ **成交日期不可解析即坏行**——日期过滤前必须显式判定，
  不得当作“非当前日历史行”。
- P6 T1 复审整改契约（v0.209.20，2026-11-06；reviewer2 复审 4×P1 + 5×P2，**本条覆盖下方 T1 契约中
  ⑩⑫ 的旧表述，并新增 4 条**）：① **P5b bundle 必须按上游原生协议读**——三族一律用各族
  `artifacts.load_artifact(..., sealed=True, schema=<原生常量>)`，`hash_chain` 的键是**语义名**
  （`manifest_sha256`/`calibrator_sha256`/`thresholds_sha256`/`<文件名>_sha256`）而非文件名白名单，
  `manifest_sha256` 在报告里位于 `identity.manifest_sha256`、在判定表里位于 `hash_chain.manifest_sha256`，
  `evidence` 块只在 manifest；**禁止自造字段**（如 `artifact_sha256` 表）、禁止为满足 P6 改写 P5b 冻结字节；
  正向依据必须是上游管线真实产出的合成 bundle，自造 JSON 只能作负例；② **完整代门禁必须传给依赖区**——
  record `invalid`（缺 marker / 只缺一项 / 坏 JSON）⇒ 账户/成交/配置一并 `invalid`（`gate_reason_code`），
  切换前形态 ⇒ 依赖区 `degraded`（值可展示但不认证）；只有 `recovered_generation_count_missing`
  （代身份已由权威证明）不拦；③ **写审计必须显式给唯一输出根**（`output_root` 必填），其他根的任何变化
  一律 `foreign_root_paths` fail（丢弃 root_id 会让输入根写入借同名相对路径洗白）；④ **“新目录”判据看目录<br>是否存在**——绑定前缀在 `before` 已有任何文件（含未改动）即 fail，禁止“保留旧文件再追加”；⑤ **运行期
  违规必须使审计失败**（`runtime_violations` 非空即 fail，前后字节全等不能改判成功）；⑥ **权威成交不得静默
  丢弃**——非对象/日期不可判定/七元组投影失败的行必须使成交区 `invalid` 并保留 `broken_rows`，且计入
  “当前日有成交”；⑦ **数值必须先验有限**——账户逐字段与 NAV 三原值比较前做 `isfinite`，NaN/±Inf 一律
  `authority_mismatch`（`abs(nan-x)>tol` 恒 False 会放行）；⑧ **缺失输入也要登记身份**——请求时不存在
  的路径进 `snapshot.missing`，读取后出现即 `unstable_snapshot`；⑨ **质量摘要唯一性按行数判**——同值重复
  也是重复（`multiple_quality_value`），`partition_count` 的冲突状态不得被解析结果覆盖。
- P6 报告系统 T1 契约（v0.209.19，2026-11-05；六轮独立评审闭环：reviewer1 24 条 + reviewer2 22 条意见
  - 全部闭合，累计 41 全采纳 + 3 部分采纳，详见 `docs/review/v2_p6/p6_t1_implementation_*_20261105.md`）：T1 交付**只读稳定快照 + 权威内容核对 + 驾驶舱 projection + 自封存 manifest + 精确写审计器**，不实现 HTML/CSV/指标。
  - 硬口径：① **受信根**——只接受本地目录，目录只检 symlink/junction/reparse 与解析后逃逸（**禁止用目录 `st_nlink`**，POSIX 正常目录随子目录数增长），文件拒绝 `st_nlink>1` 硬链接，UNC/SMB 一律拒，不满足即 fail-closed 且**不得反序列化不受信 blob**；
  - ② **单读字节私有快照**——每个输入只从原路径读一次字节 → 立即写 `.staging/<attempt>/snapshot/<root_id>/<relative>` 并以**副本字节**算 SHA-256，后续解析/loader/复算只读副本；
  - 全部读取后对原路径集、逐文件字节与目录枚举集重算身份，任一变化即**丢弃 staging** 并换新 attempt 重试，最多重试 2 次，仍漂移 `invalid/unstable_snapshot` 非零退出；
  - 孤儿 staging 永不发布/索引；
  - ③ **权威内容门（零修复）**——账户 = `build_account_projection` 与 `account.json` 逐字段全等（金额容差 1e-9，含**多余顶层键**即 mismatch；权威持仓形态非法必须落 `invalid/missing_precondition` 而**不得抛宿主异常**）；
  - NAV 三原值 `total_value=portfolio_value / cash=capital / position_value=market_value`（容差 1e-6）；
  - **跳空语义**：`nav` 只在有成交日追加行 ⇒ 权威有业务日而 nav 无行是**合法跳空**（不判断线、不记 `broken_links`），`broken_links` 只表示“两侧都有行但数值不一致”，`nav` 有行而权威无该业务日属**两载体业务日集合冲突** ⇒ `invalid/authority_mismatch`（反向差集，禁止静默处置）；
  - 当前日不匹配或当前日有成交缺同日行即 invalid 且**年化不得回退到较早历史点**（“最新行早于账户日”是合法 `stale`）；
  - 当前日成交按七元组 `(trade_date,ts_code,action,shares,price,amount,reason)` **排序多重集**核对（保留重复次数，禁止去重为 set 或只比行数），且**权威记录是引擎形态**（`date/stock/action/price/shares/amount/cost`，卖出另有 `sell_type/sell_reason`）——必须先经报告包内只读镜像 `authority.project_authority_trade_record` 投影（与宿主 `PaperHost._project_trade_row`/`_trade_reason` 逐字段一致，parity 测试守卫），**禁止**直接按 11 列投影列名读权威记录；
  - ④ **代形态**——`run_kind` 必须等于权威相位、`engine` 若存在必须为 v2；
  - **同时缺**两者才允许账户 `degraded/run_record_pre_switch_shape`（指令区固定 `not_available/run_record_pre_switch_shape`，不以当日已执行指令推断未来），**只缺其一**即 `invalid/authority_mismatch`（不得补写）；
  - ⑤ **恢复代缺计数**——不当 0 也不单独判坏：可由文件/权威核对 → `degraded/recovered_generation_count_missing`，权威空成交支持零成交 → `empty_valid`，否则 `not_available/recovery_counts_missing`，**禁止从 note 猜计数**；
  - ⑥ **未来指令**——只看 `E>D` 且全部行 `source_date==D` 的文件，多历史+一个未来合法，多未来 `invalid/instruction_future_ambiguous`，`N=0` 且无未来文件才 `empty_valid`；
  - ⑦ **配置/年化**——`account_start_date` 冲突检测必须在**展平前**用原始 config 完成（`extra` 与顶层，YAML 块顺序无关），相同取该值、不同 `account_start_date_conflict`，展平只喂既有 `load_paper_config`，年化只调 `calculate_annualized_return` 且初资/总值非正、起始日晚于 NAV 日一律 invalid（不得静默返回 0）；
  - ⑧ **实跑模型**——当前 v2 代无该字段 ⇒ 固定 `not_available/no_persisted_actual_model`（禁止 legacy/config 回填），latest null ⇒ `no_readonly_resolution`，报告包**禁止** import ModelRegistry/Storage/交易日历（AST 守卫）；
  - ⑨ **chain 有限性门**——调用 `calculate_chain_metrics` **之前**逐行验证日期可解析、NAV 有限且 >0、折内日期严格递增，任一坏行整臂 `invalid/nonfinite_chain_nav`（该函数会静默丢 NaN 行，禁止让其过滤后出指标），合法须 `rows_used=N` 且 `trading_days=N−S`；
  - ⑩ **P5b bundle**——三族按声明字段路径只读 `read_json + verify_seal`，另算文件字节 `source_sha256`（与 `record_sha256` 不得互换），`evidence_class=calibration_only` 且 `not_forward_evidence=true`，缺文件/缺字段/seal/链/逃逸一律 fail-closed，campaign 身份 = 目录名 + manifest 字节哈希且**禁止硬编码真实 campaign 名或 target_pp**；
  - **双向绑定**：
  - ① `hash_chain` 键集必须**恰为**该文档声明要绑的上游文件集合（空链/幽灵键/多键/少键均 `bundle_chain_broken`），
  - ② 每个非 manifest 文件必须有 `manifest_sha256` 且等于 manifest 字节 SHA，
  - ③ manifest 必须带 `artifact_sha256` 表**恰好覆盖**全部辅助文件，摘要 = 该文档 canonical JSON 哈希**剔除** `record_sha256`/`manifest_sha256`/`hash_chain`（打断循环依赖），故“改数值 + 重封存 + 保留链”仍 `invalid`；
  - bundle 目录须解析在 `scope_base` 下且非重解析点；
  - ⑪ **manifest**——`record_sha256` 对移除自身后全字段 canonical JSON 计算（不与文件 SHA 混称），链序 = 输入 SHA → `input_manifest_sha256` → projection → outputs → 自 seal，verify **先验 schema+seal**（篡改 degradations 同样失败）再校验必需字段/`report_id` 形态/**输入输出哈希形态与输入路径去重**，`generated_at` 为显式输入；
  - `recompute_chain` 的 `inputs`/`projection` **必填**且 `outputs` 与登记**双向**比对（未登记产出即 `output_sha_mismatch`），禁止以“部分环一致”冒充全链一致；
  - ⑫ **精确写审计**——按命令白名单判定“白名单外全等 ∧ 白名单内恰为本命令允许集合”，`expected_paths` **必填**（缺参即 TypeError，禁止默认单向判定），`logs/`、`temp/`、`__pycache__/`、`.pytest_cache/` **禁作兜底写例外**（段比较大小写/尾点/空白归一）；
  - `bindings` 把 `<占位符>` 按本次字面量绑定——**任一带占位符的白名单模式未绑定即 `ValueError`**（`generate` 须绑 `attempt/evidence_class/kind/report_id`；`measure`/`real_golden` 须绑 `evidence_class/validation_id`；`reproduce` 须绑 `new_id`），并由绑定字面量**自动推导**“必须新建”的目录前缀，本次目录内 `before` 已有键被改/删一律 fail（“**新**目录”硬判据，不得以“默认为空”静默关闭）；
  - 受审树内出现重解析点（symlink/junction）即 fail；
  - 运行期 `ReadonlyGuard` 用 **CPython 审计事件钩子**（`open`/`os.open`/`os.link`/`os.utime`/`os.truncate`/`os.remove`/`os.rename`/`shutil.*`/`subprocess.Popen`）拦截，**不得**以逐属性 patch 冒充完整拦截；
  - 判定性结论只来自 `audit_command` 的前后全树哈希，“guard 无违规”不得单独作为零写证据；
  - 审计落 `readonly_audit.json`。
  - **不可用态口径**：权威不可读时 projection 保证**区键集 + 结构子键集**恒定（`config.model`/`config.annualization`、`nav.annualization_allowed/nav_date_status/rows/verified_rows/broken_links/nav_only_days` 均为中性值），但**不伪造明细与计数**（`config.account_start_date`、`trades.*_rows`、`instructions.*_files`、`account.account` 等可能缺席）——渲染侧必须防御读取，禁止把“字段缺席”当 0 或空字符串；
  - 同时**中性空列表（如 `nav.rows=[]`）表示“未读取”而非“确实没有行/没有成交”**，判断“零成交”只看 `empty_valid` 状态词，不看列表长度。
  - `bindings` 取值必须是**字面量**（`^[A-Za-z0-9_.\-]+$` 且不得以点开头/结尾，含 `*`/`?`/分隔符/点段即 `ValueError`），未引用的多余绑定键忽略。
  - 机器可读唯一来源 = `src/lazybull/v2/reporting/{status,snapshot,authority,cockpit,instructions,config_view,quality,sources,bundle,manifest,readonly_audit}.py`；
  - 验收驱动 `scripts/v2_p6/run_t1_acceptance.py`（T1 七组 + 治理面定向集 + 复杂度双口径含 mccabe 正控制 + 包纯度 + 工作树指纹），真实根核对仍归 T5。
- P6 报告系统 T2 契约（v0.209.32，2026-11-06；两阶段独立评审（前两位专家 6 轮闭环；第三位专家 reviewer3 首轮 7 条 + 复审 1 的 2 条 + 复审 2 的 2 条已整改））：T2 交付**自包含静态驾驶舱**（Jinja2 模板 + 内联静态 SVG），不实现实验报告/趋势/CSV（归 T3/T4），不改 P4/P5b 字节与树莓派/钉钉链路。
  - 硬口径：① **六区固定顺序**（账户含 NAV/成交 → 持仓 → 指令 → pending → 调仓 → 模型·质量·新鲜度）+ 降级清单区，每区独立状态行且覆盖 正常/`empty_valid`/降级（`degraded`/`not_available`/`invalid`）三态；
  - **渲染侧防御读取**——字段缺席显示“（字段缺席）”、中性空列表（如 `nav.rows=[]`）显示“（未读取）”，禁止把缺席当 0 或空串、也**禁止把可得值当缺席**（如权威代只能从 authority 行的 `run_kind/trade_date` 取，record 区是状态行、不含该字段），布尔事实三值（是/否/字段缺席），零成交只看 `empty_valid` 状态词；
  - ② **证据域隔离 fail-closed**——`production` 输入 ⊆ {production}、`calibration_only` ⊆ {calibration_only}、`research` ⊆ {production, research}；
  - 混合或空声明即抛 `EvidenceIsolationError` 并**非零退出**，不生成“有效混合报告”；
  - ③ **区级状态口径**——六区各自状态行取该区**各块最严重**状态（账户区合并 account/nav/trades；模型·质量·新鲜度区合并 config/model/quality；pending 合并买卖两路；指令/调仓为单块），空表文案按状态词分派（`empty_valid`/`stale`/不可用三档，且**每张表都要自带状态行**，禁止让文案指向不存在的状态；`stale` 文案不得承诺本表状态里存在日期）；
  - 质量表的 `partition_count`/`latest_partition`/`sync_watermark` **必须消费 T1 的 `*_status` 嵌套状态**（无值时显示“无效：原因码”，不得降级成“字段缺席”，新鲜度汇总同理）；
  - **文案不得与实际内容相反**——降级清单表在**有登记**时禁止再输出“无降级登记”（该文案只属空表分支），持仓/降级表同样传状态行；
  - 持仓区是本区唯一例外：其状态 = 账户逐字段核对状态（唯一来源，无独立门禁），页面标题与说明须写明；
  - **证据横幅为固定常量**（`evidence.EVIDENCE_BANNERS`：production 蓝“纸面生产投影；非实盘；不产生决策”/ research 灰“研究/对账；非生产结论”/ calibration_only 琥珀整页边框“仅校准；非前向；不得生产裁决”），**切换前记录形态说明（`evidence.PRE_SWITCH_NOTE`）必须在横幅区可见**，不得只在降级清单里提一句；
  - ④ **安全**——来源文本一律 Unicode NFC 后转义 `< > &` 与 `U+2028/U+2029`，且**只写文本节点**，禁止进入属性/脚本/URL；
  - scheme 字面量（`http(s)://`/`ws(s)://`/`ftp://`/`javascript:`/`data:`/`file:`）的冒号写成 `&#58;`（**可见文本不变**，原始字节不再含可被“零远程引用”扫描命中的串）；
  - CSP 常量唯一来源 `security.CSP_CONTENT`（渲染与判定同源），内容为 `default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; base-uri 'none'; form-action 'none'`；
  - 渲染结果**发布前**必须通过 `html_check.scan_html` 自检（禁止标签/事件属性/style 属性/非常量 companion 链接/远程引用/CSP 不一致任一命中即抛错，不发布）；
  - 内联 SVG 只经模板过滤器 `p6svg` 且先过 `html_check.scan_fragment`（DOM 级判定，不用字符串包含，避免把已转义文本误判成可执行片段）；
  - **属性闭集**：属性名必须落在 `security.ALLOWED_ATTRIBUTES`（未登记属性、同元素重复属性、任何属性值含 `//` 且非 SVG/XHTML 命名空间声明均即 fail）——属性位只允许闭集常量，来源文本不得进入；
  - `meta` 只允许**纯 charset** 或**且仅一个** CSP（`refresh`/`name` 等一律违规，禁止用 charset 短路 refresh）；
  - `render` 的发布前自检**不可关闭**（无 `verify` 形参）；
  - **属性值层**同样受控——属性值含 `"`/`'`/`&#` 即违规（冻结 CSP 常量是唯一豁免），Jinja 环境显式 `autoescape=True`（不依赖 `select_autoescape` 的兜底）；
  - ⑤ **自包含**——单文件、UTF-8 无 BOM、LF、结尾单换行（来源文本的 `CRLF`/`CR` 在文本层归一为 `LF`，不因 Windows 换行拒绝合法输入）、CSS/SVG 内联、系统字体栈、无 `<script>`/`<link>`/`@import`/`@font-face`/`data:image` 与任何 scheme URL（SVG 命名空间声明除外）；
  - ⑥ **companion 链接只允许固定文件名** `projection.json` / `report_manifest.json`（`text_safety.COMPANION_FILES`，全量 CSV 归 T3），链接属性只允许文内锚点或这两个文件名；
  - ⑦ **原子新 run**——先写 `.staging/<attempt>/package` 并**逐文件回验 SHA**，再 `os.rename` 到 `<evidence_class>/<kind>/<report_id>`；
  - 目标已存在即拒绝（无 latest、不覆盖、不追加），失败清理本次 staging，**不得留下半成品 run 目录**；
  - `attempt_id` 复用 `snapshot.ROOT_ID_PATTERN`（`^[a-z][a-z0-9_]{1,31}$`，**全串匹配**、禁点段/大写、禁 Windows 保留设备名 `con|prn|aux|nul|com1..9|lpt1..9`，防止 `discard_attempt` 被 `..` 带偏整树删除或建目录抛 `OSError` 逃逸），**显式空串同样报错**（只有 `None` 才自动生成），且在**生成入口**（`generate_dashboard`/CLI）先校验、不透传到 staging 路径拼装；
  - `_capture` 另断言 `staging_root.resolve().parent == <reports_root>/.staging`；
  - 快照重试按 T1 口径（最多 2 次）落在 `.staging/<attempt>/r{1,2,3}`（同一 attempt 前缀内，白名单仍精确覆盖）；
  - **既有 attempt 目录一律拒绝复用且原样保留**——`_claim_staging` 用 `mkdir(exist_ok=False)` **原子取得所有权**，只有创建成功的调用拥有清理权，`FileExistsError` 的调用在进入采集前退出且不清理（不得用异常文本推断所有权）；
  - 该 `mkdir` 在审计轮被允许（`compile_whitelist` 的尾部 `/**` 同时匹配目录自身，`.staging` 属结构性父目录放行）；
  - **成功与失败路径各自只调用一次`_release_staging`**（先删 attempt、再回头删同名目录会误伤新所有者）；
  - 父层回收按`StagingOwnership` 分别记录 `.staging` 与报告根**是否由本调用创建**，只 `rmdir` 自己创建的空层，调用前已存在的空目录一律保留（失败仍保持零产物）；
  - `report_kind` 只允许 `dashboard`（experiment/trend 在接入真实生成器前于采集前拒绝，CLI `--kind` 同闭集）；
  - **不接受额外三端输入**（三端身份只从 projection 读，注入会破坏“封存包内可复算”）；
  - 采集/组装/发布**同一个 try**，任何失败都清理本次 staging 且**不得掩盖原始异常**（残留必被审计 `unexpected_inside` 捕获）；
  - **成功路径**把清理结果写进 `cleanup.staging_discard_ok`（语义严格限定为“`discard_attempt` 未抛异常”，不等于“曾有 staging 且已移除”；失败路径以异常本身为证据）；
  - 退出码：参数形态非法 → `2`，快照协议失败（受信根不合格/漂移耗尽）→ `3`（`stage=stable_snapshot`），文件系统级 `OSError` → `3`（`stage=file_system`，结构性兜底，设备名黑名单只是“更好报错”而非唯一防线），运行期只读守卫拦截 → `3`（`stage=readonly_guard`，与“写域审计失败 → 3”同口径）；
  - ⑧ **写域证据**——判定性判据仍是 T1 `audit_command`（`output_root` + `bindings` 四键 `attempt/evidence_class/kind/report_id` + `expected_paths` 恰为本次三件产物），`readonly_audit.json` 写入**本次新 validation 目录**（在审计判定之后写，不属 generate 写集）；
  - `audit_generate` 的 `output_root`/`repo_root` **必填**（禁默认值）；
  - 运行期 `ReadonlyGuard` 额外允许三个**结构性父目录**（`data/reports/p6/.staging`、`data/reports/p6/<evidence_class>`、`data/reports/p6/<evidence_class>/<kind>`，只允许建目录本身、不承载报告字节），因 `Path.mkdir(parents=True)` 会对每一层父目录发起 `os.mkdir` 审计事件；
  - `logs/`、`temp/`、`__pycache__/` 仍一律禁止（审计窗口内写 logs 即 fail）；
  - 审计哈希扫描域为**有界子树**（`publish.AUDIT_SCAN_INCLUDES`：`.github`/`data/reports`/`data/paper`/`data/runs`/`data/ledger`/`src`/`scripts`/`tests`/`configs`/`docs`/`examples`/`logs`），数十 GB 级历史与临时树（`publish.AUDIT_SCAN_EXCLUDES`）不参与哈希、其写保护由运行期守卫承担；
  - **三者均登记进审计载荷**（`scan_scope: {includes, excludes, uncovered, reparse_checked, reparse_points}`），且 `uncovered_paths()` 对“顶层目录 + ``data/`` 下目录**与文件**”求登记闭包，**出现未登记项即 fail**（防再漏登记）；
  - 快照携带的**重解析点**透传为 `reparse_paths`（非空即 fail），且 `reparse_checked=false`（快照未携带 `reparse` 集合）同样 fail——**“未检查”不得读作“已检查且为空”**；
  - ⑨ **性能门不放宽**——标准与压力语料每页 ≤3,000,000 字节、5 冷 + 5 热逐次 <2,000ms、生成逐次 <10,000ms（生成门口径为**完整进程墙钟**：父进程 `subprocess.run` 前后计时；`generate_dashboard` 自报 `elapsed_ms` 只作诊断，不得用于判定）；
  - 超限**只减可见行/SVG 点数**（各区上限见 `view_primitives.MAX_*`，图点上限 600 且保留首尾与极值），仍失败即停并上报，禁止改阈值；
  - ⑩ **确定性**——同输入且同 `generated_at` 的 HTML/JSON 逐字节一致；
  - `generated_at` 是显式输入（新墙钟即新 run）；
  - manifest `generator` 登记 Python/pandas/numpy/pyarrow/Jinja2 精确版本 + 项目版本 + `git_commit/git_dirty` + **决定输出字节的全链逐文件 SHA**（projection 链 authority/cockpit/config_view/instructions/quality/status/snapshot + 视图/图元/安全/渲染/manifest/发布 + 模板）与 `entrypoint`（`scripts/p6_report.py` 的 SHA）；
  - manifest `root_map` 必须覆盖 `inputs` 中出现的**全部** root_id（含 `quality`），否则 T5 复算无法解析 `quality:` 前缀；
  - ⑪ **research 三端身份卡**只在 research 面渲染（非 research 面不出现），实盘端固定 `not_available`（P8 未建），禁止以纸面/回放/回测读数冒充实盘；
  - 注入/恶意 URL 只作文本、不得成为任何 href。
  - 机器可读唯一来源 = `src/lazybull/v2/reporting/{render,dashboard_view,dashboard_sections,view_primitives,svg,text_safety,html_check,security,evidence,publish,generate}.py` + `templates/dashboard.html.j2`（生成入口 `scripts/p6_report.py`，验收驱动 `scripts/v2_p6/run_t2_acceptance.py`，语料 `scripts/v2_p6/build_t2_corpus.py`；`src/lazybull/v2/reporting/**` 仍禁止 import Playwright——AST 守卫）
- P6 报告系统 T3 契约（v0.209.38，2026-11-06；A/B 与 reviewer3 评审链全部闭环：reviewer3 首轮 12 条 + 复审 1 的 6 条 + 复审 2 的 3 条全部 PASS，全量回归 5393 passed；契约补充见下条）：T3 交付**实验报告面**（`report_kind=experiment`），不重训/不重跑 WF/不重采样、不复制公式、不自动裁决。
  - 硬口径：① **显式基线/臂**——`--arm arm_id=runs:<批次目录>`（`load_runs_batch` 契约读入，含 `config_fingerprint` 重算校验）与 `--arm arm_id=legacy_wf:<运行目录>`（`scripts/compare` 白名单子集，`fold_subset.load_run` 提供 chain/窗口），`--baseline` 必须在清单内且唯一；
  - 两类来源**分路适配**、不互相冒充，坏文件/多候选（`multiple_source_files`）/缺必需文件（`required_source_missing`）一律 visible invalid，禁止按“最新”静默择一；
  - `topk_detail` 缺失不算臂级降级（报告侧本就固定 `no_unique_implementation`）；
  - ② **链式指标只调 `calculate_chain_metrics`**——全行门**唯一实现** = `sources.verify_chain_rows(allow_ordinal_date=True)`（旧 WF `date` 为折内序号；T1/T3 对同一输入必须同码），坏行整臂 `invalid/nonfinite_chain_nav`、重复日 `duplicate_chain_date`、坏日期 `chain_rows_unparsable`、缺列 `missing_precondition`，禁止函数静默过滤后出指标；
  - 合法输入须 `rows_used=rows_total=N` 且 `trading_days=N−S`（折界重复点不计收益区间），输出须有限；
  - `arm_metrics` 必须原样保留臂级具体原因码（不得改写成 `chain_source_missing`）；
  - ③ **Δ 与分折只调既有 `compare_runs`/`fold_table`**——`Δ=臂−基线`，`ΔMaxDD>0` 表示改善（仅是符号约定，不产采纳/闸门结论），中文输出按 §5.3.1 显式映射（`运行→run_label`、`子集CAGR→subset_cagr`、`Δ最大回撤(vs基线)→delta_max_drawdown` 等），**禁止按英文同名键猜测**；
  - 跨实现（runs vs 旧 WF）只做对账陈列、不产 Δ；
  - ④ **可比性五要素**——数据态、折集合、逐折窗口、`host_mode`+实现、基线确认任一不同即 `not_comparable`（`summary={}`）；
  - ⑤ **TopK 正日占比**——规范化 runs 固定 `not_available/no_unique_implementation`（禁止从 `topk_detail` 私算），旧 WF 仅把 `KEY_Top20/30_hit_rate` 改名，跨折均值只调 `aggregate_run`（`key_top*_hit_rate_mean`）并在成品侧对账；
  - ⑥ **稳定性完整等价类**（设计 §5.3.2 七条）——`DYNAMIC_EXACT`/`STAT_OUTPUT` 单一分类（未知键默认 stable，`key_*`/`KEY_*`/`diagnostic_*` 属统计输出），
  - 外层 `stable_identity={config_without_dynamic,host_mode,implementation,data_state_id,git_commit,git_dirty,data_daily_latest,data_cs_train_latest,data_dividend_coverage}`、
  - `group_key=canonical_json_sha256(stable_identity ∧ 有效分组)`（同分区可有多结果组，故键须含分组；不冒充 batch 指纹），`综合得分` **在分区内**计算（不得跨等价类排名，否则得分随无关臂漂移），
  - `stability_score` 的对账域 = 同分区臂集合（`partition_arm_count` 显式登记，跨报告对账须同域）；
  - 打分前置硬断言（缺 `综合得分`/五个指标列/可用 PARAM_COLS ⇒ `missing_precondition` **禁止调用**，组内 `综合得分` 不足两条有限值 ⇒ `insufficient_periods`，均不产数值 `stability_score`）；
  - 旧函数实际分组列中的动态身份统一占位（`batch_run_id` 不得二次拆组，`wf_run_id` 保留追溯），原始 run/折/窗口/模型版本仍在 CSV 与 `source_ref` 保留；
  - 跨 `stock_domain`/新增开关/host/实现/代码态**不得并组**；
  - 无前置或不足两期一律由 P6 产显式状态行（不冒充函数原输出）；
  - ⑦ **五份完整 CSV**——`arm_metrics/fold_metrics/chain_nav/execution_attribution/stability`，固定列序、UTF-8 无 BOM/LF、非抽样、root-relative `source_ref`、空值写空并带 `report_status/degradation_reason_code`；
  - 行键分别为 `arm_id`／`arm_id+split_index`／`arm_id+split_index+source_row_index`／同左／`group_key`；
  - 缺行/多行/缺列/重键/NaN/Inf 一律失败；
  - manifest `csv_schemas` 逐份登记 `columns,row_count,key_columns,sha256`；
  - `execution_attribution` 保留契约 **19 列**与源 `status/reason` 原值（非成功状态原值守恒），外加 `arm_id/source_row_index` 行键与三列报告状态（共 **24 列**，**列名唯一**，`split_index` 只出现一次）；
  - 生成链必须传入**源侧期望行数**（臂数/源 summary/源链行/源归因行），多一条键唯一的新行也失败；
  - ⑧ **链式净值行**=每臂每折每源行（原行序），`report.html` 仅抽样画图、完整值在 CSV；
  - ⑨ **制度摘要**只读显式 P5a JSON 的 `results/point_delta` 与既有 bins，无 bins 固定 `not_available/no_regime_bins`（不画伪分布、不重采样）；
  - ⑩ **四段证据卡**=信号/执行/β暴露/成本（**非守恒瀑布**，β 无源降级、成本金额差不称 NAV 贡献）；
  - ⑪ **生成链禁调 `bootstrap_delta`/`bootstrap_table`**——唯一防线 = `experiment_guard`（AST 覆盖别名导入/`getattr`/`import_module`/`__dict__[...]` 常量 + 生成期运行期哨兵，调用即 `BootstrapForbiddenError`；只可作为验收对照），投影不得含 verdict/decision/adopt/gate_pass 字段；
  - ⑫ **发布与审计**——实验 run 固定文件集 = 三份只读件 + 五份 CSV（缺一即失败），原子新 run 与精确写审计按 T1/T2 口径（`RUN_FILENAMES_BY_KIND`）；
  - 审计前后半段 `OSError` 收敛为 `stage=audit_scan`/`audit_write` 的登记退出码。
  - 机器可读唯一来源 = `src/lazybull/v2/reporting/{experiment_sources,experiment_metrics,experiment_stability,experiment_csv,experiment_projection,experiment_view,experiment_guard}.py` + `templates/experiment.html.j2`（生成入口 `scripts/p6_report.py --kind experiment`，语料 `scripts/v2_p6/build_t3_corpus.py`，验收驱动 `scripts/v2_p6/run_t3_acceptance.py`）
- P6 T3 契约补充（v0.209.36，2026-11-06；reviewer3 整改，覆盖上一条的同名口径）：
  - ① **数据态必须两侧可确认**才判断相等（`None`/空白串 = 未知 ⇒ `not_comparable`，`None == None` 不是同态）；
  - ② **旧 WF 数据态候选**在调用 `fold_subset.load_run` 之前校验：多候选 `multiple_source_files`、坏 JSON/根类型错误 `invalid_json`，所有读侧消费同一份已校验身份（缺失保持未知）；
  - ③ **稳定性期间标签不得用 `batch_id` 填补**：空标签交 `aggregate._build_period_label` 按 `wf_start~wf_end` 回退并由唯一实现去重；
  - 状态行 `period_count` 按唯一期间标签计数；
  - ④ **统计输出按明确列举的已知键识别**（`bt_metrics` 全键含 `bt_win_rate`、`test_daily` 的 `daily_rankic_*` 与 **完整匹配** `top<正整数>_return_(mean|std)`（含生产默认 K=300）、`val_rankic_ir`、诊断 `key_*`/`KEY_*`/`diagnostic_*`）；
  - `bt_top_n`/`bt_rebalance_freq`/`test_window_months`/`val_ratio` 等真实策略参数必须留在等价类内，禁止整段前缀粗删；
  - ⑤ **完整 CSV 默认行集 = 各臂 summary 折键并集**（基线子集外的额外折保留，比较列写空；投影登记 `csv_splits`），显式 `--splits` 才按声明子集过滤；
  - ⑥ **金额缺失不得补零**：有源行但成本/成交金额缺失/非有限 ⇒ `degraded/missing_precondition`、合计 `None`；
  - ⑦ **`source_ref` = 真实相对路径**（`ArmData.source_paths`，`root_id:relative` 可按 manifest 输入回溯）；
  - ⑧ **生成器身份**登记共享唯一实现（`chain_metrics`/`runs_loader`/`compare/{aggregate,fold_subset,report,scoring}`，`render.SHARED_GENERATOR_FILES`）；
  - ⑨ **CLI 首次审计扫描**与后扫同口径：`OSError/ValidationError` ⇒ `exit=3/stage=audit_scan`；
  - ⑩ **`config_json`** = `{stable_identity, group}` 全量 canonical JSON（`hash(json.loads(config_json)) == group_key` 可独立复算）。
- P6 报告系统 T4 契约（v0.209.47，2026-11-07；作者侧自验 + 五轮独立评审（A/B 各两轮 + Reviewer3 四轮），A4/B4 与 Reviewer3 复核 4 均判通过、**T4 评审闭环成立**；处置见 `docs/review/v2_p6/p6_t4_implementation_disposition_20261106.md` §1~§12，闭合报告 `docs/reports/p6_t4_closure_20261107.md`）：T4 交付**三类物理隔离趋势库**（`report_kind=trend`，产物固定五件：`report.html`/`projection.json`/`report_manifest.json`/`run_index.csv`/`trend.csv`），不提供跨类总览、无 latest、无插值/补 0。
  - 硬口径：① **输入白名单**——`production` 只收 P4 纸面根（越类收 runs/legacy/bundle 即 fail-closed）、`research` 只收 `--source runs:<dir>|legacy_wf:<dir>`、`calibration_only` 只收经 `bundle.verify_p5b_bundle("t5_seq7", …)` 校验的 sealed bundle；
  - 跨类 `--previous` 同样拒绝；
  - ② **身份**——run 目录有 `manifest.json`/`report_manifest.json`（bundle 为 `drawdown_manifest.json`）时 `source_identity_sha256 = source_manifest_sha256 = manifest 字节 SHA`；
  - 无 manifest 时 = 实际消费白名单文件（chain/summary/trades/可得 attribution）的 `root-relative path + 文件 SHA` 按路径排序后的 `canonical_json_sha256`，`source_manifest_sha256` 写空并在 projection 标 `manifest_absent`，**禁止 mtime/空串占位**；
  - `run_key=canonical_json_sha256({evidence_class,root_id,relative_run_path,source_identity_sha256})`；
  - ③ **run_index.csv**——列集/顺序按设计 §5.7（`index_mode` 恒 `full`、`source_sha256=source_identity_sha256`），每个发现 run **恰一行**（含 `invalid`），按 `(window_end,run_id,run_key)` 稳定升序，完整索引**永不抽样**；
  - ④ **trend.csv**——行键 `(run_key,metric_name)`，每个 run **恰五条**指标行（缺失/不可用留状态行，`value` 空且 `unit` 空），不插值不抽样；
  - 每行 `source_ref+source_sha256` 指向实际来源文件，无值行回落到身份来源并另带 `source_field` 溯源列；
  - ⑤ **五类指标按证据类分列、单位不互转**——`annualized_return`（production `percent_natural_day` 经 `calculate_annualized_return`；research `decimal_252d` 经 `calculate_chain_metrics`）、
  - `max_drawdown`（research 非正小数；calibration 上游 log-MDD 换算的 `pp` 原值，不二次换算；production 固定 `not_available/no_unique_drawdown_series`）、
  - `turnover_amount`/`cost_amount`（同窗口求和；缺折**不部分求和**、缺失/非有限不补 0）、
  - `topk_positive_day_ratio`（仅旧 WF `KEY_Top20_hit_rate` 改名 + `aggregate_run` 均值；规范化 runs 固定 `not_available/no_unique_implementation`，禁止从 `topk_detail` 私算）；
  - 日期语义闭集 `natural_day`/`fold_local_ordinal`，**不把 fold 序数转自然日**；
  - ⑥ **可见性与抽样**——HTML `index_mode=visible` 只显示按同一排序的最后 `min(500,total)` 行（总数 0 为 `empty_valid` 合法空），图每序列 ≤1,200 点（复用 `svg.downsample_indices`，首尾/极值必留），抽样只影响图、**不改任何 CSV 行键/值**；
  - ⑦ **增量与历史**——`--previous` 先验 manifest schema+seal 且产物字节与登记一致才继承；
  - 继承行按 `run_key` **原样保留**（不重算/不删除/不改值），只解析新 run；
  - 同 `report_id` 再发布拒绝，旧 run 字节不变；
  - 全历史重建是单独授权批任务，**不冒充秒级交互**；
  - ⑧ **跨平台**——对外引用一律 `root_id:relative_posix`（NFC，拒绝盘符/`Path.as_uri`/`..`/空段）；
  - 验收产出 canonical Linux 包（固定四文件 `acceptance.sh`/`expected_hashes.json`/自封存 `package_manifest.json`/`README.md`，逐文件期望哈希 + 复跑命令 + `<repo_root>` 占位），真实 Linux 执行门归 T5；
  - ⑨ **发布与审计**——五件固定文件集（缺一即失败）、原子新 run 与精确写审计按 T1/T2 口径，`scripts/p6_report.py --kind trend` 退出码：参数/白名单形态 2、入口隔离/快照/审计/`TrendSourceError` 3。
  - 机器可读唯一来源 = `src/lazybull/v2/reporting/{csv_core,trend_contract,trend_csv,trend_metrics,trend_observe,trend_sources,trend_projection,trend_svg,trend_view,trend_portability}.py` + `templates/trend.html.j2`（生成入口 `scripts/p6_report.py`，语料 `scripts/v2_p6/build_t4_corpus.py`，验收驱动 `scripts/v2_p6/run_t4_acceptance.py`）。
  - ⑩ **整改 R1（v0.209.40，2026-11-06，对应独立评审 A-01~A-07 / B-01~B-08）**：`root_id` 改由来源根的**仓库相对路径 SHA-256 前 8 位**派生（`src_<8>` / `legacy_<8>` / `bundle_<8>`；仓库外根退化为绝对路径哈希并在文档显式登记“非可移植边界”），`--source` 顺序不再参与身份；
  - `root_map` 由“本次来源 ∪ 上一快照 root_map ∪ `prev`”合并，新增 `inherited_roots` / `inherited_source`（上一包 report_id + manifest 字节 SHA + input_manifest_sha256），输出行引用的 root_id 未登记即生成期 fail-closed；
  - 同一物理 run 出现在多个来源根、或同一身份以不同 root_id 再现，均拒绝（拒绝文案「同一来源身份」/ 重复来源根）；
  - 投影层把**严格可解析**的数值文本转 `float`（CSV 字节不变），解析失败仍 `None`（禁止猜测补值、禁止让继承行在页面变成空值/空图）；
  - 无指标值时 `source_ref` 指向 run 目录（复合摘要粒度）并写 `source_field=identity`（不再写单文件 ref 配复合 SHA）；
  - calibration 回撤显示名统一为“B0 冻结源窗口基准 MDD（500 样本，pp，非策略回撤）”；
  - 10s 生成门只覆盖 `generate`（不含 publish/审计），真实发布耗时与“输入侧 before/after 全树哈希”单独登记；
  - 验收驱动按 `manifest.inputs` 的 `root_id:relative` 回读**实际来源文件** re-hash（缺失/不等即 fail，不得把 manifest 自带的 inputs 再喂回复算链），并额外落一次“计时轮落盘旁证”核对自报哈希；
  - Linux 包复跑命令补 `--upto` / `--reports-root` / 上一快照相对位置与其 SHA，note 改为“逐文件哈希比对（包内不复算生成）”；
  - 证据载荷路径一律仓库相对 POSIX（解释器写 `python`）。
  - ⑪ **整改 R2（v0.209.41，2026-11-07，对应第二轮 N-01/N-3/N-2/N-4 与 A2-01~A2-04、B2-01~B2-04）**：`root_id` 的相对锚点固定为仓库根常量 `PROJECT_ROOT`（**不是** `Path.cwd()`；仓库外根退化为绝对路径哈希，`root_map`/文档显式标注非可移植边界）；
  - `plan_and_capture` 断言 `root_id → 来源根` 唯一（8 hex 碰撞即拒绝，不静默覆盖）；
  - 驱动命令参数（`--source/--previous/--reports-root`）直接以仓库相对路径构造，`command`/`command_args`+`interpreter` 分列（参数逐字、解释器只留 basename+版本），`payload_paths` 巡检除 `environment` 外出现盘符/`file:///`/仓库绝对前缀即 fail；
  - `projection.inherited_source.previous` 登记上一快照 `run_dir`（仓库相对）/`run_dir_present`/`inside_repo`（仓库外只登记存在性、不写绝对路径）；
  - 状态行 value 显示「不可用（见状态列）」；
  - 迁移边界：`0.209.39` 的 `src0/legacy1` 旧快照不能作 `--previous`（身份冲突 fail-closed），升级后需一次性全量重建；
  - `source_identity_conflict` 只是拒绝文案「同一来源身份」，不是 `status` 原因码。
  - ⑫ **整改 R4（v0.209.44，2026-11-07，Reviewer3：2 P1 + 6 P2）**：
  - ① **production 权威门**——production 年化必须先过 T1 权威链路（`cockpit.load_authority` 的 `paper_generation`/`portfolio_values` + `authority.classify_run_record` 的 `run_kind`/`engine` 形态 + `authority.verify_nav_authority` 的 NAV 三原值核对）；
  - 缺权威 ⇒ 索引 `degraded/authority_missing` 且五项 `not_available`；
  - 记录形态冲突 ⇒ `invalid/authority_mismatch`；
  - NAV 未放行一律不计算年化（公式不得替代输入真实性门）；
  - ② **run 发现闭集**——`runs/` 下只收原生交易提交记录，`readiness_*`/`gap_*` 等宿主诊断旁路不产生趋势指标；
  - ③ **金额来源绑定**——`source_ref`=run 目录、`source_sha256`=逐折实际消费文件（path+字节）排序后 `canonical_json_sha256`、`source_field` 显式，实际文件变化必须改变该 SHA；
  - ④ **金额窗口自洽**——先按行窗口闭区间过滤，缺窗口或逐折缺 `trade_date` 即 `not_available`，禁止全期值贴窄窗口或部分求和；
  - ⑤ **物理去重**——跨来源根判重按“根+相对 run 路径”解析后的物理位置，父集合根与直接根同址即拒绝；
  - ⑥ **previous 完整性**——固定四件（projection/report.html/run_index.csv/trend.csv）逐件核 manifest 登记，键集/缺件/任一字节不符即拒绝继承；
  - ⑦ **性能负载**——标准/压力计时新 run 必须带 14 折、1,700/5,000 chain、2,000/10,000 trades，验收断言行数/折数/成交条数；
  - ⑧ **语料字节**——语料 JSON/YAML/CSV 统一 LF + 显式 UTF-8，Windows/Linux 重建保持同一身份。
  - ⑬ **整改 R5（v0.209.45，2026-11-07，Reviewer3 复核 1）**：
  - ① production 记录一律按**文件名相位**校验 `run_kind/engine`，不得把最新权威相位套到历史或同日另一相位（原生宿主 t1 权威 + recovery 补写 t0 属合法幂等，不得判冲突）；
  - 当前权威代记录 `runs/{run_kind}_{trade_date}.json` 缺失时整档 `degraded/authority_missing`，不允许其它相位顶替；
  - ② 权威核验输入截断到 `≤ run_day`；
  - 区级 `degraded` 与“当前点已核对”分离——`annualization_allowed=true` 即计算并发布数值（`value_usable`），状态保留区级降级，坏点 invalid，末日坏点不反向抹去此前历史、中间坏点不吞后续好点；
  - ③ 金额来源：直接 run 根（空相对路径）也必须收集实际消费文件，有值金额的来源集合不得为空；
  - ④ 金额窗口按 `summary.split_index` 逐折对应，禁止用全批外包窗口；
  - 消费行存在不可解析日期即整项 `not_available`（不得当成窗内零成交）；
  - ⑤ 物理去重只按 `(kind, 解析后物理位置)`，不掺内容身份（旧 WF 无 manifest 的父/子根同样拒绝）；
  - ⑥ 重负载计时语料必须满足折界重复点契约（后折首行=前折末行同日同 NAV，总行数守恒）且成交满足同日同向同股唯一，验收同时断言 `loader_ok` 与核心四项指标 `available`（TopK 按契约 `not_available`）；
  - ⑦ 页面渲染证据以 `chart-box` 容器数判定图表数，`<polyline>` 可因缺值断线为多段，禁止假设“一条曲线=一个 polyline”。
  - ⑭ **整改 R7（v0.209.47，2026-11-07，Reviewer3 复核 3）**：
  - ① production 根级必须无条件采集 `state/engine_state.bin`（零 run 也不例外）；
  - 权威存在但当前代记录缺失时，零行索引写 `degraded/authority_missing` 并登记降级，**不得**报 `empty_valid` 或以空 inputs 证明“合法空”；
  - 真正没有任何权威代的空根才允许合法空；
  - ② 年化“区级降级但当前点已核对”的数值发布以 `paper_annualized()` **成功且有限**为前提；
  - 函数自身失败（非法初资/缺起始日等）必须保留其 `invalid/annualization_input_invalid`，value 与 unit 均留空，禁止用 NAV 区级状态覆盖；
  - ③ 汇总与渲染的可显示数值判定统一：投影汇总记 `with_value_rows`（含区级降级数值），有值即不得宣称“全部为状态行/全部不可用”，区段保持 degraded 并显式列出有值/可用/状态行数
- P6 报告系统 T5 契约（v0.209.49，2026-11-07）：T5 是**联验层**，只新增验收侧工具
  （`scripts/v2_p6/`），`src/lazybull/**` 零改动、生产入口不变。硬口径：① **真实 golden 非
  pytest**——`check_real_golden.py` 对三族真实 campaign（`t4_seq10`/`t5_seq7`/`t6_seq21`）核验
  精确路径与文件集合（缺/多即失败）+ 逐文件字节 SHA + 上游原生 `sealed=True` 封存 + `hash_chain`/
  `identity` 链 + 冻结关键值；期望值只能来自 `docs/contracts/p6_t5_real_golden_freeze_20261107.json`
  （**代码内禁止硬编码真实 campaign 名或数值**），真实根缺失/不符一律 fail（退出码 3），
  **禁止 skipif/xfail 充门**；② **真实 smoke 只读**——P4 生产驾驶舱（`data/paper`）、真实
  `data/runs` 规范化批次、真实 P5b campaign 各一条，内容期望按 2026-11-05 已验证修复状态钉住
  （账户 `degraded/run_record_pre_switch_shape`、指令 `not_available` 同因、实跑模型
  `not_available/no_persisted_actual_model`、NAV 六业务日 0506/0519/0522/0527/0601/0603 三原值
  与权威 blob 逐值相等、末日总值 `619016.1802662`、可年化），**不得**为通过 smoke 放宽权威门或改
  P4；`data/runs` 根是**异构**的（含 paper replay `checkpoints`/`paper_state`），整根当批次必须被
  趋势来源白名单 fail-closed 拒绝；③ **精确零写入**=三层证据并存：产品 `readonly_audit.json`
  （T1 `audit_command` 判定 + 运行期守卫，`deny_network`/`deny_subprocess`）+ 驱动侧独立整树判定
  （同一 T1 判据，白名单 = `generate` 冻结两条 + **本次** validation 目录）+ 输入根 before/after
  全树 `path+SHA+size`（覆盖 `data/paper`/`data/runs`/campaign 这类排除树）；不允许以
  `logs/temp/__pycache__` 作兜底例外；④ **三面性能**：dashboard/experiment/trend × 标准/压力
  各 5 次完整进程生成（<10,000ms）+ 5 冷 5 热打开（<2,000ms）+ 体积（≤3,000,000B），原始 JSON
  逐档落盘，阈值一律不变；⑤ **复算判据 = 层 3**（同输入同 `generated_at` 全链重建逐字节一致）；
  设计 §8.3 **层 2**（包内 projection→HTML 重建）实测不等——footer 以 dict repr 渲染
  `generator_files`，canonical JSON（`sort_keys`）往返丢失插入序——只作诊断登记，**不得**据此
  声称包内可复算；⑥ **双平台**：Windows 侧出 canonical 哈希；无满足条件的 Linux（Python≥3.12 +
  同依赖）时**显式 `not_achieved`** 并附可执行准备包，**禁止**以“跳过”代替，也禁止未授权装依赖；
  ⑦ **历史不覆盖**：由 smoke 前后整树快照证明既有文件零改写/零删除，新增仅落在本次报告 run 与
  validation 产物内；  ⑧ 验收证据只落 `data/reports/p6/validations/research/<id>*` 与 `temp/`，
  每轮整改用**新** validation id，失败现场保留；⑨ **闭环次序**——独立评审（A/B，≤6 轮）两位均
  **书面通过**后，才**一次性**执行全量回归并登记；`documentation` 判据要求计划与闭合报告写明本次
  validation id（防“文档引用别的轮次”），文档 SHA 只作取证时值记录、正文定稿差量须显式声明；
  ⑩ **总 verdict 三值**（reviewer3 R3-T5-02）：`pass` 仅在“全部检查项通过且 `unmet_items` 为空”时给出，
  否则 `incomplete`（退出码 3）/`fail`（退出码 1）——**未达成必需项不得输出 pass**，`dual_platform.passed`
  只表示“本项检查无缺陷”，跨平台是否达成看 `achieved`；⑪ **目标解释器自证**（R3-T5-03）：内联
  `--linux-python` 分支必须先取得目标侧 `sys.platform`/Python/`jinja2`/`pandas`/`numpy` 版本，
  非 `linux*` 或版本/依赖不符即 `rejected_not_linux`/`rejected_identity`（不执行对照、不关闭 L1）；
  ⑫ **工作域守卫**（R3-T5-01）：任何自检/复算脚本在**首次删除或写入之前**必须 `resolve()` 并校验目标
  **严格位于 `<repo>/temp/` 之下**（拒绝 `temp/` 本身、仓库根、生产根、`..` 逃逸与重解析点）；
  ⑬ **面判定聚合**（R3-T5-04）：三面/两档判定必须包含“逐条生成成功 + 轮数精确 + 下层 `timed.passed`”，
  不得只用时间门与字节一致（失败执行的短耗时不得当成合格性能）；⑭ **完成判据豁免（2026-11-08 用户
  裁决）**：**L1**（真实 Linux 端到端与跨平台字节对照）与 **L2**（设计 §8.3 层 2 包内 projection→HTML
  逐字节重建）**豁免为不阻断项**——L1 记 `waived_by_user`（单入口准备包 + 本机自检三面 MATCH 保留，
  环境就绪可随时补做）、L2 记 `waived_by_user` 且**复算判据唯一取层 3**（同输入同 `generated_at` 全链
  重建逐字节一致）；**L10** 属设计约束记 `by_design`（跨机复算须在同一仓库相对路径重建）。
  `unmet_items` 仅由 `status=not_achieved` 推导；豁免/设计项仍在 `known_limitations` 与 `waivers`
  中机器可读登记，**不得**据此声称“真实 Linux 已执行”或“层 2 已可复现”；豁免须同步本契约与
  计划 §3-T5/§24.7，并以**新 run id** 重取证。⑮ **P6 总收口（2026-11-08）**：P6-M0.5~M5 六个里程碑
  全部闭环，总入口为 `docs/reports/p6_closure_20261108.md`；最终证据 `p6_t5_acceptance_run11`
  （`verdict=pass`），最终树全量 `5,511 passed / 0 failed / 0 skipped`；残余项按 L1~L10 移交 T6/运维
  （L1/L2 已豁免、L10 为设计约束）；**未提交 git**。
- P6 报告系统 T0.5 契约（v0.209.10，2026-11-05）：T0.5 只冻结**结构性口径**——compare 映射（唯一实现输出→P6 列，禁止按英文同名键猜测）/ canonical 输出规则 / 按命令的精确写白名单 / validation 根 `data/reports/p6/validations/<evidence_class>/<validation_id>/` / 三类证据域物理与视觉隔离 / §7.3 标准+压力语料规模；
  - 机器可读唯一来源 `src/lazybull/v2/reporting/contracts.py`，快照 `docs/contracts/p6_t05_contract_freeze_20261105.json` 由测试逐项比对。
  - Jinja2 运行时 `>=3.1,<4.0` 缺失 fail-closed（禁止字符串拼接降级）；
  - Playwright/Chromium 只进 `verification` 可选组与验收侧脚本，`src/lazybull/v2/reporting/**` 禁止 import。
  - T0.5 只交付依赖/语料/双性能入口/审计基线，不实现投影与渲染；
  - 性能阈值由注入合成度量记录做负例，真实测量证据只落 validation，不回写原报告
- 就绪门逐列缺失率**分级**判据契约（P4 后维护项 B′，v0.208.35，2026-10-31 用户裁决；取代 M-P4-1 裁决 C 的 `SPARSE_TOLERATED_COLUMNS` 白名单与全局 `COLUMN_MISSING_RATE_MAX=0.6`，两者已删除不得回归；同日 B 草案的「池化 μ+10pp 容差 + fail-closed」已被实测推翻并整体替换）：`feature_missing_rate` **schema v2** = `dict[列 → {mean,p50,p90,p95,p99,max,n_days,p99_unstable}]`（训练期**逐日截面缺失率**分布摘要；schema v1 单值形态 ⇒ `metadata_schema_unsupported`，不隐式兼容）。
  - 判据 = 当日率 ≤ p95 ⇒ pass；
  - p95<率≤p99 ⇒ **warning**；
  - 率>p99 ⇒ **error**；
  - 率=100% ⇒ error（`all_nan`）——**三档均只记日志/结构化证据、不阻断日跑**（注意：信号层 `_check_feature_quality` 仍对全空列硬拒预测，故"门 4 不阻断"≠"当日必有信号"）。
  - 分级阈值含**绝对下限** `max(分位, 0.02)`（决策 b，2026-10-31 用户裁决；`classify_severity` 单一实现，调整须重跑 76 日对照并登记）；
  - 滚动历史以 76 日对照域内率做初始种子（`scripts/v2_p4/seed_coverage_history.py` 写入 `data/paper/runs/coverage_history.json`，上线即用滚动基线）。
  - 唯一阻断 = **聚合升级**：error 列数 ≥ max(15, ceil(20%×判定列数)) ⇒ 缺口（2026-11-01 用户裁决放宽；157 列 ⇒ 32，注意该放宽使北向全空类事件不再阻断，观察期须确认）。
  - **结构性漂移单列豁免**：`train_params["feature_missing_rate_drift_exempt"]`（三要素强校验）登记列 error 封顶 warning、不计数（全空不豁免）；
  - v24022 已登记 9 列（`zscore_pe_ttm*`/`forecast_type_score`/`cons_*` 族），复核条件随登记块固化——不得改为代码常量/族级白名单。
  - **豁免随模型 metadata 归属、不跨模型继承**：每个模型只按自身登记块判定（ensemble 逐成员各自读取），新模型须先以自身分布跑 76 日对照（工具 `--version`），确需豁免时按模型单独登记同三要素；
  - 禁止代码固化清单或跨模型复制登记块，登记块随模型退役失效。
  - **两侧必须同域**：训练分布与当日率均按主板域（`row_domain=train_filtered_main_board`）；
  - `coverage_domain_codes` 缺失 ⇒ `coverage_domain_missing` error 且**不判定**（禁止跨域比较）；
  - 域内行数 <1000 只留证不升级；
  - ST/停牌标记行本期不从日判分母剔除（登记残留，<1%）。
  - 基线默认取静态分布，优先用**近 60 日滚动分位**（最少 20 日）在线自校准（`baseline_source` 留证）；
  - 静态分布 `n_days<500` 时 p99 降级为 p95 并标 `p99_unstable`。
  - 采集唯一落点 = `v2/train/core/prepare.py` 质量门禁段（逐日率 → 分布摘要；统计列超集 = 门禁前候选 ∪ 最终列 ∪ 选股过滤列；过滤列缺席 ⇒ 显式报错），经 `attach_feature_missing_rate_train_params`（trainer/deploy **两条注册路径**共用）additive 写入；
  - **注册侧键集精确 = 最终注册列 ∪ SELECTION_FILTER_COLUMNS**（缺键/分布非法/缺采集键 ⇒ 拒绝注册），运行时只要求判定列集 ⊆ 键集（多余键合法超集留证）。
  - `SELECTION_FILTER_COLUMNS` 单一来源 = `v2/common/model_schema.py`（train 不 import hosts；daily_assembly 兼容 re-export）；
  - panel 适配层请求列并集过滤列。
  - **软化的错误码**（`metadata_missing`/`metadata_schema_unsupported`/`metadata_invalid`/`coverage_key_missing`/`uncovered`/`all_nan`）只告警不阻断——旧模型未补录不再停摆日跑，但每日 error 可见、须补录/重训恢复基线。
  - 多成员（EnsembleSignal A/B）经 `coverage_members`（factory 派生，成员标识 = version_str）**逐成员按各自判定列集**分级，同列不同基线各自留证。
  - 证据产物：`runs/readiness_<date>.json`（通过/失败均落盘）+ `runs/gap_<date>.json` 兼容 + `runs/coverage_history.json`（滚动历史 90 日）；
  - 推送文本追加 `数据质量: error N / warning M（top…）`；
  - 三者均为诊断旁路（写盘失败告警不阻断、不影响账户状态）。
  - `ensemble_offsets>0` 多窗口 EnsembleModel 本期入口拒绝（BREAKING_CHANGES 登记）。
  - legacy 训练/注册链路冻结不改。
  - 设计文档 = `docs/plans/v2/p4_post_feature_coverage_gate_design_20261031.md`（v4 §11 为规范正文；v3 为评审通过稿，B′ 为实测后用户裁决修订）。
  - 24022 已按 v2 补录（`data/frozen_reference/v2_p4/backfill_24022_20261031_221844/`）。
- P5b T2 虚拟时钟多臂运行与族级事务契约（v0.209.2，2026-11-02；依据设计 v4 §4.1/§4.1.1/§4.3/§7.2 + 架构 F22）：机械层固定 `schedule_mode=replay`（禁止切 live）、逐虚拟日调 `run_t1`、不联网不补齐不触生产账户。
  - **虚拟日成功资格 A（首次执行）** = 不得以 `run_t1` 无异常/None 返回判成功，必须读宿主同日结果 `driven=True` ∧ `run_kind="t1"`（小写）∧ 实际驱动日期 == 请求日期 ∧ 完整代发布标记 `runs/t1_<date>.json` 在场 ∧ 每臂**恰一条**当日权威 `portfolio_values`（取自完整 state 字段，NAV 有限；禁止用稀疏 `nav.parquet` 或展示 NAV）∧ 全臂完整代一致；
  - `driven=False` 且 `not_ready` ⇒ 整族停留同一虚拟日（不写 index、不推进、不算 already_run）。
  - **资格 B（幂等恢复）** = 只接受已发布代的 `already_run`（须核验 `published_generation/published_txn_id`、实际日期、完整代、roots 内容身份与全部产物）；
  - 未发布 attempt 的 `already_run` 一律终止该 attempt 并按 §4.3 重算，**不得**为拿 `driven=True` 重跑已发布结果。
  - **族级事务**：每个 attempt 唯一 `family_txn_id` 并关联 `virtual_date/parent_generation/attempt_id`（虚拟日期不是事务唯一键，同日重试必须新建 attempt）；
  - **唯一发布点 = journal attempt 转 `COMMITTED` 的那一次原子写**（同时写 `published_generation` 与 `published_txn_id`）；
  - `_index.json`/`manifest.json`/`ledger/<arm>/<date>.json` 均为由 journal + 根系身份确定性派生的投影（载荷**不含墙钟**，重建与首写逐字节一致），读侧只见 index；
  - roots 内容身份复核**只对发布头成立**（历史代臂根已被后续代替换、不可复得——历史日可信性由"分片内容身份 == 由 journal 确定性重建的分片"保证）。
  - 未发布 attempt 中断 ⇒ `ABORTING→ABORTED`：已提升新根移入 `failed/<date>/<attempt>/roots/`、需要恢复的臂从**可验证父代备份**（内容身份复算等于登记 `content_sha`）还原，**不部分前滚**；
  - `ABORTING` 中再崩溃继续同一事务回滚；
  - 父代备份不可验证或现场与已发布代不一致 ⇒ campaign 失效（禁止拼接/猜测）；
  - `ABORTED` 后允许新 `family_txn_id` 在同一虚拟日从父代重算；
  - 已发布事务只做分片/manifest/index 幂等补齐，任何情况不重新驱动、不重复入账。
  - **行域回执**：每个虚拟日逐臂经 `hosts/paper/replay::assert_single_day_row_domain` 实读分区 manifest 校验 `structural`（仅"日期已物化"不算 PIT 通过；更早历史不得靠改 D0 绕过）。
  - **边界**：产物只落 `data/paper_shadow/p5b_testbed/<campaign_id>/`（新增 `failed/` 失败现场目录，§7.1 之外的 §4.3 必需项），不写 `data/paper`/`data/runs`/`data/models`、不写 `LedgerEntry`，证据一律 `evidence_class=calibration_only`；
  - T2 通过不等于 H1/H2 验收或任何前向证据。
- P5b T3 长期分片账本与故障注入矩阵契约（v0.209.3，2026-11-02；依据设计 v4 §4.3/§7.1/§7.2/§8-H2/H3 + 架构 F22）：**已发布分片字节不可改**。
  - `ledger/<arm>/<date>.json` 是已发布代的正式证据，只在「该日分片**缺失**且 journal 能唯一重建」时按 `journal.write_shard` 补写（载荷不含墙钟，与首写**逐字节一致**，并回比审计期望 sha）；
  - **存在但内容身份不符、不可读或封存不符 ⇒ 一律不覆盖**，登记 INVALIDATED。
  - **分片链**：`chain[i] = sha256_canonical({prev_chain, virtual_date, generation, shard_sha256})`、`seed = sha256_canonical({schema, campaign_id, arm_id})`，缺片以哨兵 `"MISSING"` 参与推进（**缺片也改变链 digest**，补齐后回到原值）；
  - 链产物落**新增平行文件** `audit/shard_chain.json`（campaign 级，逐臂 `chain_digest`；genesis 形态 campaign 级 digest 为 `None`，与 `verify_chain` 同口径），**不得**改写已发布分片。
  - **三方一致性审计** = journal / 分片 / `manifest.json` / `_index.json` 逐臂逐日交叉校验（存在性、内容身份、generation、family_txn_id、日期序），缺口分类固定为 `GAP_CLASSES` 十二类：`missing_day`（缺日，可重建）、
  - `bad_shard`（坏片，**INVALIDATED**）、`out_of_order`（错序；journal 级 ⇒ INVALIDATED，投影级 ⇒ 可重建；链节无法建链也收敛到这里，**审计不得抛裸异常**）、`mixed_generation`（混代，**INVALIDATED**）、
  - `unpublished_attempt_shard`（未发布 attempt 分片混入，可隔离）、`manifest_missing`/`manifest_mismatch`（可重建）、`index_absent`/`index_missing_day`（含「缺臂条目」，均可重建）、
  - `index_mismatch`（index 声称的代/内容与 journal 不符、读侧代不可回退，**INVALIDATED**）、`chain_stale`（可重写）、`journal_corrupt`（**INVALIDATED**）。
  - 审计文档同时给 `three_way_status`（设计口径）与 `artifact_status`（T3 旁路产物新鲜度），`status` 取二者最差——避免「链产物尚未写」把健康 campaign 稀释成 GAPS。
  - **修复**：`repair_ledger` 默认 dry-run，动作仅 `rebuild_shard`/`rebuild_manifest`/`rebuild_index`/`quarantine_shard`/`write_chain`/`prune_staging`；
  - 存在 INVALIDATED 缺口时**不做任何账本修复**（只登记终态）；
  - 不可读的派生投影先移入 `audit/quarantine/projections/` 留证再重建；
  - `apply=True` 取 campaign 运行锁（与 runner 互斥），库层写入口一律过生产根硬禁。
  - **INVALIDATED 终态**：登记于 `audit/invalidated.json`（append-only、**不自动清除**、无自动解除入口，只能人工核对后重开 campaign），语义 = 某「臂 + 日」的已发布内容无法由 journal 唯一重建；
  - `arm_id="*"` 表示 campaign 级（`virtual_date` 为空 ⇒ 波及全部虚拟日）。
  - 与 T2 `CampaignInvalidError` 为**兄弟关系**：`CampaignInvalidError` 粒度 = 整个 campaign（父代备份/现场根不可验证，`top_up_published` 直接抛）；
  - T3 的 INVALIDATED 登记粒度 = 臂 + 日，但**推进拒绝粒度 = campaign**（fail-closed）；
  - runner 路径上推进守卫的审计**先于** `recover_campaign`，因此同一物理损坏在 runner 口径下归 INVALIDATED、只有直接调用 `recover_campaign` 才会看到 `CampaignInvalidError`。
  - `runner` 推进前调用 `assert_ledger_advanceable`（只读审计）三类拒绝：
  - ①已登记 INVALIDATED；
  - ②本次检测到不可重建缺口；
  - ③账本残留未发布 attempt 分片（`LedgerRepairRequiredError`，否则同日重算会撞 `write_shard` 的禁止覆盖）。
  - 可重建缺口（缺片/清单/index 落后）**不拒绝**：`recover_campaign` 在推进前按 journal 幂等补齐（§4.3「修复后再推进」由顺序保证）。
  - **只读查询** `query_shards(arm, start, end)` 只返回 `_index.json` 已发布代区间（`chain_digest` 是**本区间**链值，全链末值见审计/链产物）；
  - 区间含 INVALIDATED（含 campaign 级）默认 fail-closed 拒绝，`allow_invalidated=True` 才返回并标注；
  - **旁路只读、禁止写回持仓或账本**。
  - **故障注入矩阵**：表驱动 `fault_matrix.MATRIX`（13 行）覆盖 §4.3 状态表 0/部分/全部 roots × 未发布、全部必注入点（第 1/第 2 个 root 提升后崩溃、部分 roots、全部提升未写分片、只写部分臂分片、分片已写 manifest 未发布、manifest 已发布 index 未写、恢复中再崩溃、虚拟日期回退/数据指纹漂移、生产根零写入）与 INVALIDATED 失效项；
  - **终态与恢复结果全部由证据推导**——`terminal` 取自被注入 attempt 的 journal 状态，
  - `recovery` = 11 个后置条件（`parent_restored`/`staging_cleaned`/`unpublished_shard_isolated`/`unpublished_shard_failed`/`unpublished_shard_quarantined`/`projections_repaired`/`no_redrive_of_published`/`same_day_recomputed`/`invalidated_registered`/`advance_refused`/`zero_write_scope`）中成立项的排序拼接，
  - 执行侧**只允许上报原始测量**（实际异常类名、生产根快照比对结果、被注入 attempt id），**不得回填期望值**；
  - 判定 = 观测集合**精确等于**矩阵期望集合 + 五条不变量全真 + 代增量/异常白名单/缺口期望匹配。
  - 五条不变量（不重复入账 / 未发布不混入逻辑代 / 可确定重算 / 读侧只见 `published_generation` / 父代备份可验证）各带**非真空下限**（无已发布日、无 attempt、无备份被检 ⇒ 判失败），并有负例测试证明每项都会失败。
  - **注入点**（向后兼容）：`after_promote_all`、`after_shard`（journal 尚未登记分片 ⇒ 未发布分片混入的构造点）、`after_manifests`（唯一发布点已写、index 未写）；
  - **恢复期幂等补齐不挂故障钩子**（避免注入点跨日误伤）；
  - `open()` 为两段式（**先全部臂父代备份、再逐臂建暂存根**），保证暂存阶段任意位置崩溃都能确定性回滚（0 roots 行）。
  - **T2 遗留项处置**：staging 整臂复制残留由运行收尾 `prune_staging(apply=True)` 自动回收（只清已终态 attempt，父代仍由 `backups/` 保留）并在报告 `machine_time.staging_pruned` 登记残量；
  - `_restore_arm` 双份 I/O 保留（可验证性与「恢复中再崩溃可重试」优先）；
  - `CampaignRunLock.timeout_seconds` **不接入**心跳阈值（同主机 pid 存活判死已足够，时间抢占会与活跃回放并发）。
  - **性能与已登记义务**：`recover_campaign` 先做一次**整批**投影完备性判定（index 日序/发布头/事务、逐臂清单条目集/头代/sha、逐日分片内容身份），整批完整即零动作、不读 journal；
  - runner 的「已发布日」路径另用逐日探测（`top_up_if_needed`）。
  - 因此**幂等重跑与恢复**为线性成本（旧实现逐日 `top_up_published` ⇒ O(A·N²)）；
  - **首次逐日发布**仍按日重建派生投影（≈(A+1)·N² 次 journal 解析），登记为 T4/T6 性能义务（实测 40 日 2 臂：整批 41.8s，其中宿主驱动 ≈0.64s/日·全族，审计 19ms，修复 dry-run 19ms）。
  - `ledger_audit.py` 1050 行超 §4.4 **软上限 800**（硬上限 1200 内、无新增硬超限），登记为**拆分义务**（棘轮基线不扩，与 `data_store.py` 软超限登记同例）。
  - 另登记两项已知边界：
  - ①`open()` 两段式只保证「暂存阶段任意位置崩溃」可确定回滚，**备份循环内非末臂中断**仍会因后续臂备份缺失升级为 campaign 失效（该状态不在矩阵，T3-FM-00 用 `after_stage` 覆盖）；
  - ②隔离区文件名用递增后缀（绝不覆盖既有证据），故 `unpublished_shard_quarantined` 后置条件以 canonical 路径存在性判定——同一 case 内精确，跨 case 的历史残留理论上可满足该项（不影响失效类判定）。
  - **边界**：T3 只新增 `audit/` 旁路子树的平行文件，不写 `data/paper`/`data/runs`/`data/models`、不写 `LedgerEntry`，证据一律 `evidence_class=calibration_only`；
  - T3 通过不等于 H2/H3 验收或任何前向证据。
- v2 F24 开发前置解除与日历判据删除契约（v0.209.52，2026-11-08 用户 D1~D10 全部批准；架构 `docs/contracts/v2_architecture_plan.md` F24，裁决包 `docs/plans/v2/f24_adjudication_package_20261108.md`）：**① 开发前置解除**——F23「不授权启动 P6.5/P7」删除，M3.1 可立即启动，**不受任何以日历时长计的判据前置**；
  - 但任何历史回放 / P5b 试车场不得追认为真实日跑或前向证据。
  - **② M1 出口**——删除真实日历 SLA（连续 10 交易日准点 100%）与观察期（≥4 自然周且 ≥一个大版本），改历史等效证据（`SLA_SIM` 10 日回放 + 门 7 故障注入 + 隔离根跨状态回滚演练），真实日频运行降为上线后监控义务（不构成判据、不阻断阶段）；
  - **M1 出口已闭合（2026-11-08）**，收口报告 = `docs/reports/m1_closure_20261108.md`（对账/影子/回滚三门全过 + 生产切换 `db6d03b`）；
  - 禁称「真实日历验证通过」。
  - **③ 袖子准入**——删除事件类袖子前向影子 ≥12 个月（架构 §0.10-12 / §3 前向影子账本 / §8.1-M3.1；`netting_freeze.md` §8 与 `hypothesis_ledger_schema.md` §5 同步），改**历史证据包**：E1 P-1 静态测算（跳空/一字板/顺延残存/扣成本净残存/资金利用率，阈值按 5~10 日重标定，对照 = 同日全市场非事件股匹配）+ E2 历史全样本单袖回测（≥3 个完整披露季、≥2 个独立崩盘事件；相关区间上界 <0.3；容量）+ E3 配对制度重排（主判据配对 ΔMaxDD）+ E4 五条否决线（含坏消息侧禁滑向 R-002/R-005）；
  - 术语改「历史虚拟时钟并行」，证据标 **H 级**，与「前向证据 F」严格区分。
  - **④ C/D 立项**——门槛由「前袖结项」降为「前袖**存活评审通过**」。
  - **⑤ 进生产组合**——B 袖需历史证据通过 + **用户显式批准** + 3/6 个月 kill criteria（触线自动降为默认关）；
  - 禁止「前向验证通过」表述。
  - **⑥ 净额化**——§8 三连指标（借用频次/平均占用天数/资金利用率提升）改历史多臂运行产出。
  - **⑦ 实盘门槛**——实盘启动前纸面连续运行 **12 → 3 个月**，允许人工在环运维（删「无人工干预」限定）；
  - M4 前置仍为券商接口就绪、M4 出口（影子期 ≥20 交易日 + 小额期 ≥3 个月）不变。
  - **⑧ 模型刷新**——走现成滚动窗 OOS：段 A 20250612~20260702 用 v24020（20181210~20241210）vs v24021（20190611~20250611），同超参同种子 82、仅窗口差 6 个月，为唯一裁决段；
  - 段 B（24021 vs 24022，种子 82/61 不同）降为登记项；
  - **排除 v24288**（`n_estimators=500` + 9 个特征开关，非同规格）；
  - 同段一次性使用并登记 α 预算；
  - v2 训练链同窗复现（20190611~20250611 + seed 82）只作等价性首验、不做优劣裁决。
- v2 F25 P6.5 T0.5 治理契约（v0.209.54，2026-11-09 用户确认闭合；架构 F25/v1.31、净额化 F25、协议 F13/v0.13）：P6.5 预算 3.20；
  - 订单级真实接线保留，合成宿主完成订单→执行→物理入账→虚拟投影全链。
  - 公开 `net_across_sleeves` 增加可选 `virtual_accounts`，多袖物理目标 = 全账户当前虚拟持仓 + 本批增量，未发单袖计入基数，S6 仅真正单袖；
  - 多袖目标/配额有限非负、ID 一致，以 `math.fsum` + `n×2^-52` 校验且不重归一化，非法输入零副作用。
  - 三恒等式从 T1 首日交付；
  - I1/I3 容差 `1e-6`、I2 整股零差；
  - I3 直接贡献 NAV，G4 先合并总值再单次派生 NAV 后逐位比较。
  - S4 使用 N 袖非负费用瀑布、终端残差、单袖意图上界和全零成交短路；
  - S5/S2/S3 本阶段拒绝。
  - runs 袖维度不升级，证据独立；
  - P6.5 使用独立状态信封，不改 P4 `EngineState`，子类覆盖 `_finalize_day` 且不改 `run_loop.py`。
  - **状态（2026-11-10）：T0.5 / T1 / T2 / T3 / T4 / T5 均已闭合**（T2：2026-11-09 `docs/review/v2_p65_t2/t2_closure_20261109.md`；T3：`docs/review/v2_p65_t3/t3_closure_20261109.md`；T4：`docs/review/v2_p65_t4/t4_closure_20261110.md`；T5：`docs/review/v2_p65_t5/t5_closure_20261110.md` —— 内部双专家 4 轮双 PASS + 外部专家 Codex 首轮/复审 1/复核 2 三轮整改后**复核 3 通过**，终审工件 `round07_artifact.json`，全量 5947 passed / 0 failed）；
  - **P6.5 出口已通过**（2026-11-10 用户裁决，见 `docs/reports/p65_exit_20261110.md`；六件单元全部闭合 + 终审全量 5947 passed / 0 failed）；
  - **下一步 = P7**（启动需另行设计评审与预算核定）。
  - **出口通过不外推** B 区转正、生产多袖能力或前向/日历验证通过。
- **P7 T1~T6 授权（2026-11-11 用户明确授权）**：用户授权按实施计划逐 task 预算执行 T1~T6
  （T1 1.25 单元 / 约 4h），范围仅限 P7 研究与证据线，不接生产开关、不改 P5b/P6.5 受审面与
  生效契约；单项 >20 分钟机器批逐批申请；预算越线先停并重估，不得以省预算为由删验收项。
- v2 P7 T0.5 治理契约（v0.209.62，2026-11-11 用户确认闭合；架构 F26/v1.32、净额化 F26、协议 F14/v0.14、events F4、台账 F7）：P7 两栏出口（P7a B0 准入 / P7b 机械复核）、预算 9.75 单元 / 26.25h、三向 verdict 与非通过冻结、崩盘门规格（沪深300 年内峰谷三窗、E3 配对制度重排、容差 0、ΔMaxDD = arm − base）、H 级证据与生产零变化；
  - T1~T6 未授权，B 区转正仍须用户显式裁决。
- **P7 T1 状态（v0.209.64，2026-11-11 落地；首轮评审整改后重取）**：P-1 同域静态可执行性仪器落码于 `scripts/v2_p7/event_builder.py` + `scripts/v2_p7/t1/`（九件）。
  - 首轮评审（reviewer1）3×P1 / 9×P2 / 1×P3 **全部接受并修复**：意图域改按**上市事实**判定（停牌留在域内）、新增右删失登记（10 日入场 + h 持有 + 10 日离场完整窗）、复权链缺失归不可解析、送转变更卖出股数与费用、行业 PIT 屏蔽、随机化块轴用完整交易日轴 + 每个被抽日期实例独立置换、并列全局决胜、同日冲突全字段字典序、行业诊断方向、压力只作用未知组、空对照池空指针、文档数字校正。
  - 重取证据根 `data/frozen_reference/v2_p7/p7_t1_20261111_r2/`（840 秒、33 件、140.7 MB；旧 `_r1` 只读保留不引用）。
  - **裁决维持 `inconclusive_frozen`**：三核心格 `unresolved` 4,255/1,174/7,349（7.83%/7.87%/6.93%，主因长期停牌致事件协变量不可算），右删失 140/0/1,479 单独登记，有效块 117/71/90，MDE=4.0σ，假通过率 1.43%~1.58% 在 CP 内。
  - **B0 复合条目冻结、不得进入 T2/T3；冻结期间禁止改口径重跑、删源缩窗或剔除不可解析组出方向性结论**。
  - 两项口径/输入事项**待用户裁决**：
  - ① 申万历史成分缺失（PIT 已知对占比仅 12.6%~30.7%）——是否接入历史成分、接受输入受限不可验收，或改规格移除行业；
  - ② 冻结后终止 B0 或以新 prereg 重开（入场 8 选 5 换影子等手段须重新预登记）。
  - 报告 `docs/reports/p7_t1_p1_result_20261111.md`、运行手册 `docs/plans/v2/p7_t1_runbook_20261111.md`、处置 `docs/review/v2_p7_t1/p7_t1_author_response_20261111.md`。
- **B0 冻结登记与 P7b 范围（v0.209.65，2026-11-11 用户三项裁决）**：
  - ① 冻结口径 = **「不可估计（含输入受限）」**，**不记经济失败退役**（`statistic_intent` 从未生成，B0 假设仍存活但不可估计），登记见 `docs/reports/p7_b0_freeze_record_20261111.md`；
  - ② **T1 仪器保留**（`scripts/v2_p7/event_builder.py` + `scripts/v2_p7/t1/` 作为审计与复用工具，不适用「删除未收口可执行实现」条款——删除将使冻结结论不可复现）；
  - ③ **P7b 范围 = T2.5 + T4 + T5 + T6（4.75 单元）、先 T2.5 后 T4**：T2.5（A 逐日信号再生/相位目标/原始意图预检，0.75）是 T4 的强依赖且属 A 线任务，不随 B0 冻结取消；
  - B0 线 T2（1.50）+ T3（1.25）**不再发生**（回收 2.75 单元），P7 已用 T0.5 1.00 + T1 1.25。
  - P7b 结论域 `pass / fail / incomplete`（无 frozen），**通过不构成 B 区转正**（B 区升 A 仍须 `netting_freeze` §8 历史复核 + 用户显式裁决）。
  - 任务书 `docs/plans/v2/p7_t25_prompt_20261111.md`。
- **作者自决边界（v0.209.79，2026-11-12 用户裁决「都按推荐来」并纠正过度上报）**：以下三类**作者自决**、
  在证据/manifest/文档留痕即可，不再逐次请示——① 结构上不能影响信号域的输入漂移（例：`clean/stock_basic.parquet`
  刷新新增的 132 行 `list_date > 20260105`，且已有锚分数 1,747/1,747 逐位一致作佐证）；② 不改变数值路径的
  静态检查整改（提取式重构、格式化），登记 `source_digest` 变化即可（例：T1 `matching.py::match_one_day` 拆分）；
  ③ 证据根代际重取（新 run ID）与文档数字校正。**仍须上报的只有四类**：改冻结参数 / 改口径 /
  触碰冻结证据（B0、锚批次）/ 需要新预算或新 prereg。用户明确要求：不要为不影响大局的小调整反复请示。
- **P7 T6 已闭环（v0.210.1，2026-11-13；两位独立评审 3 轮 + 外部专家 Codex 4×P2 整改后复审）**：两臂运行 / 绩效 / 三连指标经济裁定落码
  `scripts/v2_p7/t6/`（十三件：`calibration` `params` `arms` `daily` `metrics` `noise` `verdict` `golden`
  `gates` `artifacts` `runner` `verify` `run_t6`），**只读复用** T4/T5 宿主与唯一入口，不改上游语义。
  ① §6.2 判据**运行前预登记**（δ_TR=0.50pp、δ_MDD=0.50pp、δ_cagr=0.10pp、δ_vol=0.50pp；配对 stationary
  bootstrap（几何块长、均值 20）/B=4000/seed=42；越带 ≡ |Δ|≥δ 且 95% 区间不含 0），`criteria_digest = a3a7fd95…`
  在 r1–r6 全等。
  ② 噪声带与唯一入口**同源**：全序列算 TR/MDD/cagr、同折掩码算 vol/sharpe、cagr 指数用入口交易日数 1,731；
  落盘 `bias`/`mde`/`mde_over_delta`（C1 的 mde 2.81pp = 5.63×δ，统计腿主导，登记为功效限制）；
  抽样实现与预登记同名（`method_matches_preregistration=true`，C6-02 前为定长环形块）。
  ③ 新增只读校验器 `verify.py` 接入 G4（`artifact_recompute`）：从落盘 parquet 重算 NAV/链式/年化/费用/换手/
  配对差与归因/分月分年与 C5 三项/噪声带/预登记摘要，差异全 0.0；缺它 G4 直接失败。
  ④ 结果：ΔTR=+0.2248pp、ΔMaxDD=+0.0160pp、Δcagr=+0.0134pp、Δvol=+0.00137pp（方向相反）、Δfee=−200.28 元、
  Δturnover=−0.2228、分年同号 5 正/3 负/1 零=0.625；**`verdict = inconclusive`**（C4 通过但只表示「差异不由费用解释」，
  费用仅解释 8.9%）。证据根 `data/paper_shadow/p7_testbed/p7_t6_20261113_r6/`（12 件产物、264.9s、门 7/7；
  `_r5` 为 C6 整改前历史根）。G5 已合取两臂两次运行的 `replay`/`restart` 自检（缺失/未执行/不一致即失败）。
  ⑤ 双评审 + 外部专家闭环（用户 2026-11-13 授权）：reviewer1 绩效/可复算 5×P2+5×P3、reviewer2 因果/边界
  2×P1+4×P2+6×P3（3 轮，双方同意闭环）；外部专家 Codex 4×P2（G5 自检漏检、抽样机制偏离预登记、回撤费用分母、
  毛利未加回费用）**全部整改**并重取 r6（回撤费用占比 10.39%→4.87%、费用占毛利 10.29%→9.33%）。凡"改判据即事后
  改预登记"的意见一律不改预登记，改为实现修复或书面登记限制（5 条代码加固项列下一轮）。
  外部 Codex **复审通过**（2026-11-13 18:50，4×P2 全关闭、无新增 P1/P2，另 2 处报告勘误 P3 已更正：
  sharpe 带放大 100 倍、C1 中点差 0.021→0.209pp）；作者自建内部复核另提 3 条 P3 登记为下一轮加固
  （**非外部意见**，归档 `author_recheck_internal_r2_20261113.md`）。全量回归 **6304 passed / 0 failed**（35:57）。
  **闭合程序缺口已登记（§9.16）**：提交 `0b3b313`（18:54）早于读取外部复审件（18:50），结论一致但流程不合规。
  收口报告 `docs/reports/p7_t6_closure_20261113.md`；评审与处置 `docs/review/v2_p7_t6/`。
  **边界：`alpha_consumed=true` 但 `verdict` 只对本窗口机械与费用口径成立；不构成 P7 出口、B 区转正、
  生产多袖、前向/日历验证或实盘可用结论（P7 出口由用户裁决）。**
  收口提交（F13 第二段）：`0b3b313`（T1~T6 一次收口，89 件/+35,753 行；T0.5 已由 `54d9451` 独立生效），
  提交后工作树干净、未推送；证据根与收口报告按 `.gitignore` 只存本地。
- **P7 T5 已闭环（v0.209.96，2026-11-13；外部专家第 4 轮复审通过）**：原始需求 / 配额 / 日内净额 / 借用会计 / 召回与死局落码
  `scripts/v2_p7/t5/`（十六件：`params` `quota` `borrow` `credit` `recall` `state` `runstate` `denials`
  `host` `restart` `scenarios` `checks` `artifacts` `runner` `run_t5` `errors`）。① 日内顺序写死：`G` → `ρG`
  （不改写逐袖归一化权重）→ 约束/整手 → **预净额计划（零副作用）** → `cash_open + 本日 L` 背书 → 授权后
  **最终净额** → 仅净市场卖出 → 内部转账与净市场买入 → 一次结算；`G` 取 T2.5 `targets/daily_{arm}.parquet.target_notional`
  （账户级 = Σ相位，`(ρ_V20, ρ_V10) = (0.7, 0.3)` 为资本份额）。② 授权 `A ≤ min(D, R+L)` 且 `A+Fee ≤ cash_open+L`，
  `credit_outstanding` 不参与、`L` 有符号且只入账一次（`ΣL=0 ⇒ ΣA ≤ ΣR`）。③ 借用 FIFO lot + 部分归还 + T+1 召回；
  到期未还**永久** `deadlocked`，自然卖出只记 `late_recovery`（无被动卖出路径）；`Σ credit = 0` 精确、本金逐笔对消、
  本金转移零 P&L；`cash_i + credit_i ≥ 0` **逐日硬门**（CD-2 的 T5 归属）。④ 状态信封 `p7_t5_state/v1`（与
  `p7_t4_state/v2` 隔离），credit 台账在 `resume_state.credit_state` 与账本**同一次提交**校验；兼容视图仍为 T4 三键。
  ⑤ **T4 兼容门**：`credit=off & quota=off` 与 r31 全窗 1,745 日逐位一致（daily 1,745 / trades 3,269 / conservation 5,578 /
  fees 4,384 全等，终态 `state_digest` 相等）；VV-H 与「同配额禁 credit」参照独立重跑全等。证据根
  `data/paper_shadow/p7_testbed/p7_t5_20261113_r13/`（250.5s、14 类门全过、构造例 11/11、定向 42 passed、复杂度新增硬超限 0；闭环后全量回归 **6276 passed / 0 failed**（35:56））。
  ⑥ 双评审闭环（用户 2026-11-13 授权）：A 会计/守恒 1×P1+5×P2+4×P3、B 生命周期/风险 1×P1+2×P2+10×P3；整改 R1 已
  19 条修复、4 条部分接受；外部专家（Codex）四轮 2×P1+6×P2、1×P1+5×P2、3×P2 共 **17/17 全部整改并复核关闭**
  （袖级 credit 权威序列按冻结口径且无跨日状态、到期归还预留、原始需求口径、拒绝按最终量、实际 L 重验、
  逐臂价源硬门、身份重采、合成替代续跑入硬门），**第 4 轮复审通过（阻断项全部关闭，无新增 P1/P2）**。收口报告 `docs/reports/p7_t5_closure_20261113.md`；
  评审与处置 `docs/review/v2_p7_t5/`。**边界：`alpha_consumed=false`、`verdict=null`，不构成 B 区转正或前向/日历验证通过；
  T6 两臂运行与绩效仍须另行授权。**
- **P7 T4 已收口（v0.209.89，2026-11-13）**：P7 专用生命周期 / 价源 / 双口径 / 状态落码
  `scripts/v2_p7/t4/`（十一件：`params` `fees` `netting` `price` `state` `ledger` `dual` `scenarios`
  `host` `restart` `runner` + 入口 `run_t4.py`），**不改** `src/lazybull/v2/**` 受审面。口径：
  ① 预净额**零副作用**，S2/S3 净额与顺延资格只归净方向袖，S4 剩余意图**日终作废**，S5 残差 = 原意图 −
  实际分得，残差只承载未成交部分 ⇒ 次日重净额**不重复抵消**（`original = offset + filled + voided + carry`
  逐意图恒等，r31 5,578 行 / 0 违例；跨日 5,150 意图 / 0 违例）；② 成交价只认真实 T+1 开盘（缺失/为 0/停牌/反向涨跌停逐项登记，
  **禁止回退当日收盘**），估值按「当日价 → 最后已知价 → 买入价」共享解析并逐股记来源，**缓存估值不得
  完成 B1 转账**；③ Q3=A：S5 `f_i = F·a_i/A` + 终端袖 `(a_i 降序, sleeve_id 升序)` 一次闭合，
  S4 走受审 `allocate_shares`（Q18）+ F25 §5 同公式瀑布（受审 `allocate_fees` 在真实数据上因 1 ulp 尾差
  拒绝，**未改受审件**，另加差分回归），独立费用按 `(sleeve, 日, 股票, 方向)` 聚合只计一次；
  ④ **S4 股数分摊 = 冻结 Q18**：基数取原始买入意图（零资金袖保留在分母），向量不可行时
  **降低物理 Q**（整手步长）重算，**不做落地后重分配**，Q=0 即不成交（r31 557 笔逐笔等于受审
  `allocate_shares`，0 笔不符；trades 落 `intent_shares` + `shares` 供逐股复算）；
  ⑤ 行情/日历身份覆盖**宿主全窗 1,745 日**（含 runoff），与上游 `input_identity.clean_daily.digest`
  （`806ea4fd…`）对账，漂移未显式接受即 `ParamsError`，身份纳入 `params_digest`，
  执行前后重采一致才发布；⑥ **P7 专用版本化状态信封**（`p7_t4_state/v2`，不改 P4 `EngineState`）
  幂等键 + generation 同代提交，同一提交把账本与续跑态（价源缓存/禁买/序号）**一起**校验；
  `restore_from` 由信封（先做 JSON 往返）还原原代际 + 幂等历史 + 双口径 + 费用累计，
  `restart.audit_restarts` 用新宿主**连续续跑 3 日**逐日比对账本/费用/NAV/账本投影行，
  覆盖停牌中重启与顺延残差（r31 5 检查点，代际 142/336/872/1570/1744 逐一还原、四维全 true）；
  禁买态本 run 未真实触发（`E_i > 0`），由**同一信封注入探针**覆盖（20250521 检查点：
  基线 v10 买入 116,653 股 → 注入禁买后 0 股）+ 隔离用例；⑦ 自然实例逐笔复算 S1 **0** / S2 20 / S3 56 / S4 695 / S5 695 /
  S6 2,218 与 T2.5 逐项一致，**11 条构造例**全过（标 `synthetic` / `constructed_on_history`）。
  证据 `data/paper_shadow/p7_testbed/p7_t4_20261112_r31/`（54.9s，8 道门全过；物理现金最低
  **+20.224366200979375 元、0 负日**；逐袖 `min_sleeve_cash = +0.3147 元`、负现金日 0；
  `source_digest = fdbe003e…`，`params_digest = d6458af7…`）；
  `r1`~`r30` 为同会话迭代代际，只读保留；受审旧面 17 件 SHA 登记，`order_chain.py` /
  `virtual_native_engine.py` 与 P6.5 T5 旧证据源码 SHA **逐字节一致**。
  **评审历史（2026-11-12）**：A 3 轮 / B 2 轮 25 条意见全部整改；Codex 三轮（首轮新增 1×P1、
  复审 1 仍不通过、复审 2 剩 3×P2）。**C4-01（物理透支）已修**：内部转账按买方袖自有现金限额 +
  `物理现金 ≥ 0` 硬门；**C4-R1-01（抵消截断后卖方退出）已修**：资金落定后重建市场腿，未完成抵消的卖出
  回到市场腿，仍有底仓时保留顺延而非作废。**C4-02/03/04 见上文口径 ④⑤⑥**（复审 2 的三条 P2）。
  **两处口径偏差已由用户于 2026-11-12 裁决并落入契约 P7 注记（`contract_deviations` 标 `resolved_by_user`）**：
  **CD-1** 终端费用不闭合改「**精度容差**」——逐事件 `100 ulp(F)` 内视为闭合（298 元量级约 `5.7e-12` 元；物理费用取 `Σf_i`，
  `Σ cash_i ≡ 物理现金` 仍精确，不产生未分配余额），**超出 100 ulp 仍拒绝**，全窗硬门 `1e-9` 元；
  **CD-2** 逐袖 `cash_i` 可为负，逐袖非负门归 T5
  （`Σcash ≡ 物理现金` 仍逐日校验，`E_i ≤ 0` 禁新增买入）。
  **C4-02 的机械副作用（不作经济结论）**：降 Q ⇒ 市场买入 26.14M → 23.60M 股、S4 剩余日终作废
  3.73M → 6.21M 股、S5「无持仓」作废 6.10M → 8.60M 股（计划退出按原意图登记，持仓不足属既有
  `exit_schedule_from_plan` 边界语义）；**上一轮「无 credit 时净额化用不起来」的推断已撤回**。
  **边界**：T4 无借用/配额，逐袖现金约束残差按日终作废（授权/借用归 T5）；
  `alpha_consumed=false`，不产生任何 pass/fail 经济判定，B 区未转正。**仓库卫生**：按 §7.6 修复
  `sw_industry_pit` 未被 import 的既有失败（`src/lazybull/data/__init__.py` 包级注册 + 基线 fixture 同步，
  notin 保持 225）。**评审闭环（2026-11-13）**：Codex 复审 3 判定**通过**——C4-02/03/04 三项 P2
  全部关闭、既有已关闭项保持关闭、**无新增 P1/P2**；两项不阻断的文字勘误（C4-02 隔离例实为
  `Q=2,700 / 2,025 / 675`；CD-1 残句改「超出 100 ulp 仍拒绝」）已同步，未改任何数值阈值。
  **状态：T4 已收口**（定向 78 passed；**全量 pytest 6,234 passed / 0 failed，2,136.31s**，
  详见 `docs/reports/p7_t4_closure_20261112.md` §11）；收口提交待用户明确指示。
  回应 `docs/review/v2_p7_t4/p7_t4_author_response_codex_r3_20261112.md`，
  收口报告 `docs/reports/p7_t4_closure_20261112.md`。
- **P7 T2.5 已收口（v0.209.82，2026-11-12）**：四轮评审（首轮 2×P1+4×P2 → 复审1 2×P1+2×P2+1×P3 →
  复审2 1×P1+2×P2 → 复审3 3×P2 → **复审4 通过**，另附 3 项非阻断维护意见）全部整改完毕。
  收口证据 `data/paper_shadow/p7_testbed/p7_t25_hk_20261112_r6/`（56 件 / 484.2s）；
  工作区 `source_digest=7aa31670…` 与测试 SHA `844f5360…` 均与复审 4 记录**逐字节一致**。
  结果：S1 **0** / S2 20 / S3 56 / S4 695 / S5 695 / S6 2,218，机械栏 `observed_with_registered_gap`
  （S1 缺口按用户裁决登记，S2~S5 缺位仍阻断）；定向 37 passed、**全量 pytest 6,153 passed / 3 failed**
  （1 项本轮 CHANGELOG 顺序已修并复核，余 2 项为 `src/lazybull/data/sw_industry_pit.py` 未被 import 的
  **既有跨 task 失败**，修它需动 `src/**` 会移动已批准 digest，故登记不修）、flake8/black/isort 与复杂度双口径 exit=0。**T4~T6 未启动**（启动需授权 + 预算重核）；B 区未转正、
  `src/lazybull/**` 零改动、`alpha_consumed=false`。三项维护意见（测试样本编号 S00→S01、
  `no_valid_open` 原因细分、`intent_precheck` 顶部注释）**登记为 backlog，收口时未改**以保证 digest 不变。
  收口报告 `docs/reports/p7_t25_closure_20261112.md`，结果报告 `docs/reports/p7_t25_result_20261111.md`。
- 原记录（P7 T2.5，v0.209.80，2026-11-12 复审 2 整改后以新 run `_r4` 重取）：C1/C2/C3 已修——
  ① **权重在信号日 T 定死**（`sleeve_weights` 写入计划行 `weight`），执行日 NAV 只用开盘已知量
  （现金 + 当日卖出回款 + 存量持仓按当日 open 计值），不再读执行日 close；② 方差窗口改**逐股取样**
  （先剔缺失日再取最近 60 行，与内核 `estimate_stock_variance` 同义）；③ README 代际与 `--resume` 示例更正。
  **结果变化**：因果修正后 **S1 由 1 变 0**；按**用户 2026-11-12 裁决** S1 不作阻断项
  （`NON_BLOCKING_SCENARIOS=("S1",)`），登记 `observed_with_registered_gap`、**机械线 T4~T6 继续**，S1 由构造黄金例覆盖。
  证据 `p7_t25_hk_20261112_r6`（56 件 / 484.2s / digest `7aa31670`），硬门全过。作者回应
  `docs/review/v2_p7_t25/p7_t25_author_response_r3_20261112.md`。
- 原记录（v0.209.78，复审 1 整改）：用户裁决「接入 half-Kelly」「修 T1 复杂度」已执行——
  ① 基准袖 sizing 改为冻结 `half_kelly`（`compute_kelly_weights(half) → cap_and_normalize_weights(0.15/本批比例)`，
  预算 = 袖 NAV × 本批比例 × 权重，波动窗 60 日 close_adj），**此前「half-Kelly 后 S1 必然归零」的说法作废**，
  实测 S1=1 / S2=19 / S3=56（反向 76 笔）、S4/S5 695、S6 2,218，`observed`；
  ② 输入身份提到打分前并并入 `params_digest`，元数据（trade_cal / stock_basic）纳入冻结比对与发布门，
  新增显式接受机制（`accept_input_drift.json` / `--accept-input-drift` / `P7_T25_ACCEPT_DRIFT`）；
  ③ 新 run ID `p7_t25_hk_20261112_r3`，完成根只读、发布门通过后才落盘；v1/v2 旧证据因同 ID 重取已被覆盖、无备份，已在报告 §9 如实登记；
  ④ 目标比较器改严格位相等（dtype + 整型精确 + 浮点位）；⑤ T1 `matching.py::match_one_day` 拆分至合规（mccabe 13 → ≤12），
  合并口径恢复 exit=0，T1 `source_digest` 变化已登记。作者回应 `docs/review/v2_p7_t25/p7_t25_author_response_r2_20261112.md`。
- 原记录（v0.209.77）：处置见
  `docs/review/v2_p7_t25/p7_t25_author_response_20261112.md`（2×P1+4×P2）。已修：续跑身份核验（折号/模型/参数/代码/
  分片 SHA/缺件）+ 六类硬失败发布门（不写汇总件与 manifest）、资金诊断同一时点（`raw_demand_mean` 11847/6246）、
  目标层 6 帧全字段逐位重放、本 run 输入内容身份（cs_train 1725 + clean/daily 1745 = 3470 件对冻结清单 0 不一致）。
  **待裁决 P1**：基准袖 sizing 仍为等权代理（锚为 half-Kelly），manifest `params.sizing_basis` 已登记，
  股数级数字只作量级；接入 half-Kelly 后 S1 将结构性归零。**未修**：复杂度合并口径 exit=1 源自
  `scripts/v2_p7/t1/matching.py::match_one_day`（T1 文件，修会改 T1 证据 source_digest，待裁决）。
  原记录：A 逐日信号再生 / 相位目标 / 原始意图预检落码于
  - `scripts/v2_p7/t25/`（六件 + 试点夹具），证据根同上（重取后 56 件、446.1s）。
  - 口径 = 信号域 1,725 日（14 折 test 域并集）、v24008~v24021 逐折切换、持有 20 日 / 2 批 / 相位 10 日；
  - 目标层复用内核 `signal_execution` 选择逻辑，`src/lazybull/**` 未改；
  - 逐位重放 3 折 × 3 日零差、折界 26 处承接、runoff 30 条右删失 0。
  - **用户裁决（2026-11-11）**：对手袖是**构造对手盘**，其参数可设计，真实性只约束信号/分数/价格/持仓/日历/整手；
  - 据此对手袖由 top_n=20+300k 改为 top_n=10+350k（单槽名义对齐 35k），偏离在 manifest 逐条登记。
  - **结果**：S1 16 / S2 26 / S3 34（反向 76 笔）、S4 695 / S5 695，`natural_observations=observed`；
  - 冻结口径原本仅 1 笔（相位偏移 = 分批间隔 ⇒ 平移退化，两袖持仓 1,690/1,740 天相同）。
  - **锚一致性已查清（不是缺陷）**：`attribution.pred_score` 语义为「**实际成交**股票在 `ranking_date` 当日的分数」——T+1 停牌顺延使 `actual_ts_code ≠ planned_ts_code`、补位阶段 `ranking_date` 晚于 `signal_date`；
  - 按 `(ranking_date, actual_ts_code)` 关联后 **1,747/1,747 逐位全等（max_abs_diff=0，其中 39 行为停牌顺延）**，折内计划把持仓钉在锚快照后 **175/175 一致、未解释 0**。
  - 口径已固化为 `signal_layer.compare_anchor_scores` + 单测；
  - 锚证据未改。报告 `docs/reports/p7_t25_result_20261111.md`。
  - 复审通过前只跑新增/定向回归。
- 行业输入升级契约（P7，v0.209.75，2026-11-12 用户裁决「可用」）：申万行业**历史归属**取申万宏源官网公开文件（0 元、无需采购），区间表 `data/clean/sw_industry_pit.parquet`（`in_date <= T < out_date`；版本由码表反查，`SW2014`/`SW2021`/`UNMAPPED`，其中 `UNMAPPED`＝pre-2014 旧码**计为已知**、仅限同码聚合）+ 码表 `sw_industry_code_table.parquet`。
  - T1 经 `--industry-source {snapshot,pit}` 切换，**默认 `snapshot` 且须与 r2 行为等价**，禁止就地替换。
  - r3（未知免罚）暴露仪器缺陷：`industry_gap` 对未知取 0，使 45 只无行业股被系统性优先选为对照（`302132.SZ` 出现率 2.83% vs 均匀 0.086%，33 倍）⇒ v2 协议改为**未知候选与未知事件均不可匹配**（r4）。
  - r4 六门全过（未知对 0/586,086、台账 0==排除 0、边界全幅 0pp、结构断言与 `validate_pit` ok）；
  - G1′（事件可匹配率）经 r2/r3/r4 三代均 90~92%、缺口来自停牌致协变量缺失，判**口径无效并剔除**（用户 2026-11-12 裁决）⇒ **行业输入判「可用」**。
  - r2/r3/r4 证据只读并列保留，**不得互相比净值差异**、不得称前向/日历验证通过、不构成 B 区转正；
  - 后续 prereg 引用 `docs/experiments/p7_industry_input_prereg_v2_20261111.md` §三 的 G2′~G7′，**不重新发明门槛**。
  - 残余照旧登记：借壳/重新上市 5 只、2012–2015 段回溯重写不可证伪、pre-2014 无名称。
- 文档归档规范（docs/ 目录组织，2026-10-01）：**docs/ 顶层禁止新增散文件**（仅保留三份根级治理文档：`roadmap.md` / `BREAKING_CHANGES.md` / `terminal_loss_risk_register.md`），一切文档按类别归入子目录：`contracts/`（v2 正式契约）、
  - `data/`（数据契约 / schema / 数据层调研 / PIT 审计）、`experiments/`（实验协议，跑前判据冻结类）、`guide/`（使用与技术指南）、`glossary/`（术语库）、`PR/`（历史开发过程记录，一次性 fix / summary / 迁移文档）、
  - `reports/`（研究结果报告：`*_wf_ab_result` / `*_factor_health` / `*_result` / `*_audit` / `*_reference` / probe）、
  - `plans/`（计划与预登记，本地 gitignore，按主题分子目录：v2（仅存历史工作稿备份 `backup/`，方案与协议已单文件制并入 contracts） / data_families / terminal_loss / stock_selection / per_stock_exit / exploration）、
  - `review/`（检视评审，本地 gitignore，append-only，**按阶段 / 主题建子目录、根下禁散文件**，命名与处置规则见「检视意见文档契约」）；
  - 新类别先建子目录并在本条登记。
  - **移动 / 重命名文档必须全仓同步引用**：含 `CHANGELOG.md` 历史条目、`README.md`、`AGENTS.md`；
  - `CLAUDE.md` / `.github/copilot-instructions.md` 为本地薄指路、代码注释与 docstring（src / scripts / tests）、文档内部互引（**含 `docs/review/**` 既有评审正文内的路径引用**——随迁移同步修订，意见内容仍 append-only）；
  - **仅两类历史归档不回改**——`data/reports/**` 产物快照、`data/ledger/**` 假设台账（append-only，唯一写入口 `PanelDataStore`）；
  - 验证必须用终端全量扫描（VS Code 搜索会漏 `.github` 与本地忽略文件）。

- 数据完备性判据契约（v0.209.67，2026-11-11 用户裁决；**反例入库**）：**任何数据类验收门禁止使用「100% / 零缺失 / 全命中」作为通过条件**——数据类判据只能约束绝大多数，并为极少数例外立规矩。
  - 反例：P7 行业 PIT 讨论曾把「六股全部已知」当作行业变量可用门；
  - 实测即使取回申万官方历史分类（股票-日已知 99.92% / 组级 99.52%），仍必然残留（北交所代码段变更、借壳与重新上市旧归属缺失），按 100% 口径该输入**永远不可用**，等于契约自杀；
  - 而 467/97,503 组排除对行业一致率的影响上界仅 **0.48pp**，不足 MDE（12pp）的 1/25，物理上不可能改变裁决。
  - 规矩：① 数据门一律三件套 = **覆盖门（阈值）+ 排除台账（可审计）+ 边界敏感性（两端重算）**；
  - ② 覆盖门阈值由实测反推并写入 prereg，**排除率必须 ≤ MDE/10**（当前 12pp ⇒ ≤1.2pp），余量不足两倍视为无余量；
  - 放宽须**用户显式裁决并登记**（已登记例外：P7 行业输入 G4 = **1.5%**，2026-11-11，见 `docs/experiments/p7_industry_input_prereg_20261111.md`），禁止实现方自行放宽；
  - ③ 排除逐条入台账 `*_exclusion_ledger.parquet`（`reason` 枚举 + `fixable`），**台账行数 == 排除计数**（单测锁定），随证据冻结；
  - ④ 边界敏感性 = 排除样本按「全部满足 / 全部违反」两端重算主判据，要求**符号一致且幅度差 ≤ MDE/4**；
  - ⑤ **`unresolved`（口径不明、无法归因 ⇒ 冻结）与 `excluded`（口径明确、已披露、已做边界 ⇒ 放行）必须区分**，禁止用前者吸收后者，也禁止以「再找数据 / 再放宽」的循环替代裁决；
  - ⑥ **禁止把「可用性」（能否计算）与「一致性」（是否同值）混为一个门**——P7 行业实测六股全已知 99.52% 但六股同属一级行业仅 4.07%，二者是不同问题。

- **只许否决的筛查门不消费 α 契约（P7 P-1 重开，v0.210.2，2026-11-13 用户裁决）**：对**不能产出放行结论**的筛查门（当前唯一实例 = P7 P-1），允许其**不消费准入 α**（α=0.05 全额留至 T2/T3 组合级裁决）。
  - 三条限制缺一不可：
  - ① 每次否决（`negative`）必须入台账新类型 `p1_conclusion`（记 `reason` / 包络 / 功效 / 校准状态），**不动 α**；
  - ② 本条**只适用于不能产出放行结论的门**，**禁止其他阶段援引**；
  - ③ 若该门日后被允许放行，立即补扣 α 并另立 prereg。
  - 判定语汇只有 `continue` / `continue + 限制` / `negative`；
  - `negative` 须「包络上界 < 0 且负向功效 ≥80%」。
  - **禁止回归**：零缺失硬门、90% 覆盖放行门、`stop_capacity`、把 `unbounded` 改名后默认放行。
- **δ_e 不跨层注记（P7 P-1 重开，v0.210.2，2026-11-13）**：`δ_e = 18.908bp`（佣金 1.954bp×2 + 印花税 5bp + 滑点 5bp×2）**只属 O2（每事件）的经济解释**，不作判定门槛，**不得跨层**用于 O1 容量读数或 O3 组合级准入；
  - `Δ = 10bp` 是负向功效的**备择距离**，与 δ_e 不同名、不互换、不跨层。
  - O3 沿用架构既有准入（E1~E4 + 独立夏普区间 + 与 A 相关上界 <0.3 + 容量），**不新增年化门槛、不设 bp/轮**。
  - P-1 的机器预期平价损耗 `r_flat = (1−b)/(1+a) − 1` 由冻结费率运行时计算（当前 `a=0.0006954`、`b=0.0011954`、`r_flat≈−18.8948605bp`）；
  - 文中 `−18.8949bp` 只作显示，容差分层 = 独立公式 1e-12 / 同函数同输入重放 0 / M2 反解 1e-9。
- **B0 停投登记与 P7 预算实况（v0.210.6，2026-11-14 用户裁决；架构 F28 / 台账 F9）**：
  - ① 台账新增 `kind=research_decision`（`decision=stop_new_investment`，`alpha_consumed` 恒 false），**资源决定与统计结论分层**——B0 同时存在 `p1_conclusion(continue_limited)` 与 `research_decision(stop_new_investment)`，禁止用 `superseded_not_estimable` 或 `conclusion/terminated` 冒充停投，也禁止宣称经济失败；
  - ② P7 预算实况：`budget_ledger` 仅回填 T0.5（2.00 单元 / 1.50h），T1~T6 实耗为 `null`；
  - 证据根机器可核 ≈4.44h、含 T0.5 与全量回归 ≈7.7h；
  - 编码账面余额仅 0.00~0.35 单元，按 T2.5/T4/T6 已明示超支重建为负 ⇒ **新候选预算须用户另批，不得按 9.75 线性相减**；
  - ③ P7 证据根只读目前为规范约束（原子发布 + manifest SHA + 禁覆盖），**无 OS 只读属性**，登记为治理缺口。
- **P7 P-1 重开（v0.210.2，2026-11-13）**：方案层 v0.5 已通过第五轮复审（SHA `96928cba…`，无未关闭 P1/P2），预登记正文 = `docs/experiments/p7_p1_prereg_20261113.md`，机器件 = `data/frozen_reference/v2_p7/p7_p1r_20261113_r1/prereg/p7_p1_prereg_v1.json`。
  - P-1 为**只许否决的筛查门**，经济准入在 T2/T3；
  - 主基准 = 申万二级行业等权（PIT），名单 T 日冻结、按事件实际入场日建仓；
  - 识别界 = **完整策略路径可行集上的同期净残存极值**（退出不设 60/90 日上限；任一未覆盖分支 ⇒ `unbounded` ⇒ 继续但不否决）；
  - 校准两层（机械核验 / 净残存 DGP 200 套）。
  - 旧台账条目 `B0-composite-20261111` 记 `not_estimable`（append-only，非经济失败退役）；
  - `r2/r3/r4` 只读保留、不可比。
  - 预登记本身不构成任何放行结论。

---

- **P7经营月报经济预筛（v0.211.4，2026-11-16，用户授权研究）**：固定顺丰/韵达/申通/圆通，
  月报同口径量价同比双正、初始20%独立资金、100万/200万元实际现金账户；现金与行业等权
  对照、未知输入及分红压力均运行前冻结。用户本轮不设收益/回撤硬门槛，不沿用旧实验判据。
  原始预登记 `docs/experiments/p7_operating_monthly_economic_prereg_20261116.md` 保持不变；
  已知锁股整单退出沿原生队列顺延、顺丰20241107分红组件/合计去重分别有独立实施/输入补充。
  仅本轮研究适配器和全域副本生效，旧桥/生产raw/生产策略不改。F29正式准入未评价，
  不以本轮读数重开B0/C1/IDX-IN300，不宣称前向或真实日历验证。
  **经济预筛已完成**：r3四个A账户、十个B交易账户完整；信号组合年化13.98%/14.05%、
  回撤28.80%/28.84%，现金对照年化14.07%/14.14%、回撤28.96%/28.98%；后段现金两指标更好。
  本条固定规则建议暂不推进，不据此宣布整个月报家族失败；没有按收益改阈值或开启新臂。
  结果 `docs/reports/p7_operating_monthly_economic_result_20261116.md`；158项定向通过，数据费0元。

- **涤纶价差研究（v0.211.5，2026-11-16）**：用户授权继续补齐历史并推进经济预筛，取消上一轮
  10–15分钟停止线。固定两股、月初三个月价差改善规则在读取候选股票收益前登记于
  `docs/experiments/p7_polyester_economic_prereg_20261116.md`。旧月报公开入口保持四槽，
  研究账户内部槽数参数默认4，新涤纶入口显式2槽；生产不变。A只继承旧冻结真实资金账户，
  旧A与新B方法身份分开。来源断点、缺失和推断口径明确留痕，不将资料覆盖或点估计当P7准入。
  **经济预筛完成，保留候选**：100万/200万主组合年化15.36%/15.43%、回撤24.78%/24.81%，
  较原A年化少约1pp、回撤少约7pp，优于同资金现金/两股等权对照。严格来源回撤改善仍在、
  收益优势缩小；信息延迟5日接近现金对照，不能宣称稳健或未来成功概率。107定向通过，
  正式run124.127秒、数据采购0元；`docs/reports/p7_polyester_economic_result_20261116.md`。
  原预登记与收益读取前来源补充保持冻结，F29正式准入未评价，生产不变。

- **涤纶时点与准入前置诊断（v0.211.6，2026-11-16）**：用户在经济预筛后授权继续核资料。
  范围 `docs/experiments/p7_polyester_timing_scope_20261116.md`；旧经济包只读，新证据根为
  `data/reports/p7_polyester_timing_20261116/`。只归因已冻结main/delay5路径，不新增参数搜索。
  观测日、报告日、上架时间和当前下载时间分别保留，下载时重新封装不等于历史价格修订。
  F29型II完整门校准与独立验证未完成，正式入口仍拒绝risk_adjusted；历史经济预筛不得升格。
  当前账户仅覆盖冻结三崩盘窗中的2022窗；2015/2018缺记录不能补成零仓位或删窗。
  2022输入缺失影响仓位读数，不能把未知留现金推断为经营信号变差或完整经济失败。
  诊断r2已闭合：73月换最近月报价，20月改决定，其中18月双方已知反转；未发现旧报价
  日期处理的具体前视错误。29项定向通过，数据费0元，结果
  `docs/reports/p7_polyester_timing_result_20261116.md`；付费样例先按
  `docs/experiments/p7_polyester_data_acceptance_20261116.md`验收，当前未采购、无未来成功概率结论。

- **生猪饲料比研究（v0.211.7，2026-11-16）**：用户已发涤纶API询价并授权并行下一探索。
  固定牧原/温氏两股、月初四月猪料比改善规则，初始A80/B20独立现金；收益读取前规格及
  来源冻结于`docs/experiments/p7_hog_economic_prereg_20261116.md`和
  `docs/experiments/p7_hog_source_selection_20261116.md`。农业农村部官方原件363条，
  91月80已知/37开仓/11未知；2020五个月缺报及月内漏报未排除，经济证据因此降格。
  100万/200万主组合年化14.74%/14.78%、回撤28.25%/28.34%；相对现金只多约0.67/0.64pp
  年化、回撤少0.71/0.64pp，延迟5日回撤优势消失；未知全开是压力情景，不替换主规则。
  **保留低优先级备选，暂不推进正式P7开发**；不据本结果终结整个养殖方向或追加参数搜索。
  正式run116.147秒、采购0元、130项定向通过，复杂度基线不扩；F29准入未评价，生产不变。
  结果：`docs/reports/p7_hog_economic_result_20261116.md`；不宣称未来成功概率或前向验证。

## 6. 技术栈

| 类别 | 库 |
|---|---|
| ML | XGBoost ^3.4、scikit-learn ^1.6、scipy ^1.13、joblib |
| 数据 | pandas ^3.0、numpy ^2.0、pyarrow ^21（Parquet 分区存储） |
| 数据源 | tushare、akshare、efinance |
| 配置/日志 | PyYAML、python-dotenv、loguru |
| 其他 | tqdm、dingtalk-stream（钉钉机器人）、psutil、gpiod（Linux 树莓派显示，平台标记依赖） |
| 开发 | pytest ^7.2、pytest-cov、black、flake8、isort |

---

## 7. 开发规范

### 7.1 代码风格
- 遵循 PEP 8。
- 行宽 100（black --line-length=100）。
- import 排序：isort --profile=black --line-length=100。
- 注释和文档统一中文。

### 7.2 类型提示
- 强制使用 Type Hints。
- 复杂类型示例：Optional[int]、Tuple[pd.DataFrame, int]、Dict[str, float]。

### 7.3 错误处理
- 捕获具体异常，禁止空 except。
- 缺失数据优雅降级（返回 NaN）。
- 错误信息必须包含上下文。

### 7.4 日志
- 统一使用 loguru。
- 支持级别控制与文件轮转。
- 按模块绑定 logger。
- WF 命令行的终端日志统一由 `common/logger.py::setup_logger` 配置，只输出 INFO 及以上级别，格式为时间和正文。

### 7.5 数据处理
- 时间序列与截面使用 DataFrame。
- 缓存优先使用字典（如 market_state cache）。
- 并行处理使用 joblib。

### 7.6 测试
- 新增或修改功能必须同步新增或修改测试。
- 提交前跑通相关测试。
- 测试不得依赖真实配置与真实数据；fixture（`tests/conftest.py`）提供 mock 配置与数据，不污染工作区。
- **错误/告警即时修复（硬契约，用户裁决 2026-10-17；2026-12-25 扩为错误+告警）**：
  任何时刻、任何场景（修改、检视、评审、新开发、例行验证、增/删/改后等）发现代码出现
  **错误或告警**（含测试不通过、flake8/lint、类型检查、复杂度门禁、运行期告警等），
  **无论是否自己引入**，都必须**立即启动修复且优先于当前任务推进**，禁止拖延、搁置或
  留待后续任务；确属外部环境问题导致的失败，先隔离/修复环境因素，再复跑验证至全绿后
  方可继续原任务。
- **验收工具修复报备（v2 P3 T5 评审处置，2026-10-25）**：验收/判定执行中发现判定工具
  缺口时，修复前必须向用户报备定性（**工具缺口 vs 判据变更**）并留痕；修复后用**新 run ID**
  重取证据，保留原 FAIL/PASS 产物。**禁止作者单方**把判据变更按“工具缺口”自我豁免；
  判据级变更仍须走预登记/用户裁决。
- **复审期间禁止全量回归（用户裁决 2026-11-09，硬契约）**：处置评审 / 复审意见期间
  （**在拿到复审通过结论之前**）**禁止运行全量 pytest**——全量耗时过长会让用户干等；
  此时只允许跑新增 / 受影响测试与定点回归（含相关测试文件、flake8、复杂度双口径）。
  全量回归仅在复审通过、进入收口时执行；确需提前跑全量，必须先向用户报告预计时长并
  获得许可（按“干等”门槛处理），不得先跑后报。

### 7.7 临时文件与产物规范（项目共识，2026-09-14）
- 项目过程中生成的**所有临时文件**（诊断脚本、中间 CSV/Parquet、截图、一次性检查脚本等）
  一律放在仓库根的 **`temp/` 目录**下，不得散落在仓库根目录或其他业务目录。
- **所有临时 log 文件一律写入仓库根的 `logs/` 目录**（唯一入口 `common/config.py::get_logs_dir()`）：
  终端重定向输出、loguru `log_file`、一次性诊断脚本输出等，**禁止**写在仓库根或业务目录。
  `logs/` 已在 `.gitignore` 中整体忽略（仅保留 `logs/.gitkeep`），内容可随时清理，
  无需按正式产物归档；例外：设备端运行日志（树莓派 LCD 的 `/tmp/lazybull_lcd35/`）
  维持既有本地契约。
- `temp/` 已在 `.gitignore` 中整体忽略（仅保留 `temp/.gitkeep`）——即使如此，任务收尾仍必须**主动删除**临时文件。
- 命名建议：`temp/<用途>_<日期>.<ext>`（例：`temp/diag_2024h1_20260914.py`）、
  `logs/<用途>_<日期>.log`（例：`logs/gate_baseline_full_20260914.log`）；**需要保留的结论必须写进正式文档**
  （CHANGELOG / `docs/` / 本文件契约），不得只留在 `temp/` 或 `logs/`。
- 正式产物写各自归档目录（`data/models/**`、`data/walk_forward/**/archives/**`、`data/reports/**`），不得写进 `temp/`。
- 一次性脚本必须可删除而不影响复现：可复现的结论要么进测试，要么进正式脚本。

### 7.8 临时开发文件与复杂度豁免（v2 P3 T5 契约，2026-10-24）
- **临时开发文件**（项目结束后不会被最终项目使用的文件，**包含测试文件**）不受复杂度、
  函数契约约束；`tests/` 全量豁免。
- 阶段专用验收工具（`scripts/v2_p3/`、`scripts/v2_p3_pre/` 等，明确验收专用、不入生产链路）
  按临时开发文件处理；`src/lazybull/**` 与生产入口脚本**不在豁免范围**，复杂度/函数契约照常约束。
- 复杂度 hook 双口径：`--paths src/lazybull`（默认 351 文件）与
  `--paths src/lazybull scripts`（约 485 文件）均须 `exit=0`、新增硬超限 0、棘轮键零新增；
  基线 `scripts/check/complexity_baseline.json` **只缩不扩**。
- **复杂度即将超限必须重构（硬契约，2026-12-25 用户裁决）**：发现代码/文件/函数复杂度
  即将超限时，必须选择最优方式（优先重构，如提取函数、拆分模块）解决，**禁止**以 `# noqa`、
  豁免登记、改基线或规避检查等方式简单绕过。

### 7.9 全量回归执行经验（超时与假失败，2026-11-10 复盘）

全量 pytest 约 **5.9k~6.0k 项、耗时 35~37 分钟**（T4 实测 2123s / T5 实测 2205s）。
这是**已知长任务**，按下面口径执行，避免反复踩同一个坑：

1. **禁止前台直跑**：单次命令/工具的默认超时会把它判成失败（进程被杀或输出截断）。
   一律"**后台启动 + 日志重定向 + 轮询**"：Windows 用
   `Start-Process python -ArgumentList "-m","pytest","-q" -RedirectStandardOutput logs/xxx.log -PassThru`
   取 PID，再用 `Get-Process -Id <pid>` + `Start-Sleep` 每 10~15 分钟轮询；
   Linux 用 `nohup ... > logs/xxx.log 2>&1 &` + `ps` / `tail`。
2. **成败只看日志末行**：`N passed / M failed in ...`。
   **不得用管道（`| Select-String`、`| head`、`| tail`）的退出码判断 pytest 结果**——
   管道退出码是末端命令的；实测出现过"测试全绿但脚本 exit=1"与"过滤后误判失败"。
3. **禁止在跑全量前注入 `PYTHONIOENCODING=utf-8`**：会让按平台 locale 解码子进程输出的用例
   （`test_script_help_is_executable` 等）**假失败**。T4、T5 各踩一次，去掉即通过；
   需要 UTF-8 时只在**读日志**时指定编码，不要污染测试进程环境。
4. **先定向、后全量**：全量只用于收口取证；先跑新增/受影响文件与定点回归，绿了再进全量
   （`§7.6` 同时规定复审通过前不跑全量）。
5. **跑前清场**：确认没有其它 pytest、证据探针、并发脚本在跑（会争用 `temp/` 下的独立目录
   与 `data/` 下的产物根）；跑完检查 `temp/` 无残留。
6. **失败即修，不要盲目重跑**：被中断/中途报错时，先读已落盘的**部分日志**定位，修好再重跑；
   同一个坑重复重跑是纯浪费（单次 35 分钟）。
7. **留痕**：日志落 `logs/<阶段>_<用途>_<日期>.log`，验收用日志逐字保留（不做二次过滤）；
   收口报告写明本次是否踩坑、原因与处置（T4/T5 的假失败均按此登记）。

### 7.10 长任务的上下文预算与状态外部化（2026-11-12 复盘，T4 上下文耗尽事件）

**背景**：P7 T4 整改中，AI 把全部进度只留在对话上下文里，耗尽后无法自压缩（压缩是由用户
触发的会话操作，AI 没有对应工具），退化为"补丁匹配失败 → 重试 → 再失败"的空转，最终只能靠
人工重建交接。以下为强制口径，**T5/T6 及任何预计跨多轮工具调用的任务均适用**。

1. **开工即落盘任务状态文件**：`temp/<阶段>_<任务>_state_<日期>.md`。固定四栏——
   **已完成**（含证据根 / run_id / 关键结论）、**未完成**（含评审关闭条件）、
   **踩过的坑**（不可重复的错误）、**下一步**（可直接执行的命令或改动点）。
2. **更新时机**：每完成一项、每次重取证据、每次修改关键文件、每次接到新评审意见后各追加一行。
   宁可啰嗦，不可只在脑子里。**任务收尾按 §7.7 删除该文件，结论固化进收口报告。**
3. **主动报预算**：上下文使用过半时明确告知用户"已过半"；接近上限时**停止新增改动**，
   先把状态文件补全并给出交接词，**不得**在耗尽状态下继续试错。
4. **劣化信号即停手**：连续两次工具调用无实质产出（补丁片段不匹配、整段静默回滚、
   同一测试反复失败且无新假设），视为已进入劣化区，立即落盘 + 交接，不再重试变体。
5. **禁止用问句代替声明**：不得以"要不要继续？""你先看看这个数字？"掩盖自身预算耗尽；
   必须直说"我上下文快用完了，已落盘，这是交接词"。
6. **交接词要求**：新会话**只读该状态文件 + 最新评审文档 + 最新证据根**即可续跑，不必回溯长对话；
   必须写明当前证据根与 `source_digest`、哪些已闭合、哪些未闭合、以及不可重开的已裁决口径。
7. **控制读取量**：不重复读已读过的文件、不整篇复述评审文档、同类搜索先窄后宽；
   批量并行读、定点 `offset/limit`，避免把预算耗在搬运文本上。

### 7.11 长任务执行纪律（2026-11-22 裁决，CF-SPLIT a_006 双臂链中断事件）

预计 **>1 小时** 的长任务（训练链、全量回归、批量重建、长时间回测等）一律适用，与 §7.10 叠加生效：

1. **开工前报结束时刻**：启动前给出预计结束的**时刻**（"约 X 点 X 分结束"），不得只报时长；
   估算须写明依据（历史实测值或分段估算），运行中按实际进度滚动修正并同步状态文件。
2. **周期性监控**：任务运行期间必须周期性监控，防止中途崩溃无人知晓；监控周期**不小于 20 分钟**
   （可用后台看门狗脚本落盘告警 + 代理轮询抽查实现）；每次检查在状态文件追加一行读数。
3. **异常即修**：发现崩溃/异常立即定位、修复并续跑，不拖延、不空转；
   仅当异常本身需要用户决策（口径/裁决/预算类）时才停下报批，报批须按四段式自解释。
   修复动作与结论同步落盘状态文件。

---

## 8. 常用命令

### 8.1 环境安装

```bash
poetry install
# 或
pip install -r requirements.txt
```

### 8.2 运行脚本

```bash
# 数据下载（存在即跳过；--force 强制重下）
python scripts/download_raw.py --start-date 20230101 --end-date 20231231

# 构建特征（--horizon 与 --horizons 互斥二选一）
python scripts/build_clean_features.py --start-date 20230101 --end-date 20231231 --horizon 20

# 训练模型（随机种子固定 42）
python scripts/train_ml_model.py --start-date 20230101 --end-date 20231231

# 滚动训练（OOS 折回测已并入 walk_forward）
python scripts/walk_forward.py --split-count 12 --final-date 20231231

# 纸面交易
python scripts/paper_trade.py config --top-n 20 --rebalance-freq 5
python scripts/paper_trade.py run
python scripts/paper_trade.py positions
python scripts/paper_trade.py t0 --trade-date 20260121 --top-n 5
python scripts/paper_trade.py t1 --trade-date 20260122
python scripts/paper_trade.py real

# 数据质量看板 / 因子体检 / 列集审计
python scripts/quality_dashboard.py
python scripts/analyze_factor_health.py
python scripts/audit_model_columns.py --last 40
```

### 8.3 批量任务（PowerShell，位于 `scripts/batch/`）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\batch\batch_walk_forward.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\batch\batch_terminal_risk_wf.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\batch\batch_train.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\batch\batch_paper_trade.ps1
```

### 8.4 测试

```bash
pytest
pytest tests/test_features.py -v
pytest tests/ --cov=src/lazybull
```

### 8.5 格式化与检查

```bash
black --line-length=100 src/ scripts/
isort --profile=black --line-length=100 src/ scripts/
flake8 src/ scripts/
```

---

## 9. 配置管理

- 默认配置入口：configs/base.yaml。
- 手工覆盖示例：configs/runtime_local.yaml、configs/runtime_cloud.yaml（不会默认自动 merge）。
- 敏感信息只放 `.env`（TS_TOKEN、LAZYBULL_SMB_USER/LAZYBULL_SMB_PASS 等），经 python-dotenv 加载；**不得提交、不得打印、不得硬编码**。
- 默认 Config() 仅加载 base.yaml；叠加其他 YAML 需显式 merge_config()。
- 支持环境变量覆盖；支持点号路径访问（示例：config.get("data.root")）。
- 本项目仅供量化研究学习，不构成投资建议；历史回测不代表未来。

---

## 10. Copilot 任务执行清单

### 10.1 开始任务前
- 已明确用户最初的问题与交付目标，续接时也按 §1 执行。涉及盘前缺值时，先查[两融与 FCF 到达时间实测经验](docs/data/data_contract.md#两融与-fcf-盘前可用性经验)。
- 已阅读本文件并确认本次改动影响范围。
- 已确认是否涉及数据流、配置、回测/纸面交易一致性。

### 10.2 提交改动前
- 相关测试已补齐并通过。
- 若行为或架构有变化，本文档已同步。
- 若为代码改动，CHANGELOG.md、README.md、pyproject.toml 版本已同步。
- README.md 未混入 changelog 内容（版本变更已统一记录在 CHANGELOG.md）。

### 10.3 关键禁忌
- 不要把临时脚本/中间产物写在仓库根目录或业务目录（统一放 `temp/`）；不要把临时 log 写在 `logs/` 之外（见 7.7）。
- 不要用空 except。
- 不要让测试依赖真实生产数据。
- 不要破坏 cs_train 与 cs_infer 的 schema 一致性。
- 不要在 features 层重算涨跌停标记（统一由 cleaner 层维护）。
- 不要绕过 T0/T1 指令链路约束。
- 不要把 changelog 写入 README.md（README 只含项目介绍与使用文档，版本变更统一进 CHANGELOG.md）。
- 不要把「100% / 零缺失 / 全命中」当作数据验收门（见 §5「数据完备性判据契约」，反例已入库）。
- 不要用 `unresolved` 吸收可解释的数据排除项（`excluded` 与 `unresolved` 必须分账）。

### 10.4 文档导航
- [两融与 FCF 盘前可用性经验](docs/data/data_contract.md#两融与-fcf-盘前可用性经验)
- 数据契约：[data_contract](docs/data/data_contract.md) / 回测假设：[backtest_assumptions](docs/guide/backtest_assumptions.md) / 特征标签：[features_schema](docs/data/features_schema.md)
- 治理文档：[roadmap](docs/roadmap.md) / [BREAKING_CHANGES](docs/BREAKING_CHANGES.md) / [terminal_loss 风险登记](docs/terminal_loss_risk_register.md)
- `docs/` 按类别归档：`contracts/`、`data/`、`experiments/`、`guide/`、`glossary/`、`reports/`、`PR/`；`plans/`、`review/` 为本地忽略区；顶层仅保留三份治理文档
- `CHANGELOG.md` 是版本变更唯一记录；`README.md` 只含项目介绍与使用文档，不含 changelog
