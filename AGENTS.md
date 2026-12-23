# LazyBull — AI 编码代理指南

> **所有会话均须围绕用户最初的问题和期望交付展开（含续接，见 `CLAUDE.md` §1）。** 只有用户明确改变目标时才替换原目标。发现跑偏，立即停止偏离方向的工作，在继续操作前主动提醒用户，说明原问题、偏离点、已有答案和回到原任务的最短下一步。不得仅因 `PARTIAL`、旁支缺证或优先级标签反复加验。原任务明确且已获授权时直接回到原任务，扩大范围须由用户决定。

> 本文件面向对项目一无所知的 AI 编码代理。项目为中文优先：注释、文档、提交信息、与用户交流均使用中文。
> **权威契约库是 `CLAUDE.md`**（尤其第 5 节"核心设计模式"中的数十条硬契约）——本文件只作导航与摘要，改动前必须阅读 `CLAUDE.md`，任何实现与契约冲突时以 `CLAUDE.md` 为准。

> **固定项目目录（2026-12-06 用户约定）**　本机项目根目录固定为 `D:\my_pro\LazyBull`。研究、编码、测试和回放都在此目录进行。禁止另建项目级目录、仓库副本或 Git 工作树。历史归档放在项目内的 `data/backup/`，临时核验放在 `temp/`。

## 1. 项目概览

- **名称**：LazyBull（当前版本见 `pyproject.toml`，如 v0.208.0）。
- **定位**：A 股量化研究、训练、回测、纸面交易一体化框架，专注**价值红利策略**。
- **语言/运行时**：Python 3.12，包管理用 Poetry（`pyproject.toml`），也可用 pip + `requirements.txt`。
- **数据源**：TuShare Pro 为主（辅以 akshare、efinance）；Token 经 `.env` 的 `TS_TOKEN` 注入（python-dotenv 加载）。
- 长期无人值守优先。持续更新的外部数据只走 TuShare 等稳定、可自动调用的结构化接口。一次性历史底表或固定资料可从网站取得或自行生成，须留存来源、版本、摘要和恢复依据。外部来源仍限个人可公开免费使用或公开标价，详见 `CLAUDE.md` §5「新增研究数据的取得方式」。
- A 袖持续更新的输入、修订核对和真实数据验算仍使用结构化 raw 或获准的正式结构化接口。一次性底表如申万历史归档可在核验后离线复用，禁止未来信息倒填。既有冻结实验仍遵守[原取数边界](docs/experiments/a_full_source_rebuild_structured_continuation_20261124.md)。见 `CLAUDE.md` §5。
- **交易边界前提**：只做 A 股**现货、非杠杆**交易。禁止引入期权、期货、融资融券、杠杆 ETF 等衍生品；不考虑打新等制度性随机收益。所有方案与收益/回撤评估都必须在此前提下进行。

## 2. 技术栈

| 类别 | 库 |
|---|---|
| ML | XGBoost ^3.4、scikit-learn ^1.6、scipy ^1.13、joblib |
| 数据 | pandas ^3.0、numpy ^2.0、pyarrow ^21（Parquet 分区存储） |
| 数据源 | tushare、akshare、efinance |
| 配置/日志 | PyYAML、python-dotenv、loguru |
| 其他 | tqdm、dingtalk-stream（钉钉机器人）、psutil、gpiod（Linux 树莓派显示，平台标记依赖） |
| 开发 | pytest ^7.2、pytest-cov、black、flake8、isort |

## 3. 目录结构与模块划分

```
src/lazybull/           # 全部源代码（Poetry src 布局）
├── common/             # 配置（config.py，唯一配置入口）、日志、成本模型、TradingConfig、get_logs_dir()
├── data/               # TuShare 客户端、分区存储 storage.py、懒加载 loader.py、清洗 cleaner.py、
│                       # build_clean.py 批量清洗、ensure.py 自动补齐、按年分区 raw 数据集
│                       #（dividend/holdertrade/repurchase/top10_floatholders/top_inst）
├── factors/            # 因子库（技术/量价/行业/基本面/另类/现金流/分红/北向/龙虎榜等）；
│   └── risk/           # 风控模型专用因子子包（@register_risk_factor 注册）
├── features/           # 特征工程（builder.py，120 日预热）、pipeline.py 批量流水线、ensure.py
├── quality/            # 数据质量扫描与 HTML 看板
├── ml/                 # 旧生产训练与注册（生产未切换；新落点见 v2/train、共享件见 v2/common）
│   ├── train_core/     # prepare/eval/labels/weights/freshness/xgb/lgb（旧生产实现；新落点见 v2/train/core、v2/common）
│   ├── walk_forward/   # 滚动训练 + OOS 回测 + 链式指标/数据态血缘（新落点见 v2/common/chain_metrics.py、v2/train/walk_forward/data_state.py；旧生产未切换）
│   └── model_registry.py  # 旧生产模型注册（v2 整移件见 v2/common/model_registry.py；生产未切换）
├── backtest/           # 回测引擎（engine.py / engine_ml.py）、买卖执行拆分、报告、
│                       # 暴露政策模块（exposure_override/trim/replenish）、持仓快照（只读旁路）
├── trading/            # 回测/纸面共享决策核心（买入计划、卖出规则 sell_rules.py、分批排期 stagger.py）
├── signals/            # MLSignal / EnsembleSignal，Top-N 排序与门控，downside_penalty.py（默认关）
├── risk/               # 止损止盈、PositionRiskModel、terminal_loss/（期末异常亏损）、
│                       # per_stock_exit/（已判定终止，不实施引擎接入）
├── portfolio/          # 组合与行业约束、权重处理
├── paper/              # 纸面交易：账户、券商、存储、runtime、reporting、performance.py（年化唯一实现）
├── universe/           # 选股域（domains.py 为域定义单一来源）
├── v2/                 # v2 契约区实现（store/ P1 数据底座 + P3 前迭代：write_lock/manifest_wal/
│                       # reconcile_rules/row_domain/label_refresh/store_identity、common/protocols
│                       # 协议层 + P2a 复制件、
│                       # evidence/ 证据机器通路、core/ P2a 内核 + P2b 单袖合并器、
│                       # hosts/backtest P2a 宿主 + hosts/native_engine P4-T3 原生单袖合并边界、
│                       # hosts/paper P4 纸面宿主（2026-10-31 已切生产，engine=v2）、
│                       # hosts/testbed P5b 试车场（T1：paths/clock/identity/registration/d0；
│                       # T2：layout/journal/arm_runtime/family_txn/runner 虚拟时钟多臂运行与族级事务；
│                       # T3：shard_chain/ledger_common/ledger_audit/ledger_repair/fault_matrix 长期分片账本
│                       # 与故障矩阵；T4：referee/ 收益裁判（statistics/sampling/scenes/training/holdout/
│                       # power/ledger_source/manifest/artifacts/report/calibration）；
│                       # T5：referee/drawdown/ 回撤裁判（mdd/crash_window/injection/sampling/
│                       # realizations/thresholds/holdout/power/artifacts/manifest/sections/report/
│                       # calibration，两个方向分别冻结与判定）；
│                       # T6：rehearsal/ 历史端到端演练（manifest/sections/sources/injection/hosts/
│                       # aa/readings/verdict/report/assembly/artifacts/runner，五臂 + 机械 A/A
│                       # + H6 单条数值 + 运行手册校验；闸门归用户）；
│                       # 产物只落 data/paper_shadow/p5b_testbed）、reporting/ P6 报告系统
│                       #（T0.5 契约/性能门/validation；T1 只读稳定快照与驾驶舱 projection；
│                       # T2 自包含静态渲染 render/dashboard_view/dashboard_sections/
│                       # view_primitives/svg/text_safety/html_check/security/evidence/
│                       # publish/generate + templates/，生成入口 scripts/p6_report.py）、
│                       # train/ P3 训练适配与 WF 编排、
│                       # sleeves/ value 袖 spec）
├── drv/                # 树莓派 LCD 驱动
└── live/               # 实盘接口预留（TODO）

scripts/                # 薄入口脚本 + 子包（compare/、factor_health/、model_audit/、raw_download/、
                        # check/、batch/、respi/、ana/、v2_p1/（P1 数据底座构建/对账/验收，含 recover_manifest）、
                        # v2_p2a/（P2a 八道门工具）、v2_p2b/（P2b 重放/三边验收工具）、
                        # v2_p3_pre/（P3 前：行域迁移/日更与标签刷新/验收工具，默认 dry-run）、
                        # v2_p3/（P3 T5 三臂/比较门/F11 归因验收工具） 等）
tests/                  # pytest 测试（180+ 个 test_*.py 文件）
configs/                # base.yaml（默认唯一自动加载）+ 因子排除清单 JSON + runtime_*.yaml（手工覆盖示例）
data/                   # 数据与产物：raw/ clean/ features/（含 panel 热区/panel_archive 冷区）labels/ models/ paper/ reports/ walk_forward/ ledger/ frozen_reference/v2_p1/（P1 验收基准）/v2_p3/（T5 三臂与 B0' 证据）runs/（v2 runs 契约结构，P2a 起）backup/v2_p3_pre/（P3 前 run 级同代快照）
docs/                   # 文档；按类别归档（contracts / data / experiments / guide / glossary / PR / reports + 本地 plans / review），
                        # 顶层仅 3 份治理文档（roadmap / BREAKING_CHANGES / terminal_loss_risk_register）；规范见 CLAUDE.md §5
logs/                   # 临时日志唯一去处（gitignore）
temp/                   # 临时脚本/中间产物唯一去处（gitignore）
examples/               # 示例
```

## 4. 数据架构与核心链路

### 4.1 三层数据架构（统一 Parquet 分区存储）

- **raw/**：TuShare 原始数据。`trade_cal`/`stock_basic` 为单文件；行情类按日分区 `YYYY-MM-DD.parquet`；公告类（dividend / stk_holdertrade / repurchase / top10_floatholders / top_inst）按**年分区** `YYYY-12-31.parquet`。
- **clean/**：去重（主键 ts_code+trade_date）、复权价格（`*_adj`）、可交易标记（`tradable`/`is_st`/`is_suspended`/`is_limit_up`/`is_limit_down`）。
- **features/**：`cs_train/`（含标签 y_ret_5/10/20）与 `cs_infer/`（无标签），按交易日分区 `YYYYMMDD.parquet`。两层 schema 必须一致。
- **统一日期契约**：各层日期字段统一为 YYYYMMDD 字符串。

### 4.2 离线训练与回测链路

1. `scripts/download_raw.py` → raw 分区
2. `scripts/build_clean_features.py --horizon 20`（或 `--horizons 5 10 20`）→ clean + cs_train
3. `scripts/train_ml_model.py`（单次）或 `scripts/walk_forward.py`（滚动训练 + OOS 回测）→ XGBoost 模型经 ModelRegistry 版本化注册到 `data/models/stock_selection/`
4. MLSignal（Top-N + 门控）→ 回测引擎 → 报告

模型家族三平级目录：`data/models/stock_selection/`、`data/models/risk/`、`data/models/terminal_loss/`（各自独立 registry；terminal_loss 任何模式都必须经 ModelRegistry 版本化注册）。

### 4.3 纸面交易链路

- `scripts/paper_trade.py`（t0/t1/real/config/positions 子命令）：T0 收盘后生成信号，T1 执行。
- 数据自动补齐：`features/ensure.py` 链式 ensure_basic → ensure_clean → ensure_raw，自动补齐 daily/adj_factor/suspend/因子数据。
- 账户展示契约：起始日解析与自然日复合年化**只允许**在 `paper/performance.py` 实现，禁止脚本复制公式。
- LCD 日内图只接受当日实时快照（回退快照/非当日/未来时间跳过），当日图不被更早交易日或更少点数覆盖；盘中固定显示日内图（无点时空图占位），收盘后保留至周期图补齐当日再切换。
- 钉钉机器人 `scripts/bot_service.py` 复用同一执行链路。

## 5. 构建与常用命令

### 5.1 安装

```bash
poetry install          # 推荐
# 或
pip install -r requirements.txt
# 配置 TuShare Token：cp .env.example .env 并填入 TS_TOKEN
```

### 5.2 数据与训练

```bash
# 下载 raw（存在即跳过；--force 强制重下）
python scripts/download_raw.py --start-date 20230101 --end-date 20231231

# 构建 clean + features（--horizon / --horizons 互斥必填其一）
python scripts/build_clean_features.py --start-date 20230101 --end-date 20231231 --horizon 20

# 训练（随机种子固定 42，保证可复现）
python scripts/train_ml_model.py --start-date 20230101 --end-date 20231231

# 滚动训练（OOS 折回测已并入 walk_forward）
python scripts/walk_forward.py --split-count 14 --final-date 20260105

# 纸面交易
python scripts/paper_trade.py t0 --trade-date 20260121 --top-n 5
python scripts/paper_trade.py t1 --trade-date 20260122
python scripts/paper_trade.py real

# 数据质量看板 / 因子体检 / 列集审计
python scripts/quality_dashboard.py
python scripts/analyze_factor_health.py
python scripts/audit_model_columns.py --last 40
```

### 5.3 批量任务（PowerShell，位于 `scripts/batch/`）

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\batch\batch_walk_forward.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\batch\batch_terminal_risk_wf.ps1
```

## 6. 测试

```bash
pytest                                   # 全量（testpaths=tests，-v --tb=short）
pytest tests/test_features.py -v         # 单文件
pytest tests/ --cov=src/lazybull         # 覆盖率（目标 > 80%）
```

- 测试数据隔离：fixture（`tests/conftest.py`）提供 mock 配置与数据，**测试不得依赖真实配置与真实生产数据**，不得污染工作区。
- 新增或修改功能必须同步新增或修改测试，提交前跑通相关测试。
- **测试失败即时处置（硬契约）**：任何场景（修改/检视/评审/新开发/例行验证）发现任一测试不通过，无论是否与当前改动有关，必须立即启动修复并优先于当前任务，禁止拖延（详见 `CLAUDE.md` §7.6）。
- **全量回归是长任务（约 6k 项 / 35~37 分钟）**：禁止前台直跑与单次调用等待，必须后台启动 + 日志重定向 + 轮询；成败只看日志末行，不用管道退出码判断；跑全量前**不要**注入 `PYTHONIOENCODING=utf-8`（会造成编码假失败）；先定向后全量。完整口径见 `CLAUDE.md` §7.9。

## 7. 开发规范

### 7.1 代码风格

- PEP 8；行宽 100（`black --line-length=100`）；import 用 `isort --profile=black --line-length=100`；`flake8` 检查。
- 强制类型提示（Type Hints）；注释和文档统一中文。
- 错误处理：捕获具体异常，**禁止空 except**；缺失数据优雅降级（返回 NaN）；错误信息必须含上下文。
- 日志统一用 loguru，按模块绑定 logger；临时日志一律落 `logs/`（唯一入口 `common/config.py::get_logs_dir()`）。

### 7.2 版本与文档同步（改动后必做）

1. 代码改动必须同步更新：**CHANGELOG.md**（版本变更唯一去处）、**README.md**（只承载介绍与使用文档，**禁止混入 changelog**）、**pyproject.toml**（版本号）。
2. 版本号规则：功能完全落地前只递增小版本号（0.127.0 → 0.127.1，分阶段功能各 Phase 算同一功能）；完全落地后才递增大版本号；Bugfix/优化/重构递增小版本号。
3. 若实现与 `CLAUDE.md` 契约不一致，必须同步更新 `CLAUDE.md`。
4. 分阶段提交默认采用方案 F13 / §4.11 两段式：T0.5 治理文档独立生效提交，T1~T5 实现代码在最终验收后一次收口提交；逐 task 闭合不等于逐 task 提交，阶段单提交或其他拆分方式须先获用户明确批准。

### 7.3 临时文件规范（项目共识）

- 一切临时脚本/中间产物放 `temp/`，临时日志放 `logs/`（均已 gitignore）；命名建议 `temp/<用途>_<日期>.<ext>`、`logs/<用途>_<日期>.log`。
- 任务收尾主动删除临时文件；需要保留的结论必须写进正式文档（CHANGELOG/docs/契约），不得只留在 temp/ 或 logs/。
- **长任务必须外部化状态**（`CLAUDE.md` §7.10）：开工即建 `temp/<阶段>_<任务>_state_<日期>.md`
  （已完成 / 未完成 / 踩过的坑 / 下一步），每完成一项即更新；上下文过半主动报告，
  接近上限先落盘再交接；**连续两次工具调用无实质产出即停手**，不得硬试变体。
- 正式产物写各自归档目录（`data/models/**`、`data/walk_forward/**`、`data/reports/**`），不得写进 `temp/`。

### 7.4 新增因子归属

- 通用选股因子 → `src/lazybull/factors/`；风控模型专用因子 → `factors/risk/` 子包（`@register_risk_factor` 注册）。
- 新增功能尽量对应新增文件，不持续累积大文件。

### 7.5 临时开发文件与复杂度豁免（v2 P3 T5 契约，2026-10-24）

- **临时开发文件**（项目结束后不会被最终项目使用的文件，**包含测试文件**）不受复杂度、
  函数契约约束；`tests/` 全量豁免。
- 阶段专用验收工具（`scripts/v2_p3/`、`scripts/v2_p3_pre/` 等，明确验收专用、不入生产链路）
  按临时开发文件处理；`src/lazybull/**` 与生产入口脚本**不在豁免范围**。
- 复杂度 hook 双口径：`--paths src/lazybull` 与 `--paths src/lazybull scripts` 均须
  `exit=0`、新增硬超限 0、棘轮键零新增；基线只缩不扩。

## 8. 关键架构契约与禁忌（节选，完整见 CLAUDE.md §5）

- **T+1 交易**：T 日信号，T+1 收盘买入（默认），T+n 卖出；到期日判定唯一来源 `trading/sell_rules.py::is_holding_period_exit_due`，回测与纸面共用，禁止任何一侧重算阈值。
- **涨跌停/停牌标记只能在 cleaner 层生成**，features 层只复用不重算。
- **运行时派生家族**（holdertrade / repurchase / top10_floatholders / availability markers）：列**不写入 cs_train/cs_infer 分区**，由训练/OOS 评估/OOS 回测/纸面四侧按同一实现运行时派生；启用开关而未传派生表必须报错，禁止静默补 NaN。
- **TuShare 分页契约**：接口普遍有单页行数上限且**超限不报错**——所有拉取必须翻页读到空 + 全字段去重 + 完整性断言；禁止以"单次调用成功"作为数据完整依据。
- **默认关闭逐位一致**：暴露政策、下行风险惩罚、回补等可选机制，默认关闭时成交与净值必须与基线**逐位一致**。
- **实验裁决纪律**：因子裁剪/新增候选只是实验输入，采纳必须走 walk-forward A/B（预登记判据 + 噪声带）；链式净值 ΔMaxDD 为主判据；已终结的因子家族（holdertrade / repurchase / top10_floatholders / top_inst / downside_penalty 等，见 CLAUDE.md §5 与 `docs/*_wf_ab_result.md`）**不再开新臂、禁止消融位搜索**，重开需新信息且重新预登记。
- **pct_\* 母截面**：分母必须来自 `clean/daily` 重建的标签过滤前完整同日截面（`build_mother_section`），禁止用 cs_train 当分母，禁止在持仓子集内重排。
- **旁路只读**：持仓快照、执行归因等旁路产物不得写回持仓状态、不参与买卖判断；中文表头产物的列名唯一来源 `common/sidecar_schema.py`。
- **数据态血缘**：walk-forward 每次运行采集 git 版本 + 数据水位（`data_state_{wf_run_id}.json`）；同一对比表混入多数据态必须告警，配置差异只在同一数据态内比较。
- **文档归档**：`docs/` 顶层禁止散文件（仅 roadmap / BREAKING_CHANGES / terminal_loss_risk_register 三份治理文档）；新文档按类别归入子目录（contracts / data / experiments / guide / glossary / PR / reports；plans / review 为本地区）；**移动文档必须全仓同步引用**（含 CHANGELOG 历史条目、代码注释、CLAUDE.md / copilot-instructions 等本地文件），以终端全量扫描验证。
- **检视意见文档**统一归档 `docs/review/<阶段/主题>/`（按阶段建子目录、根下禁散文件；文件名须含评审对象 + 评审专家标识，避免重名；**评审专家不得阅读他人评审意见**、须独立成文；**作者须逐条甄别**、不接纳的意见须写明详细原因；**独立评审一律由用户发起（2026-10-20 裁决），AI 禁止自行发起或召集评审**——实现方自验后仅报告「可评审状态」；**复审同样只能由用户召集（2026-11-09），含用户手工邀请的外部专家评审**；**复审通过前禁止跑全量 pytest，只跑新增/定点回归（2026-11-09）**；append-only，**仅迁移路径字符同步修订为例外**）；复杂度 hook = `scripts/check/check_complexity.py`（棘轮基线只缩不扩）。
- **v2 F24（2026-11-08 生效，`CLAUDE.md` §5）**：M3 开发前置**已解除**（原 F23「不授权启动 P6.5/P7」删除）；M1 出口的全部日历判据（连续 10 交易日 SLA、≥4 自然周观察期）与事件类袖子前向影子 ≥12 个月**均已删除**，改历史等效证据 / 历史证据包（证据等级 H）。**禁称「真实日历验证通过」「前向验证通过」**；实盘启动前纸面门槛 = 连续 3 个月（允许人工在环）。**M1 出口已闭合（2026-11-08，`docs/reports/m1_closure_20261108.md`）**；**下一步 = P6.5 合并器对账（虚拟子袖 + 三恒等式进 CI + 三件套）→ P7**。
- **v2 F25（2026-11-09 生效，`CLAUDE.md` §5）**：P6.5 T0.5 治理闭合，架构 F25/v1.31、净额化 F25、协议 F13/v0.13 生效；预算 **3.20 编码单元**，订单级真实接线保留，多袖物理目标/目标配额校验、三恒等式首日交付、独立证据和状态信封边界已冻结。`runs` 契约本阶段不变。**T0.5 / T1 / T2 / T3 / T4 / T5 已全部闭合**（T2：2026-11-09 `docs/review/v2_p65_t2/t2_closure_20261109.md`；T3：`docs/review/v2_p65_t3/t3_closure_20261109.md`；T4：`docs/review/v2_p65_t4/t4_closure_20261110.md`；T5：`docs/review/v2_p65_t5/t5_closure_20261110.md` —— 内部 4 轮双 PASS + 外部 Codex 三轮整改后复核 3 通过，全量 5947 passed / 0 failed），**P6.5 出口已通过**（2026-11-10 用户裁决，`docs/reports/p65_exit_20261110.md`）；下一步 = P7（启动需另行设计评审与预算核定）。出口通过不外推 B 区转正、生产多袖能力或前向/日历验证通过。
- **不要**：破坏 cs_train 与 cs_infer 的 schema 一致性；绕过 T0/T1 指令链路；用局部重建覆盖生产 cs_train 分区；把 changelog 写进 README。

## 9. 安全注意事项

- 敏感信息只放 `.env`（TS_TOKEN、LAZYBULL_SMB_USER/LAZYBULL_SMB_PASS 等），经 python-dotenv 加载；**不得提交、不得打印、不得硬编码**。
- SMB 远端读取（树莓派/NAS）走系统 `smbclient` 命令，无 Python SMB 库依赖。
- 本项目仅供量化研究学习，不构成投资建议；历史回测不代表未来。

## 10. 文档导航

- [两融与 FCF 盘前可用性经验](docs/data/data_contract.md#两融与-fcf-盘前可用性经验) — TuShare 沪深分批到达、早八点缺值、现金流补录及历史回测对照。
- `CLAUDE.md` — **代理权威契约库**（目录职责、数据流、全部设计契约、开发规范、命令清单）。
- `README.md` — 项目介绍与完整使用文档（各工具命令、口径说明）。
- `CHANGELOG.md` — 版本变更唯一记录。
- `docs/data/data_contract.md` / `docs/guide/backtest_assumptions.md` / `docs/data/features_schema.md` — 数据契约、回测假设、特征标签定义。
- `docs/` — 按类别归档：`contracts/`（v2 契约区）、`data/`（数据契约与审计）、`experiments/`（实验协议）、`guide/`（使用指南）、`reports/`（结果报告）、`PR/`（历史记录）；`plans/`、`review/` 为本地区（gitignore）；顶层仅 roadmap / BREAKING_CHANGES / terminal_loss_risk_register。
- `docs/terminal_loss_risk_register.md` — terminal_loss 风险登记（事实/根因/影响/缓解/复审）。
