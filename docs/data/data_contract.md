# 数据契约文档

本文档定义LazyBull项目中各数据层的字段规范与主键约定。

实测经验索引 · [两融与 FCF 盘前可用性](#两融与-fcf-盘前可用性经验)

## 数据分层

```

## 全局设计约束

1. 日期格式统一：raw/clean/features 各层涉及交易日、公告日、报告日的字段，统一为 YYYYMMDD 字符串。
2. 涨跌停标记唯一入口：is_limit_up/is_limit_down 只允许在 cleaner 层生成；features 层仅复用，不得重算。
3. schema 稳定优先：构建失败时应以显式报错或 NaN 占位保障列契约，不允许静默丢列。
data/
├── raw/        # 原始数据层（从数据源直接获取）
│   ├── {name}.parquet              # 非分区数据（旧格式，向后兼容）
│   └── {name}/                     # 按日分区数据（新格式）
│       ├── YYYY-MM-DD.parquet      # 每日数据文件
│       └── ...
├── clean/      # 清洗数据层（标准化、去重、填充）
│   ├── {name}.parquet              # 非分区数据（旧格式，向后兼容）
│   └── {name}/                     # 按日分区数据（新格式）
│       ├── YYYY-MM-DD.parquet      # 每日数据文件
│       └── ...
├── features/   # 特征数据层（因子计算结果）
└── reports/    # 报告数据层（回测结果）
```

## 数据存储策略

### 按日分区存储

从v0.2.0开始，raw和clean层支持按交易日分区存储：

- **目录结构**: `data/{layer}/{name}/{YYYY-MM-DD}.parquet`
- **优势**:
  - 减少单文件大小，提高读写效率
  - 支持增量更新，避免重复拉取全量数据
  - 便于按日期范围查询和清理历史数据
- **向后兼容**: 系统自动兼容旧的非分区数据格式

### 使用示例

```python
from src.lazybull.data import Storage

storage = Storage(enable_partitioning=True)

# 保存按日分区的原始数据
storage.save_raw_by_date(daily_df, "daily", "20230101")

# 加载单日数据
df = storage.load_raw_by_date("daily", "20230101")

# 加载日期范围数据
df = storage.load_raw_by_date_range("daily", "20230101", "20230131")

# 列出所有分区日期
dates = storage.list_partitions("raw", "daily")
```

## Raw 层数据契约

### 1. trade_cal - 交易日历

**来源**: TuShare `trade_cal`  
**主键**: `(exchange, cal_date)`  
**字段说明**:

| 字段名 | 类型 | 说明 | 示例 |
|--------|------|------|------|
| exchange | str | 交易所代码 | SSE/SZSE |
| cal_date | str/datetime | 日历日期 | 20230101 |
| is_open | int | 是否交易 | 0=休市 1=交易 |
| pretrade_date | str/datetime | 上一交易日 | 20221230 |

### 2. stock_basic - 股票基本信息

**来源**: TuShare `stock_basic`  
**主键**: `ts_code`  
**字段说明**:

| 字段名 | 类型 | 说明 | 示例 |
|--------|------|------|------|
| ts_code | str | 股票代码 | 000001.SZ |
| symbol | str | 股票代码（不含交易所） | 000001 |
| name | str | 股票名称 | 平安银行 |
| area | str | 地域 | 深圳 |
| industry | str | 行业 | 银行 |
| market | str | 市场类型 | 主板/创业板/科创板 |
| list_date | str/datetime | 上市日期 | 19910403 |

### 3. daily - 日线行情

**来源**: TuShare `daily`  
**主键**: `(ts_code, trade_date)`  
**字段说明**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| ts_code | str | 股票代码 |
| trade_date | str/datetime | 交易日期 |
| open | float | 开盘价 |
| high | float | 最高价 |
| low | float | 最低价 |
| close | float | 收盘价 |
| pre_close | float | 昨收价 |
| change | float | 涨跌额 |
| pct_chg | float | 涨跌幅(%) |
| vol | float | 成交量(手) |
| amount | float | 成交额(千元) |

### 4. daily_basic - 每日指标

**来源**: TuShare `daily_basic`  
**主键**: `(ts_code, trade_date)`  
**字段说明**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| ts_code | str | 股票代码 |
| trade_date | str/datetime | 交易日期 |
| close | float | 收盘价 |
| turnover_rate | float | 换手率(%) |
| turnover_rate_f | float | 换手率(自由流通股) |
| volume_ratio | float | 量比 |
| pe | float | 市盈率 |
| pe_ttm | float | 市盈率TTM |
| pb | float | 市净率 |
| ps | float | 市销率 |
| ps_ttm | float | 市销率TTM |
| dv_ratio | float | 股息率(%) |
| dv_ttm | float | 股息率TTM(%) |
| total_share | float | 总股本(万股) |
| float_share | float | 流通股本(万股) |
| free_share | float | 自由流通股本(万股) |
| total_mv | float | 总市值(万元) |
| circ_mv | float | 流通市值(万元) |

### 6. moneyflow - 个股资金流向

**来源**: TuShare `moneyflow`  
**主键**: `(ts_code, trade_date)`  
**字段说明**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| ts_code | str | 股票代码 |
| trade_date | str/datetime | 交易日期 |
| buy_sm_vol | float | 小单买入量(手) |
| buy_sm_amount | float | 小单买入金额(万元) |
| sell_sm_vol | float | 小单卖出量(手) |
| sell_sm_amount | float | 小单卖出金额(万元) |
| buy_md_vol | float | 中单买入量(手) |
| buy_md_amount | float | 中单买入金额(万元) |
| sell_md_vol | float | 中单卖出量(手) |
| sell_md_amount | float | 中单卖出金额(万元) |
| buy_lg_vol | float | 大单买入量(手) |
| buy_lg_amount | float | 大单买入金额(万元) |
| sell_lg_vol | float | 大单卖出量(手) |
| sell_lg_amount | float | 大单卖出金额(万元) |
| buy_elg_vol | float | 特大单买入量(手) |
| buy_elg_amount | float | 特大单买入金额(万元) |
| sell_elg_vol | float | 特大单卖出量(手) |
| sell_elg_amount | float | 特大单卖出金额(万元) |
| net_mf_vol | float | 净流入量(手) |
| net_mf_amount | float | 净流入额(万元) |

### 7. suspend_d - 停复牌信息

**来源**: TuShare `suspend_d`  
**主键**: `(ts_code, trade_date)`  
**API变更**: 从v0.2.0开始更新为新版API参数

**字段说明**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| ts_code | str | 股票代码 |
| trade_date | str/datetime | 停复牌日期 |
| suspend_type | str | 停复牌类型：S=停牌，R=复牌 |
| suspend_timing | str | 盘中停复牌时段（可选） |

**API参数变更说明**:

- **旧版API（已弃用）**: `suspend_date`, `resume_date`
- **新版API**: `trade_date`, `start_date`, `end_date`, `suspend_type`

```python
# 新版调用示例
client = TushareClient()

# 获取某日所有停牌股票
suspend_df = client.get_suspend_d(trade_date='20230315', suspend_type='S')

# 获取某段时间某只股票的停复牌记录
suspend_df = client.get_suspend_d(
    ts_code='000001.SZ',
    start_date='20230101',
    end_date='20230331'
)
```

## Clean 层数据契约

Clean层数据基于Raw层处理：
- 日期统一为 YYYYMMDD 字符串
- 缺失值按规则填充或删除
- 异常值处理（涨跌停、停牌标记）
- 数据类型标准化

**主键保持与Raw层一致**

## Features 层数据契约

### 因子数据标准格式

**主键**: `(ts_code, trade_date)`  
**基础字段**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| ts_code | str | 股票代码 |
| trade_date | str | 交易日期（YYYYMMDD） |
| factor_name | float | 因子值 |

**因子命名规范**:
- 红利因子: `dividend_*`（如 dividend_yield）
- 价值因子: `value_*`（如 value_pb, value_pe）
- 技术因子: `tech_*`（如 tech_ma20, tech_rsi）
- 质量因子: `quality_*`（如 quality_roe, quality_debt_ratio）

## Reports 层数据契约

### 1. 净值曲线

**文件名**: `{backtest_name}_nav.csv`  
**主键**: `date`  
**字段**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| date | datetime | 日期 |
| portfolio_value | float | 组合总市值 |
| capital | float | 现金 |
| market_value | float | 持仓市值 |
| nav | float | 净值 |
| return | float | 累计收益率 |

### 2. 交易记录

**文件名**: `{backtest_name}_trades.csv`  
**主键**: `(date, stock, action)`  
**字段**:

| 字段名 | 类型 | 说明 |
|--------|------|------|
| date | datetime | 交易日期 |
| stock | str | 股票代码 |
| action | str | 交易方向(buy/sell) |
| price | float | 成交价格 |
| shares | int | 成交数量 |
| amount | float | 成交金额 |
| cost | float | 交易成本 |

## 数据质量要求

1. **完整性**: 主键字段不允许为空
2. **唯一性**: 主键组合保证唯一
3. **一致性**: 日期格式统一，代码格式统一
4. **准确性**: 数值范围合理（价格>0，涨跌幅在合理范围）
5. **时效性**: 数据更新及时，避免使用过期数据

## 两融与 FCF 盘前可用性经验

**2026-12-18 周五信号，12-21 周一执行。** 本次 TuShare 深市个股融资融券明细在周一 08:30 仍未取到，09:00 轮首次收到。三季报自由现金流到 09:10 轮仍无法计算，首次可用时间未知。两类缺失要分开判断。

### 两融明细分市场到达

北京时间，截止条件为严格早于 T+1 的 08:00。对同一 T 日分页拉取 `margin_detail` 至空页并去重。固定模型候选 1,514 只，沪市 805 只、深市 709 只。表中前两列数量为接口证券数，后两列为候选中每个因子的覆盖。三列分别是 `rzye_chg_5`、`rzye_chg_20`、`rqye_rzye_ratio`。

| 采样轮次 | 沪市明细 | 深市明细 | 每列有效 | 每列缺失 |
|---|---:|---:|---:|---:|
| 周日 12-20 20:33、20:34 | 2,019 | 0 | 700 | 814（53.8%） |
| 周一 12-21 07:30、07:55、07:59 | 2,019 | 0 | 700 | 814（53.8%） |
| 周一 08:00、08:30 | 2,019 | 0 | 700 | 814（53.8%） |
| 周一 09:00、09:10 | 2,019 | 2,118 | 1,314 | 200（13.2%） |

- 07:59 轮于 07:59:01 完成存证，是最后一次可证的截止前观测。08:00 轮已过截止点。09:00 轮于 09:00:01.607 收齐分页响应，09:00:02.033 校验完成。采样只能确定深市从未见到首见的区间，不能据此推定固定发布时间、其他交易日的到达情况或指令可见时刻。
- 首次收到深市明细后，三列各恢复 614 只。剩余沪市 105 只、深市 95 只仍无明细，无法仅凭空值判定迟到或不具两融资格。排查时分别看交易所、证券键和字段覆盖。接口有返回、缓存命中、就绪门通过都不能单独证明两市齐备。
- 研究对照中，沪深三列统一取上一开市日 12-17，每列也覆盖 1,314 只。与 09:00 同日版相比，前十成员相同、前二十换出 1 只。这里仅改变两融取值日，交易执行日不变。此对照不代表生产已切换，也不能保证每日排名或收益相同。

### FCF 有报表但字段为空

本次核对 `cashflow_vip` 的 `free_cashflow`。候选股 2026-09-30 报告期均已披露，最迟披露日为 10-31。从周日到周一 09:10 轮（本期观测时间 09:10:03），三季报返回 5,617 行，仅 3 行该字段非空，均在候选范围外。**固定候选本期有效 0/1,514**。当次观测可选版本中，2025-09-30 有效 1,512 只，2025-12-31 有效 1,514 只。缺本期导致滚动十二个月自由现金流无法计算，`zscore_fcf_yield` 和 `zscore_fcf_yield_sz` 均整列为空。

复查时先确认请求显式包含 `free_cashflow`，再按报告期、披露版本和候选范围看非空值。延后一天取两融无法补齐季度字段。财务补录按首次观察日之后的交易日生效，12-21 新观察的补录最早可供 12-22 信号使用，仍须满足披露和版本条件。此日期仅说明可见性规则，本次未观测到该字段补齐。不得用后来补齐的历史文件倒推当时已可用。

### 与历史回测对照

原滚动评分输入截至 2026-10-29。两融三列自 2020-05-27 起的 1,558 日均有个股缺值，按股票日分别缺 21.75%、22.03%、21.66%，未见深市整批缺失。两列 FCF 自 2018-11-26 起的 1,921 日各缺 1.02%，未见整列缺失。历史个股缺值与本次整批缺失应分别统计。旧面板未收录股票的补源缺列也不能单凭缺值认定接口迟到。此对照不能单独解释实盘与回测的收益差。

本地取证可查[逐轮接收时间](../../data/reports/v2_a20_0800_r2_20261220/01B/attempt_01/timeline.csv)、[三期现金流版本](../../data/reports/v2_a20_0800_r2_20261220/01B/attempt_01/fcf_periods.csv)、[盘前核验报告](../reports/v2_a20_0800_r2_01B_20261220.md)及[延后一天与缺失回放](../reports/a20_margin_lag_20261221.md)。追加样本时分开记录信号日、截止时间、最后一次缺失、首次取到和当时可用范围。未观察到补齐时保留未知。

## 版本历史

- v0.1.0 (2024-01): 初始版本，定义基础数据契约
