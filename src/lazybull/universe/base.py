"""股票池基类"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import pandas as pd
from loguru import logger

from ..common.trade_status import is_tradeable
from ..data.loader_announcement import report_state_by_observation
from ..data.market_history import day_path
from ..data.prelabel_history import historic_names
from ..data.sw_industry_pit import named_view, normalize_events, select_batch
from ..factors.announcement_utils import EventState, choose_revisions, with_availability
from .domains import resolve_stock_domain


class Universe(ABC):
    """股票池基类
    
    定义股票池的标准接口
    """
    
    def __init__(self, name: str = "base"):
        """初始化股票池
        
        Args:
            name: 股票池名称
        """
        self.name = name
    
    @abstractmethod
    def get_stocks(
        self, 
        date: pd.Timestamp,
        quote_data: Optional[pd.DataFrame] = None
    ) -> List[str]:
        """获取指定日期的股票列表
        
        Args:
            date: 查询日期
            quote_data: 行情数据（可选），用于过滤停牌、涨跌停股票
            
        Returns:
            股票代码列表
        """
        pass
    
    def filter_st(self, stocks: pd.DataFrame) -> pd.DataFrame:
        """过滤ST股票
        
        Args:
            stocks: 股票DataFrame，需包含name字段
            
        Returns:
            过滤后的DataFrame
        """
        if 'name' in stocks.columns:
            mask = ~stocks['name'].str.contains('ST|退', na=False)
            return stocks[mask]
        return stocks
    
    def filter_market_cap(self, stocks: pd.DataFrame, min_cap: float) -> pd.DataFrame:
        """按市值过滤
        
        Args:
            stocks: 股票DataFrame，需包含total_mv字段（单位：万元）
            min_cap: 最小市值（单位：亿元）
            
        Returns:
            过滤后的DataFrame
        """
        if 'total_mv' in stocks.columns:
            min_cap_wan = min_cap * 10000  # 转换为万元
            return stocks[stocks['total_mv'] >= min_cap_wan]
        return stocks
    
    def filter_list_days(self, stocks: pd.DataFrame, date: pd.Timestamp, min_days: int) -> pd.DataFrame:
        """按上市天数过滤
        
        Args:
            stocks: 股票DataFrame，需包含list_date字段
            date: 当前日期
            min_days: 最少上市天数
            
        Returns:
            过滤后的DataFrame
        """
        if 'list_date' in stocks.columns:
            stocks = stocks.copy()
            stocks['list_date'] = pd.to_datetime(stocks['list_date'], errors='coerce')
            stocks['days_listed'] = (date - stocks['list_date']).dt.days
            return stocks[stocks['days_listed'] >= min_days]
        return stocks


class BasicUniverse(Universe):
    """基础股票池
    
    简单的股票池实现，根据基本条件筛选
    """
    
    def __init__(
        self,
        stock_basic: pd.DataFrame,
        exclude_st: bool = True,
        min_market_cap: Optional[float] = None,
        min_list_days: Optional[int] = None,
        markets: Optional[List[str]] = None,
        filter_suspended: bool = True,
        filter_limit_stocks: bool = True,
        verbose: bool = True,
    ):
        """初始化基础股票池
        
        Args:
            stock_basic: 股票基本信息DataFrame
            exclude_st: 是否排除ST股票
            min_market_cap: 最小市值（亿元）- 暂未实现，需要额外的市值数据
            min_list_days: 最少上市天数
            markets: 市场列表，如 ["主板", "创业板"]
            filter_suspended: 是否过滤停牌股票，默认True
            filter_limit_stocks: 是否过滤涨跌停股票，默认True
            verbose: 是否输出详细日志，默认True
        """
        super().__init__("basic")
        self.stock_basic = stock_basic.copy()
        self.exclude_st = exclude_st
        self.min_market_cap = min_market_cap
        self.min_list_days = min_list_days
        self.markets = markets
        self.filter_suspended = filter_suspended
        self.filter_limit_stocks = filter_limit_stocks
        self.verbose = verbose

    def get_stocks(
        self, 
        date: pd.Timestamp,
        quote_data: Optional[pd.DataFrame] = None
    ) -> List[str]:
        """获取指定日期的股票列表
        
        Args:
            date: 查询日期
            quote_data: 行情数据（可选），用于过滤停牌、涨跌停股票
            
        Returns:
            股票代码列表
        """
        stocks = self.stock_basic.copy()
        
        # 市场过滤
        if self.markets:
            stocks = stocks[stocks['market'].isin(self.markets)]
        
        # ST过滤
        if self.exclude_st:
            stocks = self.filter_st(stocks)
        
        # 上市天数过滤
        if self.min_list_days:
            stocks = self.filter_list_days(stocks, date, self.min_list_days)
        
        # 市值过滤（需要daily_basic数据，当前未实现）
        # TODO: 实现市值过滤需要在调用时传入daily_basic数据
        # if self.min_market_cap and daily_basic is not None:
        #     stocks = self.filter_market_cap(stocks, self.min_market_cap)
        
        stock_list = stocks['ts_code'].tolist()
        
        # 如果提供了行情数据，进一步过滤停牌和涨跌停股票
        if quote_data is not None and not quote_data.empty and (self.filter_suspended or self.filter_limit_stocks):
            stock_list = self._filter_untradeable_stocks(
                stock_list, date, quote_data
            )
        
        logger.debug(f"股票池 {self.name} 在 {date.date()} 选出 {len(stock_list)} 只股票")
        
        return stock_list
    
    def _filter_untradeable_stocks(
        self,
        stock_list: List[str],
        date: pd.Timestamp,
        quote_data: pd.DataFrame
    ) -> List[str]:
        """过滤不可交易的股票（停牌）— 向量化版本

        使用向量化 pandas 操作批量检查停牌状态，替代逐股循环调用。
        仅过滤停牌股票，涨跌停过滤已移至信号生成阶段基于T+1数据。

        Args:
            stock_list: 股票代码列表
            date: 查询日期
            quote_data: 行情数据

        Returns:
            过滤后的股票代码列表
        """
        if not self.filter_suspended:
            return stock_list

        trade_date_str = date.strftime('%Y%m%d')

        if quote_data.empty:
            logger.warning(
                f"Universe过滤时行情数据为空，保留全部 {len(stock_list)} 只股票 {date.date()}"
            )
            return stock_list

        # 向量化：取当日行情数据
        date_data = quote_data[quote_data['trade_date'] == trade_date_str]

        if date_data.empty:
            logger.warning(f"Universe过滤时 {trade_date_str} 无行情数据，保留全部")
            return stock_list

        # 判断停牌：is_suspended == 1，或 vol <= 0 / NaN（备用方案）
        if 'is_suspended' in date_data.columns:
            suspended_mask = date_data['is_suspended'] == 1
        elif 'vol' in date_data.columns:
            suspended_mask = (date_data['vol'] <= 0) | (date_data['vol'].isna())
        else:
            return stock_list

        suspended_stocks = set(date_data.loc[suspended_mask, 'ts_code'])
        stocks_with_data = set(date_data['ts_code'])
        stock_set = set(stock_list)

        # 无行情数据的股票也视为停牌（与原 is_suspended 返回 True 一致）
        no_data_stocks = stock_set - stocks_with_data
        all_suspended = suspended_stocks | no_data_stocks

        filtered_stocks = [s for s in stock_list if s not in all_suspended]
        suspended_count = len(stock_set & all_suspended)

        if suspended_count > 0 and self.verbose:
            logger.info(
                f"Universe过滤 {date.date()}: 原始 {len(stock_list)} 只，"
                f"过滤停牌 {suspended_count} 只"
                f"（其中无数据 {len(no_data_stocks)} 只），"
                f"最终 {len(filtered_stocks)} 只"
            )

        return filtered_stocks


def eligibility_gates(
    quote: pd.DataFrame,
    market: pd.DataFrame,
    stock: pd.DataFrame,
    warnings: pd.DataFrame,
    names: pd.Series,
) -> pd.DataFrame:
    """保留既有主板、挂牌、警示、成交额和市值门，分别保留证据。"""
    from ..v2.sleeves import get_sleeve_spec

    spec = get_sleeve_spec("value", version="A2.0")
    domain = resolve_stock_domain(spec.domain)
    frame = quote[["is_st", "tradable", "is_suspended", "list_days"]].copy()
    frame["main_board"] = stock["market"].eq("主板").reindex(frame.index, fill_value=False)
    frame["dated_st"] = frame.index.isin(warnings.loc[warnings["type"].eq("ST"), "ts_code"])
    frame["dated_delist"] = names.reindex(frame.index).str.contains("退", na=False)
    frame["dated_name_known"] = frame.index.isin(names.index)
    frame["basic_eligible"] = (
        frame["main_board"]
        & frame["list_days"].ge(365)
        & ~frame["dated_st"]
        & ~frame["dated_delist"]
        & frame["is_suspended"].eq(0)
    )
    frame["amount_ma20"] = market["amount_ma20"].reindex(frame.index)
    frame["total_mv"] = market["total_mv"].reindex(frame.index)
    frame["pass_amount"] = frame["amount_ma20"].ge(float(spec.min_amount_ma20))
    frame["pass_value"] = frame["total_mv"].between(
        float(domain["min_total_mv_wan"]), float(domain["max_total_mv_wan"])
    )
    frame["other_eligible"] = frame[["basic_eligible", "pass_amount", "pass_value"]].all(axis=1)
    return frame


def company_types(raw: pd.DataFrame, calendar: pd.DatetimeIndex) -> EventState:
    """仅使用合并利润表已公开的公司类型；同版冲突保留未知。"""
    reports = raw.loc[
        raw.comp_type.isin(["1", "2", "3", "4"]) & raw.report_type.isin(["1", "4", "5"])
    ].copy()
    reports["released"] = reports["f_ann_date"].fillna(reports["ann_date"])
    reports = reports.loc[reports.released.gt(reports.end_date)]
    selected = choose_revisions(reports, ["comp_type"], "released")
    return EventState(with_availability(selected, "released", calendar))


class IndustryUniverse:
    """完整分组和 A2.0 可选域共用同一收盘时点。"""

    def __init__(self, root: Path, calendar: pd.DatetimeIndex) -> None:
        self.root = root
        self.events = normalize_events(pd.read_parquet(root / "raw/sw_industry_history.parquet"))
        self.codes = pd.read_parquet(root / "clean/sw_industry_code_table.parquet")
        self.stock = pd.read_parquet(root / "clean/stock_basic.parquet").set_index(
            "ts_code", verify_integrity=True
        )
        fields = ["ts_code", "end_date", "ann_date", "f_ann_date",
                  "report_type", "comp_type", "update_flag"]
        self._types_at = report_state_by_observation(
            root, "income", fields, lambda rows: company_types(rows, calendar)
        )

    def groups(self, day: str, index: pd.Index) -> pd.DataFrame:
        return named_view(select_batch(self.events, day), self.codes, index)

    def eligibility(
        self, day: str, quote: pd.DataFrame, market: pd.DataFrame, groups: pd.DataFrame
    ) -> pd.DataFrame:
        path = day_path(self.root, "raw/stock_st", day)
        warnings = pd.read_parquet(path, columns=["trade_date", "ts_code", "type", "name"])
        if warnings.empty or not warnings.trade_date.eq(day).all():
            raise ValueError(f"A2.0 历史风险警示日期或行数错误 {path}")
        names = warnings.drop_duplicates("ts_code").set_index("ts_code")["name"]
        names = historic_names(self.root, day, names)
        gates = eligibility_gates(quote, market, self.stock, warnings, names)
        industry_state = groups["industry_finance_state"]
        unknown = industry_state.eq("unresolved")
        fallback = self._types_at(day).at(pd.Timestamp(day), quote.index[unknown])["comp_type"]
        state = industry_state.where(
            ~unknown,
            fallback.map(
                {"1": "non_financial", "2": "financial", "3": "financial", "4": "financial"}
            ),
        )
        gates["finance_state"] = state.fillna("unresolved")
        gates["eligible"] = gates.other_eligible & gates.finance_state.eq("non_financial")
        gates["market"] = self.stock.market.reindex(quote.index)
        return gates
