"""A 袖第 0 步公告事件重建，只读本地原件。"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.v2_p7.a_v2_baseline_fit import DATA, file_sha
from scripts.v2_p7.a_v2_baseline_inputs import open_days, trade_calendar
from src.lazybull.factors import earnings, express, fundamental
from src.lazybull.factors.consensus import build_consensus_lookup_by_date


def load_raw(family: str, fields: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    paths = sorted((DATA / 'raw' / family).glob('*.parquet'))
    if not paths:
        raise FileNotFoundError(f'缺公告原件 {family}')
    frame = pd.concat([pd.read_parquet(p, columns=fields) for p in paths], ignore_index=True)
    return frame, {str(p.relative_to(DATA).as_posix()): file_sha(p) for p in paths}


def timestamp_index(calendar: list[str]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(calendar, format='%Y%m%d'))


def with_availability(
    raw: pd.DataFrame, announced: str, calendar: pd.DatetimeIndex,
    timestamp: str | None = None,
) -> pd.DataFrame:
    """日期型记录下一交易日生效，可信时刻按上海收盘判定。"""
    frame = raw.copy()
    release = pd.to_datetime(frame[announced], format='%Y%m%d', errors='coerce')
    first = calendar.searchsorted(release, side='right')
    if timestamp is not None:
        local = pd.to_datetime(frame[timestamp], errors='coerce')
        if local.dt.tz is not None:
            local = local.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
        proven = local.notna() & local.dt.normalize().eq(release)
        day = local.dt.normalize()
        within_close = local.le(day + pd.Timedelta(hours=15))
        explicit = calendar.searchsorted(day, side='left')
        later = calendar.searchsorted(day, side='right')
        first = np.where(proven, np.where(within_close, explicit, later), first)
    valid = release.notna() & (first < len(calendar))
    frame = frame.loc[valid].assign(_release=release[valid])
    frame['_first'] = calendar.take(first[valid])
    return frame


def choose_revisions(raw: pd.DataFrame, value_fields: list[str], date: str) -> pd.DataFrame:
    """同批有明确更新标记时择其优先，冲突字段隔离并保留同版可核通用值。"""
    keys = ['ts_code', 'end_date', date]
    frame = raw.dropna(subset=keys).copy()
    frame['_updated'] = frame['update_flag'].astype(str).eq('1').astype('int8')
    best = frame.groupby(keys, sort=False)['_updated'].transform('max')
    frame = frame.loc[frame['_updated'].eq(best)].copy()
    dup = frame.loc[frame.duplicated(keys, keep=False)]
    conflicts = dup.groupby(keys, sort=False)[value_fields].transform('nunique', dropna=False).gt(1)
    frame.loc[dup.index, value_fields] = dup[value_fields].mask(conflicts)
    frame['_ambiguity'] = False
    frame.loc[dup.index, '_ambiguity'] = conflicts.any(axis=1)
    return frame.drop_duplicates(keys, keep='last').drop(columns='_updated')


def factor_events(module: Any, call: Any) -> pd.DataFrame:
    """从同一公共因子公式取公告级输出，日历对齐由研究入口统一做。"""
    with patch.object(module, 'build_latest_announcement_lookup_by_date', side_effect=lambda df, *a, **k: df):
        frame = call()
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f'{module.__name__} 无本地可核事件')
    return frame


class EventState:
    """逐日读取已公开的报告期和修订版本。"""

    def __init__(
        self, frame: pd.DataFrame, priority_period: bool = True, effective: str = '_first'
    ):
        order = [effective, '_release', 'end_date']
        table = frame.sort_values(order, kind='stable')
        if priority_period:
            periods = pd.to_numeric(table['end_date'], errors='raise')
            latest = periods.groupby(table['ts_code'], sort=False).cummax()
            table = table.loc[periods.eq(latest)]
        self.by_day = table.reset_index(drop=True)
        self.first = pd.DatetimeIndex(self.by_day[effective])

    def at(self, day: pd.Timestamp, codes: pd.Index) -> pd.DataFrame:
        last = self.first.searchsorted(day, side='right')
        rows = self.by_day.iloc[:last].drop_duplicates('ts_code', keep='last')
        return rows.set_index('ts_code').reindex(codes)


class Events:
    """预告、快报和一致预期共用日期型公开时钟。"""

    def __init__(self, calendar: pd.DatetimeIndex | None = None):
        self.calendar = calendar if calendar is not None else timestamp_index(open_days(trade_calendar()))
        self.hashes: dict[str, str] = {}
        forecast = self._read('forecast', ['type', 'p_change_min', 'p_change_max'])
        fast = self._read('express', ['revenue', 'yoy_net_profit', 'diluted_roe'])
        self.states = {
            'forecast_freshness_days': self._state(earnings, forecast, lambda: earnings.build_earnings_lookup_by_date(forecast, [])),
            'express_freshness_days': self._state(express, fast, lambda: express.build_express_lookup_by_date(fast, [], forecast)),
        }
        reports, hashes = load_raw('report_rc')
        self.hashes.update(hashes)
        reports = reports.dropna(subset=['report_date']).sort_values('report_date', kind='stable')
        self.report_dates = pd.DatetimeIndex(pd.to_datetime(reports['report_date'], format='%Y%m%d', errors='raise'))
        self.reports = reports

    def _read(self, family: str, fields: list[str]) -> pd.DataFrame:
        frame, hashes = load_raw(family, ['ts_code', 'end_date', 'ann_date', 'update_flag', *fields])
        self.hashes.update(hashes)
        return choose_revisions(frame, fields, 'ann_date')

    def _state(self, module: Any, raw: pd.DataFrame, call: Any) -> EventState:
        frame = factor_events(module, call)
        key = ['ts_code', 'ann_date', 'end_date']
        frame = frame.merge(raw[key + ['_ambiguity', 'update_flag']], on=key, validate='one_to_one')
        return EventState(with_availability(frame, 'ann_date', self.calendar))

    def at(self, day: str, close: pd.Series, fields: dict[str, list[str]]) -> pd.DataFrame:
        date = pd.Timestamp(day)
        codes = close.index
        result = pd.DataFrame(index=codes)
        for age, columns in fields.items():
            family = age.removesuffix('_freshness_days')
            if age in self.states:
                rows = self.states[age].at(date, codes)
                result[columns] = rows[columns]
                result[age] = (date - rows['_release']).dt.days
                for evidence in ('_release', '_first', 'end_date', '_ambiguity', 'update_flag'):
                    result[f'{family}_{evidence.strip("_")}'] = rows[evidence]
                continue
            if age != 'consensus_freshness_days':
                raise ValueError(f'{day} 发现未登记事件族 {age}')
            left, right = self.report_dates.searchsorted([date - pd.Timedelta(days=365), date])
            raw = self.reports.iloc[left:right]
            raw = raw.loc[raw['ts_code'].isin(codes)]
            price = close.rename('close').reset_index()
            rebuilt = build_consensus_lookup_by_date(raw, [day], {day: price})
            rows = rebuilt.get(day, pd.DataFrame(columns=['ts_code', age, *columns]))
            result[[age, *columns]] = rows.set_index('ts_code').reindex(codes)[[age, *columns]].astype(float)
            release = date - pd.to_timedelta(result[age], unit='D')
            result['consensus_release'] = release
            visible = release.notna()
            result['consensus_first'] = pd.NaT
            result.loc[visible, 'consensus_first'] = self.calendar.take(self.calendar.searchsorted(release[visible], side='right'))
        for age, columns in fields.items():
            if result[age].dropna().le(0).any() or (result[columns].notna().any(axis=1) & result[age].isna()).any():
                raise ValueError(f'{day} {age} 事件可见时点或值龄不匹配')
        return result
