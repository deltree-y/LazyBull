"""物化拟合、校准、折外与连续账户共用的公告源。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from loguru import logger

from scripts.v2_p7.a_v2_baseline_fit import DATA, PARENT, file_sha, read_json, write_json
from scripts.v2_p7.a_v2_baseline_inputs import END, open_days, trade_calendar
from scripts.v2_p7.a_v2_baseline_repair_age import AnnouncementSources, dependencies, indexed_result
from scripts.v2_p7.a_v2_baseline_repair_scores import bind_model, rank, read_mother
from scripts.v2_p7.a_v2_step0_r3_events import Events, timestamp_index
from scripts.v2_p7.a_v2_step0_r3_finance import FinancialSources, REPORT_FIELDS, mother_inputs

RUN_ID = 'p7_a_step0_20261206_r3'
RUN = PARENT / RUN_ID
R1 = PARENT / 'p7_a_step0_20261206_r1'
R2 = PARENT / 'p7_a_step0_20261206_r2'
FIRST = '20121123'
KEYS = ['trade_date', 'ts_code']


def input_spec() -> tuple[dict[str, list[str]], list[str]]:
    used = set()
    for group in sorted((R1 / 'folds').glob('*/seed42.json')):
        used.update(read_json(group)['input']['columns'])
    return dependencies(sorted(used)), [field for field in REPORT_FIELDS if field in used]


def parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix('.tmp')
    frame.to_parquet(temporary, index=False, compression='zstd')
    temporary.replace(path)


def frame_path(run: Path, day: str) -> Path:
    return run / 'inputs' / day[:6] / f'{day}.parquet'


def day_source(day: str, events: Events, finance: FinancialSources, fields: dict) -> tuple[pd.DataFrame, dict]:
    quote, size, hashes = mother_inputs(day)
    state = finance.at(day, quote, size)
    daily = pd.concat([state, events.at(day, quote['close'], fields)], axis=1)
    if daily.columns.duplicated().any():
        raise ValueError(f'{day} 重复源字段')
    return daily.reset_index().assign(trade_date=day), hashes


def case_scores(daily: pd.DataFrame, fields: dict[str, list[str]]) -> dict:
    """依 R2 逐行年龄与回退标记复原评分输入，再仅补评审指定证券。"""
    day = '20190401'
    segment = R2 / 'folds/split00'
    pin = read_json(segment / 'scores.json')
    for name in ('event_age.parquet', 'finance_age_ranked.parquet', 'qualification.parquet'):
        if file_sha(segment / name) != pin['files'][name]:
            raise ValueError(f'R2 单日差例父证据漂移 {name}')
    mother, _ = read_mother(R1, day)
    qualified = pd.read_parquet(segment / 'qualification.parquet', filters=[('trade_date', '==', day)]).set_index('ts_code')
    event_age = pd.read_parquet(segment / 'event_age.parquet', filters=[('trade_date', '==', day)])
    frame = mother.loc[qualified.index[qualified['eligible']]].copy()
    old_sources = AnnouncementSources(fields, day, day)
    old_rank = pd.read_parquet(segment / 'finance_age_ranked.parquet', filters=[('trade_date', '==', day)])
    _, signal = bind_model(R1, 'split00')
    targets = {}
    for age, values in fields.items():
        evidence = event_age.loc[event_age['family'].eq(age)].set_index('ts_code').reindex(frame.index)
        frame[age] = evidence['age']
        codes = frame.index[evidence['deferred_date_only'] & evidence['had_values']]
        if len(codes):
            previous = indexed_result(old_sources.rebuild(age, day, codes, inclusive=False), day, codes, values)
            frame.loc[codes, values] = previous
        targets[age] = evidence.index[~evidence['in_original'] & evidence['age'].notna() & ~evidence['has_values']]
    r2 = rank(day, signal, frame)
    pd.testing.assert_series_equal(r2.set_index('ts_code')['score'], old_rank.set_index('ts_code')['score'], check_exact=True)
    limited = frame.copy()
    rebuilt = daily.set_index('ts_code')
    patched = {}
    for age, values in fields.items():
        codes = targets[age]
        source = rebuilt.reindex(codes)
        # 限定复现只写 R2 已对齐的版本；全口径另使用严格重建结果。
        good = source[age].eq(limited.loc[codes, age]) & source[values].notna().any(axis=1)
        selected = codes[good]
        limited.loc[selected, values] = source.loc[selected, values]
        patched[age] = int(good.sum())
    limited_rank = rank(day, signal, limited).set_index('ts_code')
    old_rank = old_rank.set_index('ts_code')
    changed = int(limited_rank['score'].ne(old_rank['score'].reindex(limited_rank.index)).sum())
    same_members = set(limited_rank.head(20).index) == set(old_rank.head(20).index)
    if changed != 102 or not same_members or not np.isclose(rebuilt.at['002168.SZ', 'forecast_chg_mid'], -79.825):
        raise ValueError(f'单日评审差例不一致 {changed=} {same_members=} {patched=}')
    repaired = frame.copy()
    full_cols = [*fields, *sum(fields.values(), []), *input_spec()[1]]
    repaired[full_cols] = rebuilt.reindex(frame.index)[full_cols]
    full_rank = rank(day, signal, repaired).set_index('ts_code')
    return {
        'changed_scores': changed, 'same_top20': same_members, 'patch_rows': patched,
        '002168.SZ': {
            'forecast_chg_mid': rebuilt.at['002168.SZ', 'forecast_chg_mid'],
            **{label: {'score': float(table.at['002168.SZ', 'score']), 'rank': int(table.at['002168.SZ', 'rank'])}
               for label, table in [('r2', old_rank), ('limited', limited_rank), ('complete', full_rank)]},
        },
    }


def materialize(run: Path = RUN, *, pilot: bool = False) -> None:
    started = perf_counter()
    calendar = open_days(trade_calendar())
    clock = timestamp_index(calendar)
    events, finance = Events(clock), FinancialSources(clock)
    fields, report = input_spec()
    root = run / 'inputs'
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        'raw_sha256': {**events.hashes, **finance.hashes}, 'event_fields': fields, 'report_fields': report,
        'calendar_sha256': file_sha(DATA / 'clean/trade_cal.parquet'),
        'code_sha256': {name: file_sha(Path(__file__).with_name(name)) for name in ['a_v2_step0_r3_inputs.py', 'a_v2_step0_r3_finance.py', 'a_v2_step0_r3_events.py']},
    }
    pin = root / 'identity.json'
    if pin.exists() and read_json(pin) != identity:
        raise ValueError('资料重建身份与已完成输入不符')
    write_json(pin, identity)
    cases = ['20190401', '20190430', '20190506']
    if not (root / 'known_cases.json').is_file():
        evidence = {}
        for day in cases:
            raw, _ = day_source(day, events, finance, fields)
            if day == cases[0]:
                evidence['event'] = case_scores(raw, fields)
                columns = ['cons_analyst_count_30d', 'cons_eps_yield_fy0', 'consensus_freshness_days']
                evidence['000012.SZ'] = raw.set_index('ts_code').loc['000012.SZ', columns].to_dict()
            else:
                cols = ['profit_dedt', 'zscore_profit_dedt', 'fina_profit_dedt_release', 'fina_profit_dedt_first', 'fina_profit_dedt_end_date', 'cash__release', 'cash__first', 'cash_end_date']
                sample = raw.set_index('ts_code').loc[['000797.SZ', '600658.SH'], cols]
                evidence[day] = sample.astype(str).to_dict('index')
        write_json(root / 'known_cases.json', evidence)
        logger.info('三例资料与单日限定评分复现通过，用时 {:.1f} 秒', perf_counter() - started)
    if pilot:
        return
    days = [day for day in calendar if FIRST <= day <= END]
    for count, day in enumerate(days, start=1):
        file = frame_path(run, day)
        receipt = file.with_suffix('.json')
        if receipt.is_file():
            if read_json(receipt)['file_sha256'] != file_sha(file):
                raise ValueError(f'{day} 已完成公告源散列变化')
            continue
        table, sources = day_source(day, events, finance, fields)
        file.parent.mkdir(parents=True, exist_ok=True)
        parquet_atomic(table, file)
        write_json(receipt, {'file_sha256': file_sha(file), 'sources': sources, 'rows': len(table)})
        if count % 50 == 0 or count == len(days):
            logger.info('统一公告源 {}/{} 日，末日 {}，用时 {:.1f} 分钟', count, len(days), day, (perf_counter() - started) / 60)
    write_json(root / 'complete.json', {'days': days, 'seconds': perf_counter() - started})
