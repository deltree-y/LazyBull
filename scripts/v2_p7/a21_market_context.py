"""核验 A2.0 可选股票对已收盘指数和离岸人民币的历史暴露，仅用于因子盘点。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.lazybull.common.data_network import domestic_session
from scripts.v2_p7.a21_age_sources import BASE, OUT, ROOT, check_pin, partition, qualification, read_json, sha, write_json

HISTORY = ROOT / "data/reports/v2_a_size_full_history_20261207/accounts"
FX = OUT / "USDCNH_FXCM.parquet"
FXCODE = "USDCNH.FXCM"


def fetch_fx() -> None:
    receipt = OUT / "fx_receipt.json"
    if receipt.is_file():
        check_pin(FX, read_json(receipt)["sha256"])
        return
    fields = ["ts_code", "trade_date", "bid_close", "ask_close"]
    load_dotenv(ROOT / ".env")
    pages, rows, seen = [], [], set()
    with domestic_session() as session:
        while True:
            params = {"ts_code": FXCODE, "start_date": "20181101", "end_date": "20261029",
                      "limit": 800, "offset": len(rows)}
            query = {"api_name": "fx_daily", "token": os.environ["TS_TOKEN"], "params": params,
                     "fields": ",".join(fields)}
            reply = session.post("https://api.tushare.pro", json=query, timeout=25)
            reply.raise_for_status()
            response = reply.json()
            if response["code"] != 0:
                raise ValueError(f"TuShare 外汇接口状态码 {int(response['code'])}")
            result = response["data"]
            batch = result["items"]
            pages.append(len(batch))
            if not batch:
                break
            if result["fields"] != fields:
                raise ValueError("外汇接口列序变化")
            key = tuple(tuple(row) for row in batch)
            if key in seen:
                raise ValueError("外汇接口重复返回同页")
            seen.add(key)
            rows.extend(batch)
    frame = pd.DataFrame(rows, columns=fields).drop_duplicates().sort_values("trade_date")
    if frame.empty or frame.trade_date.duplicated().any() or not frame.ts_code.eq(FXCODE).all():
        raise ValueError("外汇日期、标的或逐日唯一性异常")
    if not frame.trade_date.between("20181101", "20261029").all():
        raise ValueError("外汇返回日期越界")
    if not (frame.bid_close.gt(0) & frame.ask_close.ge(frame.bid_close)).all():
        raise ValueError("外汇买卖收盘报价异常")
    frame.to_parquet(FX, index=False)
    write_json(receipt, {"source": "https://api.tushare.pro", "interface": "fx_daily",
               "instrument": FXCODE, "requested": ["20181101", "20261029"], "page_sizes": pages,
               "rows_before_dedup": len(rows), "rows": len(frame), "first": frame.trade_date.min(),
               "last": frame.trade_date.max(), "sha256": sha(FX)})


def latest_fx(fx: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    """以两自然日时差保守对齐 GMT 日期型行情，不用同日或次日可能尚在更新的价格。"""
    days = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"))
    source = pd.to_datetime(fx.trade_date, format="%Y%m%d")
    index = source.searchsorted(days - pd.Timedelta(days=2), side="right") - 1
    mid = (fx.bid_close + fx.ask_close) / 2
    aligned = pd.DataFrame({"quote": source.iloc[index.clip(min=0)].to_numpy(),
                            "mid": mid.iloc[index.clip(min=0)].to_numpy()}, index=days)
    gap = (days - aligned.quote).dt.days
    aligned.loc[(index < 0) | gap.gt(7), ["quote", "mid"]] = (pd.NaT, np.nan)
    aligned.index = dates
    return aligned


def slopes(daily: pd.DataFrame, market: pd.Series, fx: pd.Series | None) -> tuple[pd.Series, pd.Series]:
    """用各股票自己的成对有效日估计市场 beta；外汇 beta 同时控制市场收益。"""
    y = daily.to_numpy(dtype=float)
    m = market.to_numpy(dtype=float)[:, None]
    ok = np.isfinite(y) & np.isfinite(m)
    if fx is not None:
        x = fx.to_numpy(dtype=float)[:, None]
        ok &= np.isfinite(x)
    count = ok.sum(axis=0)
    def center(values: np.ndarray) -> np.ndarray:
        total = np.where(ok, values, 0).sum(axis=0)
        return np.where(ok, values - total / np.maximum(count, 1), 0)
    m, y = center(m), center(y)
    sigma = (m*m).sum(axis=0)
    if fx is None:
        numerator, denominator = (m*y).sum(axis=0), sigma
    else:
        x = center(x)
        ratio = np.divide((m*x).sum(axis=0), sigma, out=np.zeros_like(sigma), where=sigma > 0)
        residual = x - m * ratio
        numerator, denominator = (residual*y).sum(axis=0), (residual*residual).sum(axis=0)
    valid = (count >= 80) & (denominator > 1e-14) & (sigma > 1e-14)
    beta = np.divide(numerator, denominator, out=np.full(len(count), np.nan), where=valid)
    return pd.Series(beta, index=daily.columns), pd.Series(count, index=daily.columns)


def run() -> None:
    pool, _ = qualification()
    index_path = HISTORY / "index_prices.csv"
    index_pin = check_pin(index_path, read_json(HISTORY / "index_receipt.json")["file_sha256"])
    prices = pd.read_csv(index_path, dtype={"trade_date": str}).query("ts_code == '000903.SH'")
    index = prices.set_index("trade_date").close.sort_index()
    if not index.index.is_unique:
        raise ValueError("中证 A100 指数日线含重复交易日")
    pins = read_json(BASE / "history_source_files.json")["market"]
    annual = read_json(BASE / "input_inventory.json")["annual"]
    fx_receipt = read_json(OUT / "fx_receipt.json")
    check_pin(FX, fx_receipt["sha256"])
    fx = pd.read_parquet(FX)
    if fx_receipt["page_sizes"][-1] != 0 or len(fx) != fx_receipt["rows"]:
        raise ValueError("外汇封存记录行数或末页不一致")
    details, summary, stock_inputs = [], [], {}
    for window in annual:
        end = window["end"]
        codes = pool[end].index
        dates = index.index[index.index < end][-121:].tolist()
        if len(dates) != 121:
            raise ValueError(f"{end} 指数预热不足")
        closes = []
        for day in dates:
            path = partition("clean/daily", day)
            key = path.relative_to(ROOT).as_posix()
            stock_inputs[key] = check_pin(path, pins[key])
            q = pd.read_parquet(path, columns=["ts_code", "tradable", "close_adj"]).set_index("ts_code")
            if not q.index.is_unique:
                raise ValueError(f"{day} 股票报价证券重复")
            closes.append(q.close_adj.where(q.tradable.eq(1) & q.close_adj.gt(0)).reindex(codes))
        daily = pd.DataFrame(closes, index=dates).pct_change(fill_method=None).iloc[1:]
        m = index.loc[dates].pct_change(fill_method=None).iloc[1:]
        contexts = [("中证A100", None, index[dates[-1]] / index[dates[-21]] - 1, dates[-1])]
        aligned = latest_fx(fx, dates)
        changes = aligned.mid.pct_change(fill_method=None).where(aligned.quote.ne(aligned.quote.shift()))
        stamp = aligned.quote.iloc[-1]
        contexts.append(("美元兑离岸人民币", changes.iloc[1:],
                         aligned.mid.iloc[-1] / aligned.mid.iloc[-21] - 1,
                         stamp.strftime("%Y%m%d") if pd.notna(stamp) else None))
        for label, x, move, last in contexts:
            beta, n = slopes(daily, m, x)
            sub = pd.DataFrame({"beta": beta, "paired_days": n, "exposure": beta * move},
                               index=codes).assign(day=end, variable=label)
            details.append(sub.reset_index())
            summary.append({"signal": end, "variable": label, "last_stock_day": dates[-1],
                            "last_source_day": last, "eligible": len(codes), "valid": sub.exposure.count(),
                            "common_20d_change": move, "exposure_p10": sub.exposure.quantile(.1),
                            "exposure_p50": sub.exposure.median(), "exposure_p90": sub.exposure.quantile(.9)})
    pd.concat(details, ignore_index=True).to_parquet(OUT / "market_exposure.parquet", index=False)
    pd.DataFrame(summary).to_csv(OUT / "market_context.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "market_receipt.json", {"index_pin": index_pin, "price_pins": stock_inputs,
               "fx_tested": True, "fx_pin": sha(FX), "source": sha(Path(__file__)),
               "max_fx_calendar_gap": int(pd.to_datetime(fx.trade_date, format="%Y%m%d").diff().dt.days.max()),
               "observations": sha(OUT / "market_exposure.parquet"), "table": sha(OUT / "market_context.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-fx", action="store_true", help="从 TuShare 取离岸人民币日线并封存")
    if parser.parse_args().fetch_fx:
        fetch_fx()
    else:
        run()
