"""日分区行情、交易日历及可续算的技术指标历史。"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..factors.technical_indicators import MacdState, price_digest

START = "20050104"
PRICE_LOOKBACK_DAYS = 250


def day_path(root: Path, area: str, day: str) -> Path:
    return root / area / f"{day[:4]}-{day[4:6]}-{day[6:]}.parquet"


def align_adjusted_prices(prices: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """以报价证券为行域连接两张原始日表；无对应因子的证券保留空复权价。"""
    quoted = prices.set_index("ts_code")
    factor = factors.set_index("ts_code").adj_factor.reindex(quoted.index).astype("float64")
    quoted["adj_factor"] = factor
    quoted["close_adj"] = quoted["close"].astype("float64") * factor
    return quoted


def market_calendar(root: Path) -> list[str]:
    frame = pd.read_parquet(
        root / "raw/trade_cal.parquet", columns=["exchange", "cal_date", "is_open"]
    )
    dates = frame.loc[frame.exchange.eq("SSE") & frame.is_open.eq(1), "cal_date"].astype(str)
    sessions = sorted(dates[dates.ge(START)].unique())
    if not sessions or sessions[0] != START:
        raise ValueError(f"A2.0 SSE 日历缺少 MACD 起点 {START}")
    return sessions


class MarketSources:
    """按实际读取字节校对证券键、交易日与 MACD 输入前缀。"""

    def __init__(self, root: Path, days: list[str]) -> None:
        self.root = root
        self.days = days
        self.positions = {day: i for i, day in enumerate(days)}
        self.checkpoints = root / "features/a20_macd"
        self.state = MacdState(days, START)
        self.pins: dict[Path, str] = {}
        self.market_cache: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()

    def day(self, area: str, day: str, columns: list[str], optional: bool = False) -> pd.DataFrame:
        path = day_path(self.root, area, day)
        keys = ["trade_date", "ts_code"]
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            if not optional:
                raise
            self.pins[path] = "missing"
            return pd.DataFrame(
                {c: pd.Series(dtype=str if c in keys else float) for c in keys + columns}
            )
        self.pins[path] = price_digest(payload)
        frame = pq.read_table(pa.BufferReader(payload), columns=keys + columns).to_pandas()
        if not frame.trade_date.eq(day).all() or not frame.ts_code.is_unique:
            raise ValueError(f"A2.0 分区日期或证券键错误 {path}")
        return frame

    def prices(self, day: str, detail: list[str] | None = None) -> tuple[pd.DataFrame, str]:
        prices = self.day("raw/daily", day, ["close", *(detail or [])])
        factors = self.day("raw/adj_factor", day, ["adj_factor"], optional=True)
        return align_adjusted_prices(prices, factors), self._fingerprint(day, self.pins)

    def _fingerprint(self, day: str, pins: dict[Path, str]) -> str:
        daily, adj = (
            pins[day_path(self.root, area, day)] for area in ("raw/daily", "raw/adj_factor")
        )
        return price_digest(f"{day}:{daily}:{adj}".encode())

    def _restore(self, target: str) -> None:
        candidates = {p.stem: p for p in self.checkpoints.glob("*.npz") if p.name[:8] <= target}
        if not candidates:
            return
        matches = []
        until = max(name[:8] for name in candidates)
        prefix = self.state.prefix
        for day in self.days[: self.positions[target] + 1]:
            if day > until:
                break
            for area in ("raw/daily", "raw/adj_factor"):
                path = day_path(self.root, area, day)
                if area == "raw/adj_factor" and not path.is_file():
                    self.pins[path] = "missing"
                else:
                    with path.open("rb") as stream:
                        self.pins[path] = hashlib.file_digest(stream, "sha256").hexdigest()
            prefix = price_digest(f"{prefix}:{self._fingerprint(day, self.pins)}".encode())
            name = f"{day}_{prefix}"
            if name in candidates:
                matches.append((candidates[name], prefix))
        if matches:
            path, prefix = matches[-1]
            self.state = MacdState.load(path, self.days, START, prefix)

    def macd(self, day: str) -> pd.Series:
        """校验历史原件前缀，顺序推进；历史输入修订从最近同前缀检查点复算。"""
        target = self.positions[day]
        if self.state.n_days > target + 1:
            self.state = MacdState(self.days, START)
        if not self.state.n_days:
            self._restore(day)
        for index in range(self.state.n_days, target + 1):
            current = self.days[index]
            prices, pin = self.prices(current)
            self.state.step(current, prices.close_adj, pin)
            if index % 250 == 249 or index == target:
                self.checkpoints.mkdir(parents=True, exist_ok=True)
                path = self.checkpoints / f"{current}_{self.state.prefix}.npz"
                if not path.exists():
                    self.state.save(path)
        prices, pin = self.prices(day)
        return self.state.step(day, prices.close_adj, pin)
