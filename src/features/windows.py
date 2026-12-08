"""Shared time ordering and data validation for offline and live pipelines."""
import numpy as np
import pandas as pd

from src.ingestion.historical_loader import BAR_COLUMNS, ONE_MINUTE


def read_bars(frame):
    bars = frame.copy()
    for column in ("open_time", "close_time"):
        bars[column] = pd.to_datetime(bars[column], utc=True, format="mixed")
    bars = bars.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    if bars.empty or bars[["symbol", "open_time", "close_time"]].isna().any().any():
        raise ValueError("Candles must have a pair and both timestamps")
    if bars.duplicated(["symbol", "open_time"]).any():
        raise ValueError("Duplicate symbol/open_time")
    if ((bars["open_time"] != bars["open_time"].dt.floor("min")).any()
            or (bars["close_time"] < bars["open_time"]).any()
            or (bars["close_time"] >= bars["open_time"] + ONE_MINUTE).any()):
        raise ValueError("Expected valid one-minute UTC candles")
    bars[list(BAR_COLUMNS)] = bars[list(BAR_COLUMNS)].apply(pd.to_numeric)
    if not np.isfinite(bars[list(BAR_COLUMNS)].to_numpy(dtype=float)).all():
        raise ValueError("Candle values must be finite")
    prices = bars[["open", "high", "low", "close"]]
    if (prices <= 0).any().any() or (bars[list(BAR_COLUMNS[4:])] < 0).any().any():
        raise ValueError("Expected positive prices and nonnegative volumes/counts")
    if ((bars["high"] != prices.max(axis=1)) | (bars["low"] != prices.min(axis=1))).any():
        raise ValueError("Invalid OHLC high/low")
    if (bars["taker_buy_base"] > bars["volume"]).any():
        raise ValueError("Taker-buy base volume exceeds total base volume")
    return bars


def contiguous_runs(bars):
    boundaries = (bars["symbol"].ne(bars["symbol"].shift())
                  | bars["open_time"].diff().ne(ONE_MINUTE))
    return bars.groupby(boundaries.cumsum(), sort=False)
