"""Adapt closed market candles to the shared historical feature pipeline."""

import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS, WINDOWS, build_features
from src.ingestion.historical_loader import BAR_COLUMNS, collect

MINUTE_MS = 60_000
WARMUP = max(WINDOWS) + 1
HISTORY_MINUTES = 60


def history(symbol, start_ms, end_ms):
    bars = collect(symbol, pd.to_datetime(start_ms, unit="ms", utc=True),
                   pd.to_datetime(end_ms, unit="ms", utc=True))
    return [{
        "open_ms": bar.open_time.value // 1_000_000,
        "close_ms": bar.close_time.value // 1_000_000,
        "source": "rest", "received_ms": None,
        **{name: float(getattr(bar, name)) for name in BAR_COLUMNS},
    } for bar in bars.itertuples(index=False)]


def latest_features(symbol, candles):
    if not candles:
        return {"state": "warming_up", "consecutive_candles": 0, "required_candles": WARMUP}
    consecutive = 1
    for left, right in zip(reversed(candles[:-1]), reversed(candles[1:])):
        if right["open_ms"] - left["open_ms"] != MINUTE_MS:
            break
        consecutive += 1
    result = {"state": "warming_up", "consecutive_candles": consecutive, "required_candles": WARMUP}
    if consecutive < WARMUP:
        return result
    bars = pd.DataFrame.from_records(candles[-WARMUP:])
    bars["symbol"] = symbol
    bars["open_time"] = pd.to_datetime(bars["open_ms"], unit="ms", utc=True)
    bars["close_time"] = pd.to_datetime(bars["close_ms"], unit="ms", utc=True)
    final = build_features(bars).iloc[-1]
    if not final["feature_ready"]:
        raise ValueError("A full contiguous window did not produce ready features.")
    return {**result, "state": "ready", "values": {name: float(final[name]) for name in FEATURE_COLUMNS},
            "close_ms": int(final["close_ms"]), "source": final["source"]}


def compare_with_offline(symbol, observed):
    last_open = observed["close_ms"] // MINUTE_MS * MINUTE_MS
    # Fetch the equivalent raw candles independently of the live buffer.
    candles = history(symbol, last_open - (WARMUP - 1) * MINUTE_MS, last_open + MINUTE_MS)
    offline = latest_features(symbol, candles)
    if offline["state"] != "ready" or offline["close_ms"] != observed["close_ms"]:
        raise ValueError("REST history has not yet returned the complete candle window.")
    live = np.array([observed["values"][name] for name in FEATURE_COLUMNS])
    batch = np.array([offline["values"][name] for name in FEATURE_COLUMNS])
    equal = np.isclose(live, batch, rtol=1e-9, atol=1e-10)
    return {
        "passed": bool(equal.all()), "features": len(FEATURE_COLUMNS),
        "close_ms": observed["close_ms"], "max_absolute_difference": float(np.max(np.abs(live - batch))),
        "mismatched_features": [name for name, good in zip(FEATURE_COLUMNS, equal) if not good],
    }
