"""Inject a labeled price/volume shock into copied historical candles."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.windows import read_bars
from src.ingestion.historical_loader import ONE_MINUTE, utc_minute

VOLUME_COLUMNS = ["volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]


def inject_pump_dump(frame, symbol, onset, seed=42, rise_minutes=5, recovery_minutes=10):
    """Return altered candles and event metadata; split source data before calling."""
    if min(rise_minutes, recovery_minutes) < 1:
        raise ValueError("Both phases require at least one minute")
    bars = read_bars(frame)
    if "synthetic_phase" in bars or "synthetic_event_id" in bars:
        raise ValueError("Inject into original background candles")
    symbol, onset = symbol.upper(), utc_minute(onset)
    event_id = f"synthetic-{symbol}-{onset.strftime('%Y%m%dT%H%MZ')}-{seed}"
    expected = pd.date_range(onset, periods=rise_minutes + recovery_minutes, freq="min")
    mask = bars["symbol"].eq(symbol) & bars["open_time"].isin(expected)
    if not pd.DatetimeIndex(bars.loc[mask, "open_time"]).equals(expected):
        raise ValueError("The requested event needs a contiguous, complete candle interval")

    rng = np.random.default_rng(seed)
    amplitude = rng.uniform(0.08, 0.24)
    rise = np.linspace(amplitude / rise_minutes, amplitude, rise_minutes)
    recovery = np.linspace(amplitude, 0.0, recovery_minutes + 1)[1:]
    shock = np.concatenate([rise, recovery])
    start_shock = np.concatenate([[0.0], shock[:-1]])
    end_scale, start_scale = 1 + shock, 1 + start_shock
    bars = bars.astype({col: float for col in ["open", "high", "low", "close", *VOLUME_COLUMNS]})
    bars.loc[mask, "open"] *= start_scale
    bars.loc[mask, "close"] *= end_scale
    bars.loc[mask, "high"] *= np.maximum(start_scale, end_scale)
    bars.loc[mask, "low"] *= np.minimum(start_scale, end_scale)
    volume_scale = 1 + rng.uniform(1.5, 4.0) * np.maximum(shock, start_shock) / amplitude
    bars.loc[mask, VOLUME_COLUMNS] *= volume_scale[:, None]
    bars.loc[mask, ["quote_volume", "taker_buy_quote"]] *= end_scale[:, None]
    bars.loc[mask, "trade_count"] = np.rint(bars.loc[mask, "trade_count"] * volume_scale).astype(int)

    bars["synthetic_event_id"] = ""
    bars["synthetic_phase"] = "background"
    bars.loc[mask, "synthetic_event_id"] = event_id
    bars.loc[mask, "synthetic_phase"] = ["rise"] * rise_minutes + ["recovery"] * recovery_minutes
    return bars, {
        "event_id": event_id, "kind": "synthetic", "symbol": symbol, "onset_utc": onset.isoformat(),
        "end_exclusive_utc": (expected[-1] + ONE_MINUTE).isoformat(), "seed": seed,
        "rise_minutes": rise_minutes, "recovery_minutes": recovery_minutes,
        "injected_price_amplitude": amplitude,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--onset", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rise-minutes", type=int, default=5)
    parser.add_argument("--recovery-minutes", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    args = parser.parse_args()
    if len({path.resolve() for path in (args.input, args.out, args.events)}) != 3:
        parser.error("Input, output candles and event manifest need distinct paths")
    bars, event = inject_pump_dump(
        pd.read_csv(args.input), args.symbol, args.onset, args.seed, args.rise_minutes,
        args.recovery_minutes
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.events.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(args.out, index=False)
    pd.DataFrame([event]).to_csv(args.events, index=False)
    print(f"Wrote {event['event_id']} and its event manifest")


if __name__ == "__main__":
    main()
