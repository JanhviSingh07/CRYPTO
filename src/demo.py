"""Run the starter end-to-end with deterministic offline fixture data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS, build_features
from src.synthetic.inject_pump_dump import inject_pump_dump


def make_fixture():
    rng = np.random.default_rng(2025)
    times = pd.date_range("2025-01-01", periods=120, freq="min", tz="UTC")
    close = 100 * np.exp(rng.normal(0, 0.001, len(times)).cumsum())
    opening = np.r_[100, close[:-1]]
    volume = rng.uniform(1, 5, len(times))
    return pd.DataFrame({
        "symbol": "DEMOUSDT", "open_time": times,
        "close_time": times + pd.Timedelta(milliseconds=59_999),
        "open": opening, "high": np.maximum(opening, close) * 1.001,
        "low": np.minimum(opening, close) * 0.999, "close": close,
        "volume": volume, "quote_volume": close * volume,
        "trade_count": rng.integers(5, 30, len(times)),
        "taker_buy_base": volume * 0.5, "taker_buy_quote": volume * close * 0.5,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/processed/demo"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original = make_fixture()
    altered, event = inject_pump_dump(original, "DEMOUSDT", "2025-01-01T01:00Z")
    features = build_features(altered)
    original.to_csv(args.out / "fixture_candles.csv", index=False)
    features.to_csv(args.out / "fixture_features.csv", index=False)
    pd.DataFrame([event]).to_csv(args.out / "fixture_events.csv", index=False)
    print(f"{len(features)} fixture candles, {len(FEATURE_COLUMNS)} features, "
          f"{features['feature_ready'].sum()} scoreable rows, 1 injected event. "
          f"Outputs: {args.out}")


if __name__ == "__main__":
    main()
