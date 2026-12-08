"""Build trailing features available at close of each observed minute."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .windows import contiguous_runs, read_bars

WINDOWS = (5, 15, 30)
FEATURE_COLUMNS = ("range_fraction", "buyer_volume_fraction") + tuple(
    f"{measure}_{window}m"
    for window in WINDOWS
    for measure in ("log_return", "return_volatility", "volume_log_ratio", "trades_log_ratio")
)


def _compute_for_run(bars):
    result = bars.copy()
    log_close = np.log(bars["close"])
    minute_return = log_close.diff()
    result["range_fraction"] = (bars["high"] - bars["low"]) / bars["open"]
    result["buyer_volume_fraction"] = bars["taker_buy_base"] / bars["volume"].replace(0, np.nan)
    result["buyer_volume_fraction"] = result["buyer_volume_fraction"].fillna(0.0)
    for window in WINDOWS:
        result[f"log_return_{window}m"] = log_close.diff(window)
        result[f"return_volatility_{window}m"] = minute_return.rolling(window).std(ddof=0)
        for column, measure in (("volume", "volume_log_ratio"), ("trade_count", "trades_log_ratio")):
            log_value = np.log1p(bars[column])
            result[f"{measure}_{window}m"] = log_value - log_value.shift().rolling(window).mean()
    return result


def build_features(frame):
    bars = read_bars(frame)
    result = pd.concat([_compute_for_run(run) for _, run in contiguous_runs(bars)])
    result["feature_ready"] = result[list(FEATURE_COLUMNS)].notna().all(axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build_features(pd.read_csv(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"Wrote {len(result):,} candles and {len(FEATURE_COLUMNS)} features to {args.out} "
          f"({result['feature_ready'].sum():,} scoreable rows)")


if __name__ == "__main__":
    main()
