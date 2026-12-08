"""Collect one-minute candles from REST or existing Binance archive ZIPs."""
import argparse
import csv
import io
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from .binance_client import fetch_klines

BINANCE_COLUMNS = (
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trade_count", "taker_buy_base", "taker_buy_quote", "ignore",
)
BAR_COLUMNS = ("open", "high", "low", "close", "volume", "quote_volume", "trade_count",
               "taker_buy_base", "taker_buy_quote")
ONE_MINUTE = pd.Timedelta(minutes=1)


def utc_minute(value):
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tz is None else stamp.tz_convert("UTC")
    if stamp != stamp.floor("min"):
        raise ValueError("Use minute-aligned UTC start and end times")
    return stamp


def parse_exchange_time(values):
    integers = pd.to_numeric(values).astype("int64")
    microseconds = integers.abs() >= 10**14
    return pd.to_datetime(integers.where(microseconds, integers * 1000), unit="us", utc=True)


def archive_rows(paths, symbol):
    for path in paths:
        if not path.name.startswith(f"{symbol}-1m-"):
            raise ValueError(f"Expected a {symbol}-1m-* archive, received {path.name}")
        with ZipFile(path) as archive:
            csv_files = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(csv_files) != 1:
                raise ValueError(f"Expected one CSV in {path}")
            with archive.open(csv_files[0]) as raw:
                rows = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
                yield from (row for row in rows if row and row[0] != "open_time")


def collect(symbol, start, end, archives=()):
    symbol = symbol.upper()
    if not re.fullmatch(r"[A-Z0-9]{5,25}", symbol):
        raise ValueError("Expected a Binance pair such as BTCUSDT")
    start, end = utc_minute(start), utc_minute(end)
    if start >= end or end > pd.Timestamp.now(tz="UTC").floor("min"):
        raise ValueError("Choose a nonempty historical range of closed candles")
    rows = archive_rows(archives, symbol) if archives else fetch_klines(
        symbol, start.value // 1_000_000, end.value // 1_000_000
    )
    frame = pd.DataFrame(rows, columns=BINANCE_COLUMNS)
    frame["open_time"] = parse_exchange_time(frame["open_time"])
    frame["close_time"] = parse_exchange_time(frame["close_time"])
    frame = frame.loc[frame["open_time"].ge(start) & frame["open_time"].lt(end)].copy()
    if frame.empty:
        raise ValueError(f"No candles found for {symbol} in the requested range")
    frame = frame[["open_time", "close_time", *BAR_COLUMNS]]
    frame[list(BAR_COLUMNS)] = frame[list(BAR_COLUMNS)].apply(pd.to_numeric)
    frame = frame.drop_duplicates().sort_values("open_time").reset_index(drop=True)
    if frame["open_time"].duplicated().any():
        raise ValueError("Conflicting candles share an open time")
    frame.insert(0, "symbol", symbol)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbol")
    parser.add_argument("start", help="Inclusive UTC minute")
    parser.add_argument("end", help="Exclusive UTC minute")
    parser.add_argument("--archive", type=Path, nargs="+", default=())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = collect(args.symbol, args.start, args.end, args.archive)
    expected = int((utc_minute(args.end) - utc_minute(args.start)) / ONE_MINUTE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"Wrote {len(frame):,} closed candles to {args.out} "
          f"({expected - len(frame):,} requested minutes absent)")


if __name__ == "__main__":
    main()
