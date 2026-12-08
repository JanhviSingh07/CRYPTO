"""Build labeled one-minute rows for the price-volume baseline."""

import argparse
from pathlib import Path

import pandas as pd

from src.features.engineering import build_features
from src.ingestion.audit_binance_events import load_month

MINUTE = pd.Timedelta(minutes=1)
DAY = pd.Timedelta(days=1)
HISTORY = 30 * MINUTE
RECOVERY = 30 * MINUTE
VALIDATION_START = pd.Timestamp("2020-01-01", tz="UTC")
TEST_START = pd.Timestamp("2020-07-01", tz="UTC")
ACTIVE_SPLITS = ("train", "validation", "test_chronological", "test_unseen_coin")


def pair_days(events):
    """Yield each monitored UTC day once per pair and split."""
    selected = set()
    for event in events.itertuples(index=False):
        first_day = event.event_time_utc.normalize()
        last_day = (event.window_end_exclusive_utc - MINUTE).normalize()
        for day in pd.date_range(first_day, last_day, freq="D"):
            selected.add((event.pair, day, event.split))
    return sorted(selected)


def day_features(pair, day, split, archive_dir):
    symbol = pair.replace("/", "")
    start = day - HISTORY
    if split == "validation":
        start = max(start, VALIDATION_START)
    elif split.startswith("test_"):
        start = max(start, TEST_START)
    first_month = start.normalize().replace(day=1)
    last_month = day.replace(day=1)
    frames = []
    for month in dict.fromkeys((first_month, last_month)):
        name = f"{symbol}-1m-{month:%Y-%m}.zip"
        if not (archive_dir / name).is_file():
            if month == last_month:
                raise FileNotFoundError(f"Expected cached archive {name}")
            continue
        bars, _, _ = load_month(symbol, month, archive_dir)
        frames.append(bars.loc[bars["open_time"].ge(start) & bars["open_time"].lt(day + DAY)])
    bars = pd.concat(frames, ignore_index=True)
    if bars.empty:
        raise ValueError(f"No candles for {pair} on {day.date()}")
    features = build_features(bars)
    return features.loc[features["open_time"].ge(day) & features["feature_ready"]].copy()


def annotate(rows, events, split):
    """Mark pre-peak rows and mask the recovery periods of known events."""
    times = rows["close_time"]
    positive = pd.Series(False, index=rows.index)
    excluded = positive.copy()
    for event in events.itertuples(index=False):
        start = event.event_time_utc
        peak = event.peak_close_time_utc
        if event.split == split:
            positive |= times.ge(start) & times.lt(peak)
        excluded |= times.between(start, peak + RECOVERY, inclusive="left")
    rows["row_label"] = "background"
    rows.loc[excluded, "row_label"] = "excluded_event_or_recovery"
    rows.loc[positive, "row_label"] = "pre_peak"
    rows["split"] = split
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path(
        "data/processed/binance_event_splits.csv"
    ))
    parser.add_argument("--archive-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path(
        "data/processed/baseline_rows.csv"
    ))
    args = parser.parse_args()

    events = pd.read_csv(args.events)
    times = ("event_time_utc", "peak_close_time_utc", "window_end_exclusive_utc")
    for column in times:
        events[column] = pd.to_datetime(events[column], utc=True, format="ISO8601")
    if events[list(times)].isna().any().any():
        parser.error("The event split file must contain a timestamp and peak for every row")
    active = events.loc[events["split"].isin(ACTIVE_SPLITS)]
    days = pair_days(active)
    if not days:
        parser.error("The event split file has no active pair-days")
    by_pair = {pair: group for pair, group in events.groupby("pair")}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial_path = args.out.with_suffix(args.out.suffix + ".part")
    counts = []
    with partial_path.open("w", newline="", encoding="utf-8") as output:
        for index, (pair, day, split) in enumerate(days, start=1):
            rows = day_features(pair, day, split, args.archive_dir)
            rows = annotate(rows, by_pair[pair], split)
            rows.insert(0, "pair", pair)
            rows.to_csv(output, index=False, header=index == 1)
            counts.append(rows["row_label"].value_counts().rename(split))
            if index % 25 == 0 or index == len(days):
                print(f"{index}/{len(days)} pair-days processed", flush=True)
    partial_path.replace(args.out)
    summary = pd.DataFrame(counts).fillna(0).groupby(level=0).sum().astype(int)
    print(summary.to_string())
    print(f"Saved baseline rows to {args.out}")


if __name__ == "__main__":
    main()
