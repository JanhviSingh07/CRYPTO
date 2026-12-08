"""Audit one-minute Binance Spot archive coverage for documented events."""

import argparse
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import BadZipFile

import pandas as pd

from src.ingestion.historical_loader import collect

ARCHIVE_BASE = "https://data.binance.vision/data/spot/monthly/klines"
MINUTES_BEFORE = 30
MINUTES_AFTER = 15


def archive_file(symbol, month, archive_dir):
    month_text = month.strftime("%Y-%m")
    name = f"{symbol}-1m-{month_text}.zip"
    archive = archive_dir / name
    if archive.exists():
        return archive
    partial = archive.with_suffix(".zip.part")
    try:
        with urlopen(f"{ARCHIVE_BASE}/{symbol}/1m/{name}", timeout=30) as response:
            with partial.open("wb") as destination:
                shutil.copyfileobj(response, destination)
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    return archive


@lru_cache(maxsize=4)
def load_month(symbol, month, archive_dir):
    archive = archive_file(symbol, month, archive_dir)
    with archive.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    bars = collect(symbol, month, month + pd.offsets.MonthBegin(1), [archive])
    return bars, archive.name, digest


def audit_event(event, archive_dir):
    start = event.event_time_utc
    window_start = start - pd.Timedelta(minutes=MINUTES_BEFORE)
    window_end = start + pd.Timedelta(minutes=MINUTES_AFTER)
    expected = pd.date_range(window_start, periods=MINUTES_BEFORE + MINUTES_AFTER, freq="min")
    months = expected.normalize().map(lambda stamp: stamp.replace(day=1)).unique()
    symbol = event.pair.replace("/", "")
    result = {
        "event_id": f"{symbol}-{start:%Y%m%dT%H%MZ}",
        "exchange": "Binance",
        "pair": event.pair,
        "event_time_utc": start.isoformat(),
        "timestamp_precision": "minute",
        "label_type": "documented",
        "source_commit": event.source_commit,
        "groups": event.groups,
        "source_row_count": event.source_row_count,
        "window_start_utc": window_start.isoformat(),
        "window_end_exclusive_utc": window_end.isoformat(),
        "expected_candles": len(expected),
        "observed_candles": 0,
        "missing_minutes": len(expected),
        "coverage_status": "",
        "detail": "",
        "archives": "",
        "archive_sha256": "",
        "peak_close_time_utc": "",
        "peak_close_btc": "",
        "seconds_from_announcement_to_peak": "",
    }
    frames, archive_names, hashes, errors = [], [], [], []
    for month in months:
        try:
            bars, name, digest = load_month(symbol, month, archive_dir)
        except HTTPError as exc:
            status = "missing_archive" if exc.code == 404 else "archive_error"
            errors.append((status, f"{month:%Y-%m}: HTTP {exc.code}"))
        except (URLError, OSError, ValueError, BadZipFile) as exc:
            errors.append(("archive_error", f"{month:%Y-%m}: {exc}"))
        else:
            frames.append(bars.loc[bars["open_time"].isin(expected)])
            archive_names.append(name)
            hashes.append(digest)
    result["archives"] = "|".join(archive_names)
    result["archive_sha256"] = "|".join(hashes)
    if frames:
        candles = pd.concat(frames, ignore_index=True).sort_values("close_time")
        result["observed_candles"] = candles["open_time"].nunique()
        result["missing_minutes"] = len(expected) - result["observed_candles"]
    if errors:
        result["coverage_status"] = (
            "archive_error" if any(status == "archive_error" for status, _ in errors)
            else "missing_archive"
        )
        result["detail"] = " | ".join(detail for _, detail in errors)
        return result
    if result["missing_minutes"]:
        result["coverage_status"] = "candle_gaps"
        return result
    window = candles.loc[candles["close_time"].between(start, window_end)]
    if len(window) != MINUTES_AFTER or window["close"].isna().any():
        result["coverage_status"] = "invalid_peak_window"
        return result
    peak = window.loc[window["close"].idxmax()]
    result["coverage_status"] = "complete"
    result["peak_close_time_utc"] = peak["close_time"].isoformat()
    result["peak_close_btc"] = peak["close"]
    result["seconds_from_announcement_to_peak"] = (
        peak["close_time"] - start
    ).total_seconds()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path(
        "data/processed/binance_events_deduplicated.csv"
    ))
    parser.add_argument("--archive-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path(
        "data/processed/binance_event_coverage.csv"
    ))
    args = parser.parse_args()
    events = pd.read_csv(args.events, keep_default_na=False)
    if events.empty:
        parser.error("The event CSV is empty")
    events["event_time_utc"] = pd.to_datetime(events["event_time_utc"], utc=True)
    events = events.sort_values(["pair", "event_time_utc"])
    args.archive_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for index, event in enumerate(events.itertuples(index=False), start=1):
        result = audit_event(event, args.archive_dir)
        results.append(result)
        if index == 1 or index % 10 == 0 or index == len(events):
            print(f"{index}/{len(events)}  {result['pair']}  {result['coverage_status']}", flush=True)
    audit = pd.DataFrame(results).sort_values(["event_time_utc", "pair"])
    audit.to_csv(args.out, index=False)
    print(audit["coverage_status"].value_counts().to_string())
    print(f"Saved {len(audit)} event audits to {args.out}")


if __name__ == "__main__":
    main()
