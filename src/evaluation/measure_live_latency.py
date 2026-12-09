"""Measure closed Binance candle to backend score latency from the local live API."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median, quantiles
import time
from urllib.request import urlopen

METRICS = ("close_to_receive_ms", "receive_to_score_ms", "close_to_score_ms")
SAMPLE_FIELDS = (
    "close_ms", "close_utc", "received_ms", *METRICS,
    "first_score_in_session", "gap_repair_attempted",
)


def fetch_samples(url):
    with urlopen(url, timeout=5) as reply:
        payload = json.load(reply)
    if "latency_samples" not in payload:
        raise ValueError("The local backend does not expose timing samples. Apply the update and restart it.")
    return payload["latency_samples"]


def collect(url, target, timeout):
    initial = fetch_samples(url)
    after = max((sample["close_ms"] for sample in initial), default=-1)
    samples = []
    deadline = time.monotonic() + timeout
    print(f"Waiting for {target} newly scored one-minute candles...", flush=True)
    while len(samples) < target and time.monotonic() < deadline:
        try:
            available = fetch_samples(url)
        except OSError as exc:
            print(f"Local API temporarily unavailable ({exc}). Retrying...", flush=True)
        else:
            for sample in sorted(available, key=lambda row: row["close_ms"]):
                if sample["close_ms"] <= after:
                    continue
                after = sample["close_ms"]
                sample["close_utc"] = datetime.fromtimestamp(after / 1000, timezone.utc).isoformat()
                samples.append(sample)
                print(
                    f"{len(samples):2d}/{target}  {sample['close_utc']}  "
                    f"close to score {sample['close_to_score_ms']:.1f} ms",
                    flush=True,
                )
                if len(samples) == target:
                    return samples
        time.sleep(min(2, max(0, deadline - time.monotonic())))
    return samples


def summarize(samples):
    valid_wall_clock = [row for row in samples if row["close_to_receive_ms"] >= 0]
    summary = {
        "scored_candles": len(samples),
        "negative_clock_samples": len(samples) - len(valid_wall_clock),
        "first_score_in_session_samples": sum(row["first_score_in_session"] for row in samples),
        "gap_repair_samples": sum(row["gap_repair_attempted"] for row in samples),
        "metrics_ms": {},
    }
    for name in METRICS:
        usable = samples if name == "receive_to_score_ms" else valid_wall_clock
        values = [row[name] for row in usable]
        if values:
            p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else None
            summary["metrics_ms"][name] = {
                "n": len(values), "median": median(values), "p95": p95, "max": max(values)
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/live")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/live_latency"))
    args = parser.parse_args()
    if args.samples < 1 or args.timeout_s < 1:
        parser.error("Sample count and timeout must be positive.")
    try:
        samples = collect(args.url, args.samples, args.timeout_s)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Could not collect latency samples: {exc}\n")
    if not samples:
        parser.exit(1, "No scored candles received before timeout. Check the dashboard live status.\n")

    summary = summarize(samples)
    summary["target_candles"] = args.samples
    summary["complete"] = len(samples) == args.samples
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "live_latency_samples.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(samples)
    (args.out_dir / "live_latency_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nCollected {len(samples)}/{args.samples} scored candles.")
    for name, metrics in summary["metrics_ms"].items():
        p95 = "n/a" if metrics["p95"] is None else f"{metrics['p95']:.1f} ms"
        print(f"{name}: n={metrics['n']}, median {metrics['median']:.1f} ms, "
              f"p95 {p95}, max {metrics['max']:.1f} ms")
    if summary["negative_clock_samples"]:
        print(f"Negative close-to-receive samples excluded from wall-clock measures: {summary['negative_clock_samples']}")
    print(f"Saved latency samples and summary to {args.out_dir}")


if __name__ == "__main__":
    main()
