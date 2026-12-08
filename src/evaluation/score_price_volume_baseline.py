"""Select a price-volume alert threshold on validation and evaluate it on test."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

RETURN_SCALE = np.log1p(0.01)
VOLUME_SCALE = np.log(2.0)
COOLDOWN = pd.Timedelta(minutes=15)
ALERT_BUDGET = 1.0
THRESHOLDS = [quarter / 4 for quarter in range(2, 41)]
LEAD_MINUTES = (0, 1, 3, 5)
PANELS = ("validation", "test_chronological", "test_unseen_coin")


def average_precision(rows):
    """Compute non-interpolated AP, grouping tied scores."""
    eligible = rows.loc[rows["row_label"].isin(["pre_peak", "background"])]
    positive = eligible["row_label"].eq("pre_peak")
    if not positive.any():
        return None
    ranked = (
        eligible.assign(positive=positive)
        .groupby("score", sort=True)["positive"]
        .agg(["sum", "size"])
        .iloc[::-1]
    )
    precision = ranked["sum"].cumsum() / ranked["size"].cumsum()
    return float((precision * ranked["sum"]).sum() / positive.sum())


def evaluate_alerts(rows, events, threshold):
    """Emit alerts by candle close and match each alert to at most one event."""
    by_pair = defaultdict(list)
    for event in events.sort_values(["peak_close_time_utc", "event_id"]).itertuples(index=False):
        by_pair[event.pair].append(event)

    alerts, leads, matched, last_alert = [], [], set(), {}
    background_alerts = 0
    background_minutes = int(rows["row_label"].eq("background").sum())
    if threshold is not None:
        candidates = rows.loc[rows["score"].ge(threshold)]
        for candidate in candidates.itertuples(index=False):
            pair, timestamp = candidate.pair, candidate.close_time
            previous = last_alert.get(pair)
            if previous is not None and timestamp - previous < COOLDOWN:
                continue
            last_alert[pair] = timestamp
            event_id, lead = "", None
            for event in by_pair.get(pair, ()):
                if event.event_id in matched:
                    continue
                if event.event_time_utc <= timestamp < event.peak_close_time_utc:
                    event_id = event.event_id
                    lead = (event.peak_close_time_utc - timestamp).total_seconds()
                    matched.add(event_id)
                    leads.append(lead)
                    break
            if candidate.row_label == "background":
                background_alerts += 1
            alerts.append({
                "pair": pair,
                "alert_close_time_utc": timestamp,
                "score": candidate.score,
                "row_label": candidate.row_label,
                "matched_event_id": event_id,
                "lead_seconds": lead,
            })

    coin_days = background_minutes / 1440
    metrics = {
        "evaluable_events": len(events),
        "matched_events": len(leads),
        "emitted_alerts": len(alerts),
        "unmatched_background_alerts": background_alerts,
        "eligible_background_coin_days": coin_days,
        "unmatched_alerts_per_coin_day": background_alerts / coin_days if coin_days else None,
        "mean_lead_seconds": float(np.mean(leads)) if leads else None,
        "median_lead_seconds": float(np.median(leads)) if leads else None,
        "lead_q25_seconds": float(np.quantile(leads, 0.25)) if leads else None,
        "lead_q75_seconds": float(np.quantile(leads, 0.75)) if leads else None,
    }
    for minutes in LEAD_MINUTES:
        hits = sum(lead >= minutes * 60 for lead in leads)
        metrics[f"hits_ge_{minutes}m"] = hits
        metrics[f"recall_ge_{minutes}m"] = hits / len(events) if len(events) else None
    return metrics, alerts


def choose_threshold(rows, events):
    eligible = []
    for threshold in THRESHOLDS:
        metrics, _ = evaluate_alerts(rows, events, threshold)
        rate = metrics["unmatched_alerts_per_coin_day"]
        if rate is not None and rate <= ALERT_BUDGET:
            key = (
                metrics["hits_ge_1m"], metrics["hits_ge_0m"],
                metrics["hits_ge_3m"], metrics["hits_ge_5m"], -rate, threshold,
            )
            eligible.append((key, threshold))
    return max(eligible)[1] if eligible else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/processed/baseline_rows.csv"))
    parser.add_argument("--events", type=Path, default=Path("data/processed/binance_event_splits.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/price_volume_baseline"))
    args = parser.parse_args()

    columns = ["pair", "close_time", "split", "row_label", "log_return_5m", "volume_log_ratio_5m"]
    rows = pd.read_csv(args.rows, usecols=columns)
    rows = rows.loc[rows["split"].isin(PANELS)].copy()
    rows["close_time"] = pd.to_datetime(rows["close_time"], utc=True, format="ISO8601")
    rows["score"] = np.minimum(
        rows["log_return_5m"] / RETURN_SCALE, rows["volume_log_ratio_5m"] / VOLUME_SCALE
    )
    rows = rows.sort_values(["pair", "close_time"])
    events = pd.read_csv(args.events)
    for name in ("event_time_utc", "peak_close_time_utc"):
        events[name] = pd.to_datetime(events[name], utc=True, format="ISO8601")
    if rows.duplicated(["pair", "close_time"]).any():
        parser.error("Duplicate scoring candle found")
    if not np.isfinite(rows["score"]).all() or rows["close_time"].isna().any():
        parser.error("Scoring rows must have finite features and valid close times")
    if not rows.loc[rows["split"].eq("validation"), "row_label"].eq("background").any():
        parser.error("Validation needs eligible background rows")
    if events.loc[events["split"].isin(PANELS),
                  ["event_time_utc", "peak_close_time_utc"]].isna().any().any():
        parser.error("Evaluated events must have valid announcement and peak times")

    validation_rows = rows.loc[rows["split"].eq("validation")]
    validation_events = events.loc[events["split"].eq("validation")]
    threshold = choose_threshold(validation_rows, validation_events)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    policy = {
        "threshold": threshold,
        "null_threshold_means": "no alerts",
        "threshold_grid": THRESHOLDS,
        "selection": (
            "maximize validation hits in order >= 1m, >= 0m, >= 3m, >= 5m, "
            "then minimize background alert rate, then prefer higher threshold"
        ),
        "budget_background_alerts_per_coin_day": ALERT_BUDGET,
        "cooldown_minutes": COOLDOWN.total_seconds() / 60,
        "score": "min(log_return_5m / log(1.01), volume_log_ratio_5m / log(2))",
        "background_coin_day": "1440 eligible background minutes on sampled event pair-days",
        "alert_time": "candle close, with zero processing delay",
    }
    (args.out_dir / "policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")

    results, emitted = [], []
    for split in PANELS:
        panel = rows.loc[rows["split"].eq(split)]
        panel_events = events.loc[events["split"].eq(split)]
        metrics, alerts = evaluate_alerts(panel, panel_events, threshold)
        counts = panel["row_label"].value_counts()
        results.append({
            "split": split,
            "average_precision": average_precision(panel),
            "pre_peak_rows": int(counts.get("pre_peak", 0)),
            "background_rows": int(counts.get("background", 0)),
            **metrics,
        })
        emitted.extend({"split": split, **alert} for alert in alerts)
    results = pd.DataFrame(results)
    results.to_csv(args.out_dir / "metrics.csv", index=False)
    alert_columns = ["split", "pair", "alert_close_time_utc", "score", "row_label",
                     "matched_event_id", "lead_seconds"]
    pd.DataFrame(emitted, columns=alert_columns).to_csv(args.out_dir / "alerts.csv", index=False)
    print(f"Threshold selected on validation: {threshold}")
    print(f"Budget: {ALERT_BUDGET} unmatched background alert per eligible coin-day")
    for result in results.itertuples(index=False):
        print(f"\n{result.split}")
        print(f"AP: {result.average_precision:.4f}" if pd.notna(result.average_precision) else "AP: NA")
        for minutes in LEAD_MINUTES:
            hits = getattr(result, f"hits_ge_{minutes}m")
            print(f"Recall >= {minutes}m: {hits}/{result.evaluable_events}")
        print(f"Median lead seconds: {result.median_lead_seconds}")
        print(f"Unmatched alerts per coin-day: {result.unmatched_alerts_per_coin_day:.4f}"
              if pd.notna(result.unmatched_alerts_per_coin_day) else "Unmatched alerts per coin-day: NA")
    print(f"\nSaved metrics, alerts, and policy to {args.out_dir}")


if __name__ == "__main__":
    main()
