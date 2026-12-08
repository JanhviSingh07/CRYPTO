"""Day 13–14 evaluation on frozen event, score, and market data."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.evaluation.prepare_baseline_rows import (
    DAY, HISTORY, RECOVERY, TEST_START, day_features, pair_days,
)
from src.evaluation.score_price_volume_baseline import (
    LEAD_MINUTES, PANELS, RETURN_SCALE, VOLUME_SCALE, evaluate_alerts,
)
from src.features.engineering import FEATURE_COLUMNS
from src.models.train_reference_models import fit_models, load_inputs, score_model

SEEDS = (11, 23, 42, 73, 101)
SAMPLING_SEED = 214
BOOTSTRAP_DRAWS = 5000
TEST_PANELS = PANELS[1:]
MODELS = ("price_volume", "isolation_forest", "xgboost")
NS_MINUTE = pd.Timedelta(minutes=1).value
CANDLE_VALIDATION_ERRORS = {
    "Candles must have a pair and both timestamps",
    "Conflicting candles share an open time",
    "Duplicate symbol/open_time",
    "Expected valid one-minute UTC candles",
    "Candle values must be finite",
    "Expected positive prices and nonnegative volumes/counts",
    "Invalid OHLC high/low",
    "Taker-buy base volume exceeds total base volume",
}


def frozen_models(directory):
    forest = joblib.load(directory / "isolation_forest.joblib")
    trees = XGBClassifier()
    trees.load_model(directory / "xgboost.json")
    return forest, trees


def event_results(rows, events, baseline_dir, models_dir):
    baseline = pd.read_csv(baseline_dir / "alerts.csv", keep_default_na=False).assign(
        model="price_volume"
    )
    ml = pd.read_csv(models_dir / "model_alerts.csv", keep_default_na=False)
    alerts = pd.concat([baseline, ml], ignore_index=True)
    matched = alerts.loc[alerts["matched_event_id"].ne("")].copy()
    if matched.duplicated(["model", "matched_event_id"]).any():
        raise ValueError("An event has multiple matched alerts for one model.")
    matched["lead_seconds"] = pd.to_numeric(matched["lead_seconds"])
    leads = matched.set_index(["model", "matched_event_id"])["lead_seconds"]
    candle_times = {
        key: group["close_time"].sort_values().astype("int64").to_numpy()
        for key, group in rows.loc[rows["split"].isin(PANELS)].groupby(["split", "pair"])
    }
    columns = ["event_id", "split", "pair", "cluster_id", "event_time_utc", "peak_close_time_utc"]
    results = events.loc[events["split"].isin(PANELS), columns].copy()
    max_leads = []
    for event in results.itertuples(index=False):
        times = candle_times.get((event.split, event.pair), np.array([], dtype="int64"))
        start, peak = event.event_time_utc.value, event.peak_close_time_utc.value
        index = np.searchsorted(times, start)
        max_leads.append(peak - times[index] if index < len(times) and times[index] < peak else 0)
    results["max_lead_ns"] = max_leads
    for model in MODELS:
        results[model] = results["event_id"].map(
            leads.xs(model, level="model") if model in leads.index.levels[0] else pd.Series(dtype=float)
        )
    return results


def recall_and_intervals(events):
    """Resample the same intact clusters for all models within each panel."""
    rng = np.random.default_rng(SAMPLING_SEED)
    recalls, comparisons = [], []
    for split in PANELS:
        panel = events.loc[events["split"].eq(split)]
        if panel.empty:
            continue
        for minutes in LEAD_MINUTES:
            eligible = panel["max_lead_ns"].gt(0) & panel["max_lead_ns"].ge(minutes * NS_MINUTE)
            hits = panel[list(MODELS)].ge(minutes * 60) & panel[list(MODELS)].notna()
            if hits.loc[~eligible].any().any():
                raise ValueError(f"Recorded hit lacks a feasible lead in {split} at {minutes} min.")
            cluster = hits.assign(cluster_id=panel["cluster_id"], events=1).groupby("cluster_id").sum()
            draws = rng.integers(len(cluster), size=(BOOTSTRAP_DRAWS, len(cluster)))
            denominators = cluster["events"].to_numpy()[draws].sum(axis=1)
            samples = {
                model: cluster[model].to_numpy()[draws].sum(axis=1) / denominators
                for model in MODELS
            }
            for model in MODELS:
                count = int(hits[model].sum())
                lo, hi = np.quantile(samples[model], [0.025, 0.975])
                recalls.append({
                    "split": split, "model": model, "lead_minutes": minutes,
                    "events": len(panel), "clusters": len(cluster), "detectable": int(eligible.sum()),
                    "ceiling": eligible.mean(), "hits": count, "recall": count / len(panel),
                    "ci_low": lo, "ci_high": hi,
                    "recall_detectable": count / eligible.sum() if eligible.any() else None,
                })
            for left, right in (("xgboost", "price_volume"), ("xgboost", "isolation_forest"),
                                ("isolation_forest", "price_volume")):
                lo, hi = np.quantile(samples[left] - samples[right], [0.025, 0.975])
                comparisons.append({
                    "split": split, "lead_minutes": minutes, "model": left, "reference": right,
                    "recall_difference": hits[left].mean() - hits[right].mean(),
                    "ci_low": lo, "ci_high": hi, "clusters": len(cluster),
                })
    return pd.DataFrame(recalls), pd.DataFrame(comparisons)


def quiet_days(events, archive_dir, forest, trees, thresholds):
    """Sample catalog-unannotated UTC days matched by test pair and archive month."""
    active = events.loc[events["split"].isin(TEST_PANELS)].copy()
    active["window_end_exclusive_utc"] = pd.to_datetime(
        active["window_end_exclusive_utc"], utc=True, format="ISO8601"
    )
    targets = defaultdict(int)
    for pair, day, split in pair_days(active):
        targets[(pair, day.replace(day=1), split)] += 1
    excluded = {
        pair: list(zip(group["event_time_utc"] - HISTORY, group["peak_close_time_utc"] + RECOVERY))
        for pair, group in events.groupby("pair")
    }
    empty_events = pd.DataFrame(columns=["pair", "peak_close_time_utc", "event_id"])
    rng = np.random.default_rng(SAMPLING_SEED)
    ledger, daily = [], []
    for (pair, month, split), target in sorted(targets.items()):
        month_end = month + pd.offsets.MonthBegin()
        dates = list(pd.date_range(month, month_end, inclusive="left", freq="D"))
        accepted = 0
        for index in rng.permutation(len(dates)):
            day = dates[index]
            day_start = day - HISTORY
            if day_start < TEST_START:
                continue
            if any(day_start < end and day + DAY > start for start, end in excluded[pair]):
                continue
            entry = {"pair": pair, "split": split, "day_utc": day.date().isoformat()}
            try:
                candles = day_features(pair, day, split, archive_dir)
            except FileNotFoundError as exc:
                ledger.append({**entry, "status": str(exc)})
                continue
            except ValueError as exc:
                detail = str(exc)
                if detail.startswith(("No candles for ", "No candles found for ")):
                    status = "no_candles_in_day"
                elif detail in CANDLE_VALIDATION_ERRORS:
                    status = "invalid_candle_day"
                else:
                    raise
                ledger.append({**entry, "status": status, "detail": detail})
                continue
            if len(candles) != 1440:
                ledger.append({**entry, "status": f"incomplete_scoring_day:{len(candles)}"})
                continue
            ledger.append({**entry, "status": "selected"})
            candles = candles.assign(pair=pair, row_label="background")
            features = candles[list(FEATURE_COLUMNS)]
            scores = {
                "price_volume": np.minimum(candles["log_return_5m"] / RETURN_SCALE,
                                          candles["volume_log_ratio_5m"] / VOLUME_SCALE),
                "isolation_forest": -forest.score_samples(features),
                "xgboost": trees.predict_proba(features)[:, 1],
            }
            for model, score in scores.items():
                metrics, _ = evaluate_alerts(candles.assign(score=score), empty_events, thresholds[model])
                daily.append({**entry, "model": model, "minutes": 1440,
                              "alerts": metrics["unmatched_background_alerts"]})
            accepted += 1
            if accepted == target:
                break
        if accepted < target:
            ledger.append({"pair": pair, "split": split, "day_utc": month.date().isoformat(),
                           "status": f"sampling_shortfall:{target - accepted}"})
    return pd.DataFrame(daily, columns=["pair", "split", "day_utc", "model", "minutes", "alerts"]), pd.DataFrame(ledger)


def seed_runs(rows, events, output):
    """Refit the same hyperparameters five times and select thresholds on validation."""
    cohort = rows.loc[rows["split"].isin(PANELS)]
    records = []
    for seed in SEEDS:
        print(f"Fitting models for seed {seed}...", flush=True)
        fit_forest, fit_trees, _ = fit_models(rows, seed=seed)
        for name, model in zip(MODELS[1:], (fit_forest, fit_trees)):
            metrics, _, _ = score_model(name, model, cohort, events, output, save_scores=False)
            records.extend({"seed": seed, **record} for record in metrics)
        pd.DataFrame(records).to_csv(output / "seed_metrics.csv", index=False)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--archive-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/robustness"))
    parser.add_argument("--skip-seeds", action="store_true", help="Run checks for the saved models only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models_dir = args.processed / "reference_models"
    baseline_dir = args.processed / "price_volume_baseline"
    rows, events = load_inputs(args.processed / "baseline_rows.csv",
                               args.processed / "binance_event_splits.csv")
    forest, trees = frozen_models(models_dir)
    thresholds = json.loads((models_dir / "model_policy.json").read_text(encoding="utf-8"))["thresholds"]
    thresholds["price_volume"] = json.loads(
        (baseline_dir / "policy.json").read_text(encoding="utf-8")
    )["threshold"]
    result = event_results(rows, events, baseline_dir, models_dir)
    result.to_csv(args.out / "event_detectability.csv", index=False)
    recalls, comparisons = recall_and_intervals(result)
    recalls.to_csv(args.out / "recall_and_cluster_ci.csv", index=False)
    comparisons.to_csv(args.out / "paired_recall_differences.csv", index=False)
    primary = ["split", "model", "hits", "events", "detectable", "recall",
               "ci_low", "ci_high", "recall_detectable"]
    print("\nRecall at 1 minute", flush=True)
    print(recalls.loc[recalls["lead_minutes"].eq(1), primary].round(4).to_string(index=False), flush=True)

    print("\nChecking quiet days using the cached archive months...", flush=True)
    daily, ledger = quiet_days(events, args.archive_dir, forest, trees, thresholds)
    daily.to_csv(args.out / "quiet_daily_alerts.csv", index=False)
    ledger.to_csv(args.out / "quiet_sampling_ledger.csv", index=False)
    quiet = daily.groupby(["split", "model"]).agg(
        pair_days=("day_utc", "size"), alerts=("alerts", "sum"),
        pairs=("pair", "nunique"),
    ).reset_index()
    quiet["alerts_per_coin_day"] = quiet["alerts"] / quiet["pair_days"]
    quiet.to_csv(args.out / "quiet_summary.csv", index=False)
    print(quiet.round(4).to_string(index=False), flush=True)

    if not args.skip_seeds:
        seeds = seed_runs(rows, events, args.out)
        summary = seeds.groupby(["split", "model"])["recall_ge_1m"].agg(
            ["count", "mean", "std", "min", "max"]
        )
        summary.to_csv(args.out / "seed_recall_summary.csv")
        print("\nOne-minute recall across seeds", flush=True)
        print(summary.round(4).to_string(), flush=True)
    print(f"\nSaved evaluation in {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
