"""Train and evaluate the two Days 8–12 reference models on the frozen split."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import IsolationForest

from src.evaluation.score_price_volume_baseline import (
    ALERT_BUDGET,
    COOLDOWN,
    LEAD_MINUTES,
    PANELS,
    average_precision,
    evaluate_alerts,
)
from src.features.engineering import FEATURE_COLUMNS

SEED = 42
JOBS = min(4, os.cpu_count() or 1)
VALIDATION_QUANTILES = np.unique(np.r_[
    np.linspace(0.80, 0.98, 10),
    np.linspace(0.98, 0.999, 40),
    0.9995, 0.9999, 1.0,
])
TIME_COLUMNS = ("event_time_utc", "peak_close_time_utc")


def load_inputs(rows_path, events_path):
    columns = ["pair", "close_time", "split", "row_label", *FEATURE_COLUMNS]
    rows = pd.read_csv(rows_path, usecols=columns)
    events = pd.read_csv(events_path)
    rows["close_time"] = pd.to_datetime(rows["close_time"], utc=True, format="ISO8601")
    for name in TIME_COLUMNS:
        events[name] = pd.to_datetime(events[name], utc=True, format="ISO8601")
    if rows["close_time"].isna().any() or events[list(TIME_COLUMNS)].isna().any().any():
        raise ValueError("Input rows and events must have valid UTC times.")
    if rows.duplicated(["pair", "close_time"]).any():
        raise ValueError("A pair and candle time appear more than once.")
    if not np.isfinite(rows[list(FEATURE_COLUMNS)].to_numpy()).all():
        raise ValueError("Features must be finite.")
    train_pairs = set(rows.loc[rows["split"].isin(["train", "validation"]), "pair"])
    holdout_pairs = set(events.loc[events["held_out_asset"].eq(True), "pair"])
    if train_pairs & holdout_pairs:
        raise ValueError("A held-out pair appears in train or validation.")
    return rows.sort_values(["pair", "close_time"]).reset_index(drop=True), events


def supervised_training_rows(rows):
    train = rows.loc[
        rows["split"].eq("train") & rows["row_label"].isin(["background", "pre_peak"])
    ]
    labels = train["row_label"].eq("pre_peak").astype("int32")
    positive = int(labels.sum())
    negative = len(labels) - positive
    if not positive or not negative:
        raise ValueError("Train needs both pre-peak and background rows.")
    counts = {"training_pre_peak_rows": positive, "training_background_rows": negative}
    return train, labels, counts


def fit_reference_xgboost(features, labels, seed=SEED):
    positive = int(labels.sum())
    negative = len(labels) - positive
    return xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        objective="binary:logistic", eval_metric="logloss",
        scale_pos_weight=negative / positive, random_state=seed, n_jobs=JOBS,
    ).fit(features, labels)


def fit_models(rows, seed=SEED):
    train, labels, counts = supervised_training_rows(rows)
    features = train[list(FEATURE_COLUMNS)]
    forest = IsolationForest(
        n_estimators=200, max_samples=1024, random_state=seed, n_jobs=JOBS
    ).fit(features.loc[labels.eq(0)])
    return forest, fit_reference_xgboost(features, labels, seed), counts


def select_threshold(rows, events):
    """Apply the Day 7 alert policy to thresholds from validation scores."""
    if not rows["row_label"].eq("background").any():
        raise ValueError("Validation must contain eligible background rows.")
    eligible = []
    for threshold in np.unique(np.quantile(rows["score"], VALIDATION_QUANTILES)):
        metrics, _ = evaluate_alerts(rows, events, threshold)
        rate = metrics["unmatched_alerts_per_coin_day"]
        if rate <= ALERT_BUDGET:
            hits = tuple(metrics[f"hits_ge_{minutes}m"] for minutes in (1, 0, 3, 5))
            eligible.append((hits, -rate, float(threshold)))
    return max(eligible)[-1] if eligible else None


def score_model(name, model, evaluation, events, output, *, save_scores=True, feature_names=FEATURE_COLUMNS):
    features = evaluation[list(feature_names)]
    if name == "isolation_forest":
        scores = -model.score_samples(features)
    else:
        scores = model.predict_proba(features)[:, 1]
    columns = ["pair", "close_time", "split", "row_label"]
    scored = evaluation[columns].assign(score=scores)
    validation = scored.loc[scored["split"].eq("validation")]
    validation_events = events.loc[events["split"].eq("validation")]
    threshold = select_threshold(validation, validation_events)

    results, emitted = [], []
    for split in PANELS:
        panel = scored.loc[scored["split"].eq(split)]
        panel_events = events.loc[events["split"].eq(split)]
        metrics, alerts = evaluate_alerts(panel, panel_events, threshold)
        results.append({
            "model": name, "split": split, "threshold": threshold,
            "average_precision": average_precision(panel),
            "pre_peak_rows": int(panel["row_label"].eq("pre_peak").sum()),
            "background_rows": int(panel["row_label"].eq("background").sum()),
            **metrics,
        })
        emitted.extend({"model": name, "split": split, **alert} for alert in alerts)
    if save_scores:
        scored.to_csv(output / f"{name}_scores.csv", index=False)
    return results, emitted, threshold


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/processed/baseline_rows.csv"))
    parser.add_argument("--events", type=Path, default=Path("data/processed/binance_event_splits.csv"))
    parser.add_argument("--baseline", type=Path, default=Path(
        "data/processed/price_volume_baseline/metrics.csv"
    ))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/reference_models"))
    args = parser.parse_args()

    rows, events = load_inputs(args.rows, args.events)
    baseline = pd.read_csv(args.baseline).set_index("split").loc[list(PANELS)]
    for split in PANELS:
        panel = rows.loc[rows["split"].eq(split), "row_label"]
        expected = (len(events.loc[events["split"].eq(split)]),
                    int(panel.eq("pre_peak").sum()), int(panel.eq("background").sum()))
        existing = tuple(baseline.loc[split, ["evaluable_events", "pre_peak_rows", "background_rows"]])
        if existing != expected:
            parser.error(f"Day 7 baseline counts differ from the current input files in {split}.")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Training Isolation Forest and XGBoost...", flush=True)
    forest, trees, counts = fit_models(rows)
    joblib.dump(forest, args.out_dir / "isolation_forest.joblib")
    trees.save_model(args.out_dir / "xgboost.json")
    evaluation = rows.loc[rows["split"].isin(PANELS)]
    results, alerts, thresholds = [], [], {}
    for name, model in (("isolation_forest", forest), ("xgboost", trees)):
        print(f"Scoring {name} and selecting its threshold on validation...", flush=True)
        metrics, emitted, threshold = score_model(name, model, evaluation, events, args.out_dir)
        results.extend(metrics)
        alerts.extend(emitted)
        thresholds[name] = threshold

    metrics = pd.DataFrame(results)
    metrics.to_csv(args.out_dir / "model_metrics.csv", index=False)
    alert_columns = ["model", "split", "pair", "alert_close_time_utc", "score",
                     "row_label", "matched_event_id", "lead_seconds"]
    pd.DataFrame(alerts, columns=alert_columns).to_csv(args.out_dir / "model_alerts.csv", index=False)
    policy = {
        "seed": SEED, "feature_order": list(FEATURE_COLUMNS),
        "thresholds": thresholds, "null_threshold_means": "no alerts",
        "validation_score_quantiles": VALIDATION_QUANTILES.tolist(),
        "selection": "validation hits >= 1m, >= 0m, >= 3m, >= 5m, then lower rate, then higher threshold",
        "alert_budget": ALERT_BUDGET, "cooldown_minutes": COOLDOWN.total_seconds() / 60,
        "scores": {"isolation_forest": "-score_samples", "xgboost": "positive-class model score"},
        "training": counts, "xgboost_positive_class_weight": trees.get_params()["scale_pos_weight"],
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__},
        "input_sha256": {"rows": sha256(args.rows), "events": sha256(args.events),
                         "baseline": sha256(args.baseline)},
    }
    (args.out_dir / "model_policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")

    baseline = baseline.reset_index().assign(model="price_volume")
    comparison = pd.concat([baseline, metrics], ignore_index=True)
    comparison.to_csv(args.out_dir / "model_comparison.csv", index=False)
    display = comparison[["model", "split", "average_precision", "median_lead_seconds",
                          "unmatched_alerts_per_coin_day"]].rename(columns={
        "average_precision": "AP", "median_lead_seconds": "median_lead_s",
        "unmatched_alerts_per_coin_day": "unmatched_per_coin_day",
    })
    for minutes in LEAD_MINUTES:
        hits = comparison[f"hits_ge_{minutes}m"].astype(str)
        total = comparison["evaluable_events"].astype(str)
        display[f"recall_{minutes}m"] = hits + "/" + total
    print("\nValidation thresholds:", thresholds)
    print(display.round(4).to_string(index=False))
    print(f"\nSaved models, scores, and comparison to {args.out_dir}")


if __name__ == "__main__":
    main()
