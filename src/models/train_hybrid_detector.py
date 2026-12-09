"""Compare hybrid and plain XGBoost on the same leakage-safe data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.evaluation.score_price_volume_baseline import (
    ALERT_BUDGET, COOLDOWN, PANELS, average_precision, evaluate_alerts,
)
from src.features.engineering import FEATURE_COLUMNS
from src.models.train_reference_models import JOBS, SEED, load_inputs, select_threshold, sha256

KEYS = ["pair", "close_time", "split", "row_label"]
EXTRA = ["if_anomaly_score", "lstm_reconstruction_mse"]
MODELS = ("plain_matched", "hybrid")
BOOTSTRAP_DRAWS = 5000


def read_scores(path, columns):
    scores = pd.read_csv(path, usecols=KEYS + columns)
    scores["close_time"] = pd.to_datetime(scores["close_time"], utc=True, format="ISO8601")
    if scores[KEYS].isna().any().any() or scores.duplicated(["pair", "close_time"]).any():
        raise ValueError(f"Invalid or duplicate score keys in {path}")
    if not np.isfinite(scores[columns].to_numpy()).all():
        raise ValueError(f"Non-finite scores in {path}")
    return scores


def attach(left, right, description):
    merged = left.merge(right, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError(f"Some {description} rows do not match the frozen input keys.")
    return merged.drop(columns="_merge")


def fit_tree(train, features):
    labels = train["row_label"].eq("pre_peak").astype("int32")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Matched training requires both background and pre-peak rows.")
    model = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        objective="binary:logistic", eval_metric="logloss", random_state=SEED, n_jobs=JOBS,
        scale_pos_weight=negatives / positives,
    )
    return model.fit(train[features], labels)


def evaluate_model(model, name, features, rows, events):
    scored = rows[KEYS].assign(score=model.predict_proba(rows[features])[:, 1])
    scored = scored.sort_values(["pair", "close_time"])
    threshold = select_threshold(
        scored.loc[scored["split"].eq("validation")],
        events.loc[events["split"].eq("validation")],
    )
    metrics, emitted = [], []
    for split in PANELS:
        panel = scored.loc[scored["split"].eq(split)]
        cohort = events.loc[events["split"].eq(split)]
        result, alerts = evaluate_alerts(panel, cohort, threshold)
        metrics.append({"model": name, "split": split, "threshold": threshold,
                        "average_precision": average_precision(panel), **result})
        emitted.extend({"model": name, "split": split, **alert} for alert in alerts)
    return metrics, emitted, scored, threshold


def paired_recall(events, alerts):
    rng = np.random.default_rng(SEED)
    rows = []
    for split in PANELS:
        cohort = events.loc[events["split"].eq(split), ["event_id", "cluster_id"]].copy()
        if cohort.empty or cohort["cluster_id"].isna().any():
            raise ValueError(f"Missing event cluster IDs in {split}.")
        eligible = alerts.loc[alerts["split"].eq(split) & alerts["lead_seconds"].ge(60)]
        for model in MODELS:
            hits = eligible.loc[eligible["model"].eq(model), "matched_event_id"]
            cohort[model] = cohort["event_id"].isin(hits).astype(int)
        cohort["events"] = 1
        counts = cohort.groupby("cluster_id")[[*MODELS, "events"]].sum()
        delta = counts["hybrid"] - counts["plain_matched"]
        draws = rng.integers(len(counts), size=(BOOTSTRAP_DRAWS, len(counts)))
        between = delta.to_numpy()[draws].sum(axis=1) / counts["events"].to_numpy()[draws].sum(axis=1)
        lo, hi = np.quantile(between, [0.025, 0.975])
        rows.append({"split": split, "events": len(cohort), "clusters": len(counts),
                     "gain_pp": 100 * delta.sum() / len(cohort),
                     "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    root = args.processed
    rows_path, events_path = root / "baseline_rows.csv", root / "binance_event_splits.csv"
    oof_dir, lstm_dir, ref_dir = (root / name for name in
                                 ("hybrid_oof", "lstm_autoencoder", "reference_models"))
    oof_policy = json.loads((oof_dir / "oof_policy.json").read_text(encoding="utf-8"))
    ref_policy = json.loads((ref_dir / "model_policy.json").read_text(encoding="utf-8"))
    lstm_config = lstm_dir / "lstm_config.json"
    rows_hash, events_hash = sha256(rows_path), sha256(events_path)
    expected = {"rows": rows_hash, "events": events_hash}
    if (oof_policy["rows_sha256"] != rows_hash or oof_policy["events_sha256"] != events_hash
            or oof_policy["lstm_config_sha256"] != sha256(lstm_config)
            or any(ref_policy["input_sha256"][key] != value for key, value in expected.items())):
        parser.error("Day 8–16 artifacts must all use the same frozen rows and event split.")
    rows, events = load_inputs(rows_path, events_path)
    oof = read_scores(oof_dir / "oof_anomaly_scores.csv", EXTRA)
    if not oof["split"].eq("train").all():
        parser.error("OOF training scores must contain train rows only.")
    train = attach(oof, rows, "training")
    train = train.loc[train["row_label"].isin(["background", "pre_peak"])]

    lstm = read_scores(lstm_dir / "lstm_scores.csv", [EXTRA[1]])
    forest = read_scores(ref_dir / "isolation_forest_scores.csv", ["score"]).rename(
        columns={"score": EXTRA[0]}
    )
    if not lstm["split"].isin(PANELS).all():
        parser.error("Day 15 final LSTM scores must contain validation and test rows only.")
    shared = attach(attach(lstm, forest, "Isolation Forest"), rows, "evaluation")
    coverage = rows.groupby("split").size().rename("baseline_rows").to_frame()
    coverage["shared_scoring_rows"] = shared.groupby("split").size()
    coverage = coverage.loc[list(PANELS)].fillna(0).astype(int)
    if not coverage["shared_scoring_rows"].gt(0).all():
        parser.error("All evaluation panels need shared LSTM and Isolation Forest rows.")

    destination = root / "hybrid"
    destination.mkdir(exist_ok=True)
    metrics, emitted, thresholds = [], [], {}
    for name, extra in zip(MODELS, ([], EXTRA)):
        print(f"Training {name} on the common OOF training rows...", flush=True)
        features = [*FEATURE_COLUMNS, *extra]
        model = fit_tree(train, features)
        result, alerts, scores, threshold = evaluate_model(model, name, features, shared, events)
        metrics.extend(result)
        emitted.extend(alerts)
        thresholds[name] = threshold
        model.save_model(destination / f"{name}.json")
        scores.to_csv(destination / f"{name}_scores.csv", index=False)
    report = pd.DataFrame(metrics)
    alerts = pd.DataFrame(emitted, columns=[
        "model", "split", "pair", "alert_close_time_utc", "score",
        "row_label", "matched_event_id", "lead_seconds",
    ])
    paired = paired_recall(events, alerts)
    report.to_csv(destination / "model_comparison.csv", index=False)
    alerts.to_csv(destination / "alerts.csv", index=False)
    paired.to_csv(destination / "paired_recall_at_1m.csv", index=False)
    coverage.to_csv(destination / "sequence_coverage.csv")
    policy = {
        "thresholds": thresholds, "alert_budget": ALERT_BUDGET,
        "cooldown_minutes": COOLDOWN.total_seconds() / 60, "seed": SEED,
        "train_rows": len(train), "train_pre_peak": int(train["row_label"].eq("pre_peak").sum()),
        "plain_features": list(FEATURE_COLUMNS), "hybrid_features": [*FEATURE_COLUMNS, *EXTRA],
        "input_sha256": expected, "bootstrap_draws": BOOTSTRAP_DRAWS,
    }
    (destination / "hybrid_policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    print("\nShared scoring coverage:\n" + coverage.to_string())
    print(f"\nValidation thresholds: {thresholds}")
    print("\nMatched-budget comparison:")
    display = report[["model", "split", "average_precision", "median_lead_seconds",
                      "unmatched_alerts_per_coin_day"]].copy()
    for minute in (1, 3, 5):
        display[f"recall_{minute}m"] = (
            report[f"hits_ge_{minute}m"].astype(str) + "/" + report["evaluable_events"].astype(str)
        )
    print(display.round(4).to_string(index=False))
    print("\nPaired hybrid gain at 1 minute (percentage points):")
    print(paired.round(2).to_string(index=False))
    print(f"\nSaved hybrid outputs to {destination}")


if __name__ == "__main__":
    main()
