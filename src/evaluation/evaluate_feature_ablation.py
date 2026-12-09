"""Compare reference XGBoost feature groups under the frozen alert policy."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.score_price_volume_baseline import ALERT_BUDGET, COOLDOWN, PANELS
from src.features.engineering import FEATURE_COLUMNS, WINDOWS
from src.models.train_reference_models import (
    SEED,
    fit_reference_xgboost,
    load_inputs,
    score_model,
    sha256,
    supervised_training_rows,
)

FEATURE_GROUPS = {
    "price": (
        "range_fraction",
        *(f"{name}_{window}m" for window in WINDOWS for name in ("log_return", "return_volatility")),
    ),
    "volume": ("buyer_volume_fraction", *(f"volume_log_ratio_{window}m" for window in WINDOWS)),
    "trade_count": tuple(f"trades_log_ratio_{window}m" for window in WINDOWS),
}
ALERT_COLUMNS = (
    "model", "split", "pair", "alert_close_time_utc", "score",
    "row_label", "matched_event_id", "lead_seconds",
)


def feature_variants():
    grouped = [column for columns in FEATURE_GROUPS.values() for column in columns]
    if sorted(grouped) != sorted(FEATURE_COLUMNS):
        raise ValueError("Feature groups must partition the reference columns exactly once.")
    return {
        "full": FEATURE_COLUMNS,
        **{
            f"without_{group}": tuple(column for column in FEATURE_COLUMNS if column not in removed)
            for group, removed in FEATURE_GROUPS.items()
        },
    }


def evaluate(rows, events, directory):
    train, labels, counts = supervised_training_rows(rows)
    evaluation = rows.loc[rows["split"].isin(PANELS)]
    metrics, alerts, thresholds = [], [], {}
    variants = feature_variants()
    for name, feature_names in variants.items():
        print(f"Training and evaluating {name} ({len(feature_names)} features)...", flush=True)
        model = fit_reference_xgboost(train[list(feature_names)], labels)
        result, emitted, threshold = score_model(
            name, model, evaluation, events, directory, save_scores=False, feature_names=feature_names
        )
        metrics.extend(result)
        alerts.extend(emitted)
        thresholds[name] = threshold

    comparison = pd.DataFrame(metrics)
    full = comparison.loc[comparison["model"].eq("full")].set_index("split")
    for minutes in (1, 3, 5):
        column = f"recall_ge_{minutes}m"
        comparison[f"delta_recall_{minutes}m_pp"] = (
            comparison[column] - comparison["split"].map(full[column])
        ) * 100
    return comparison, pd.DataFrame(alerts, columns=ALERT_COLUMNS), {
        "seed": SEED, "feature_groups": FEATURE_GROUPS, "feature_order_by_model": variants,
        "training": counts, "thresholds": thresholds, "threshold_split": "validation",
        "validation_alert_budget_per_eligible_coin_day": ALERT_BUDGET,
        "cooldown_minutes": COOLDOWN.total_seconds() / 60,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/processed/baseline_rows.csv"))
    parser.add_argument("--events", type=Path, default=Path("data/processed/binance_event_splits.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/feature_ablation"))
    args = parser.parse_args()

    rows, events = load_inputs(args.rows, args.events)
    comparison, alerts, policy = evaluate(rows, events, args.out_dir)
    policy["input_sha256"] = {"rows": sha256(args.rows), "events": sha256(args.events)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.out_dir / "feature_ablation_metrics.csv", index=False)
    alerts.to_csv(args.out_dir / "feature_ablation_alerts.csv", index=False)
    (args.out_dir / "feature_ablation_policy.json").write_text(
        json.dumps(policy, indent=2) + "\n", encoding="utf-8"
    )

    summary = comparison.loc[comparison["split"].eq("test_chronological")].copy()
    for minutes in (1, 3, 5):
        summary[f"recall_{minutes}m"] = (
            summary[f"hits_ge_{minutes}m"].astype(str) + "/" + summary["evaluable_events"].astype(str)
        )
    print("\nChronological test (thresholds selected on validation)\n")
    columns = [
        "model", "recall_1m", "recall_3m", "recall_5m", "delta_recall_1m_pp",
        "median_lead_seconds", "unmatched_alerts_per_coin_day",
    ]
    print(summary[columns].round(4).to_string(index=False))
    print(f"\nSaved ablation results to {args.out_dir}")


if __name__ == "__main__":
    main()
