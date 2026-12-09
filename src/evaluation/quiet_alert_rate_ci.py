"""Bootstrap the chronological XGBoost quiet-day alert rate from saved counts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT = "test_chronological"
MODEL = "xgboost"
DRAWS = 20_000
SEED = 214
ROBUSTNESS = Path("data/processed/robustness")


def estimate_rate(daily):
    """Resample entire sampled pair-days, including days with zero alerts."""
    panel = daily.loc[daily["split"].eq(SPLIT) & daily["model"].eq(MODEL)].copy()
    if len(panel) < 2:
        raise ValueError("The chronological XGBoost panel needs at least two pair-days.")
    keys = ["pair", "day_utc"]
    if panel[keys].isna().any().any() or panel.duplicated(keys).any():
        raise ValueError("Each pair and UTC date must appear exactly once.")
    if not panel["minutes"].eq(1440).all():
        raise ValueError("Expected 1,440 scoring-ready minutes in every sampled quiet pair-day.")
    alerts = pd.to_numeric(panel.sort_values(keys)["alerts"]).to_numpy(dtype=np.float64)
    if not np.isfinite(alerts).all() or (alerts < 0).any() or (alerts % 1 != 0).any():
        raise ValueError("Alert counts must be finite nonnegative integers.")
    rng = np.random.default_rng(SEED)
    samples = rng.choice(alerts, size=(DRAWS, len(alerts)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "split": SPLIT,
        "model": MODEL,
        "pair_days": len(panel),
        "pairs": panel["pair"].nunique(),
        "total_alerts": int(alerts.sum()),
        "days_with_alerts": int(np.count_nonzero(alerts)),
        "zero_alert_days": int(np.count_nonzero(alerts == 0)),
        "alerts_per_pair_day": alerts.mean(),
        "ci95_low": low,
        "ci95_high": high,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROBUSTNESS)
    args = parser.parse_args()
    daily = pd.read_csv(args.folder / "quiet_daily_alerts.csv")
    result = estimate_rate(daily)
    output = args.folder / "quiet_alert_rate_ci.csv"
    pd.DataFrame([result]).to_csv(output, index=False)

    print(f"XGBoost chronological quiet panel: {result['pair_days']} pair-days across {result['pairs']} pairs")
    print(f"Total alerts: {result['total_alerts']}")
    print(f"Days with alerts: {result['days_with_alerts']}")
    print(f"Zero-alert days: {result['zero_alert_days']}")
    print(f"Alerts per pair-day: {result['alerts_per_pair_day']:.4f}")
    print(f"95% pair-day bootstrap CI: {result['ci95_low']:.4f} to {result['ci95_high']:.4f}")
    print(f"Saved to {output}")

    paired_path = args.folder / "paired_recall_differences.csv"
    if paired_path.is_file():
        paired = pd.read_csv(paired_path)
        xgboost = paired.loc[
            paired["split"].eq(SPLIT) & paired["lead_minutes"].eq(1) & paired["model"].eq(MODEL),
            ["reference", "recall_difference", "ci_low", "ci_high"],
        ].copy()
        xgboost = xgboost.rename(columns={
            "recall_difference": "gain_pp", "ci_low": "ci_low_pp", "ci_high": "ci_high_pp",
        })
        columns = ["gain_pp", "ci_low_pp", "ci_high_pp"]
        xgboost[columns] *= 100
        print("\nSaved paired recall differences at a 1-minute lead (percentage points):")
        print(xgboost.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
