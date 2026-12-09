"""Describe historical prices after recorded XGBoost alerts."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.evaluation.prepare_baseline_rows import HISTORY, RECOVERY, day_features
from src.evaluation.score_price_volume_baseline import evaluate_alerts
from src.ingestion.audit_binance_events import load_month

HORIZONS = (1, 5, 15)
PANELS = ("test_chronological", "test_unseen_coin")
GROUPS = {"matched_event": "Matched event alerts", "quiet_day": "Sampled quiet-day alerts"}
BOOTSTRAP_DRAWS = 5000
SEED = 214
EVENT_COLUMNS = ["pair", "peak_close_time_utc", "event_id"]


def matched_alerts(processed, events, split):
    alerts = pd.read_csv(processed / "reference_models/model_alerts.csv", keep_default_na=False)
    matched = alerts.loc[alerts["model"].eq("xgboost") & alerts["split"].eq(split)
                         & alerts["matched_event_id"].ne("")].copy()
    matched = matched.merge(
        events[["event_id", "pair", "split", "cluster_id"]],
        left_on=["matched_event_id", "pair", "split"],
        right_on=["event_id", "pair", "split"], validate="one_to_one", how="left",
    )
    if matched["cluster_id"].isna().any():
        raise ValueError("The saved matched alerts do not match the frozen event manifest.")
    matched["cohort"] = "matched_event"
    return matched[["pair", "alert_close_time_utc", "score", "matched_event_id", "cluster_id", "cohort"]]


def quiet_alerts(processed, archive_dir, split):
    selected = pd.read_csv(processed / "robustness/quiet_sampling_ledger.csv")
    selected = selected.loc[selected["split"].eq(split) & selected["status"].eq("selected")]
    expected = pd.read_csv(processed / "robustness/quiet_daily_alerts.csv")
    expected = expected.loc[expected["split"].eq(split) & expected["model"].eq("xgboost")]
    expected = expected.set_index(["pair", "day_utc"])["alerts"]
    if set(expected.index) != set(zip(selected["pair"], selected["day_utc"])):
        raise ValueError("Quiet-day ledger and count file refer to different days.")

    folder = processed / "reference_models"
    policy = json.loads((folder / "model_policy.json").read_text(encoding="utf-8"))
    threshold = policy["thresholds"]["xgboost"]
    model = XGBClassifier()
    model.load_model(folder / "xgboost.json")
    records = []
    empty_events = pd.DataFrame(columns=EVENT_COLUMNS)
    for day in selected.sort_values(["pair", "day_utc"]).itertuples(index=False):
        bars = day_features(day.pair, pd.Timestamp(day.day_utc, tz="UTC"), split, archive_dir)
        if len(bars) != 1440:
            raise ValueError(f"Quiet day {day.pair} {day.day_utc} no longer has 1,440 scoring rows.")
        scores = model.predict_proba(bars[policy["feature_order"]])[:, 1]
        scored = bars.assign(pair=day.pair, row_label="background", score=scores)
        _, alerts = evaluate_alerts(scored, empty_events, threshold)
        if len(alerts) != expected.loc[(day.pair, day.day_utc)]:
            raise ValueError(f"Replay alert count differs for {day.pair} {day.day_utc}.")
        records.extend({
            "pair": alert["pair"], "alert_close_time_utc": alert["alert_close_time_utc"],
            "score": alert["score"], "matched_event_id": "",
            "cluster_id": f"{day.pair}-{day.day_utc}", "cohort": "quiet_day",
        } for alert in alerts)
    columns = ["pair", "alert_close_time_utc", "score", "matched_event_id", "cluster_id", "cohort"]
    print(f"Reproduced {len(records)} XGBoost alerts across {len(selected)} quiet pair-days.", flush=True)
    return pd.DataFrame(records, columns=columns)


@lru_cache(maxsize=4)
def monthly_closes(symbol, month, archive_dir):
    name = f"{symbol}-1m-{month:%Y-%m}.zip"
    if not (archive_dir / name).is_file():
        return None
    bars, _, _ = load_month(symbol, month, archive_dir)
    return bars.set_index("close_time")["close"]


def close_at(pair, timestamp, archive_dir):
    month = timestamp.normalize().replace(day=1)
    prices = monthly_closes(pair.replace("/", ""), month, archive_dir)
    if prices is None or timestamp not in prices.index:
        return np.nan
    value = float(prices.loc[timestamp])
    return value if np.isfinite(value) and value > 0 else np.nan


def return_paths(alerts, events, archive_dir):
    records = []
    protected = {
        pair: list(zip(group["event_time_utc"] - HISTORY, group["peak_close_time_utc"] + RECOVERY))
        for pair, group in events.groupby("pair")
    }
    for alert in alerts.sort_values(["pair", "alert_close_time_utc"]).itertuples(index=False):
        start = alert.alert_close_time_utc
        base = close_at(alert.pair, start, archive_dir)
        for minutes in HORIZONS:
            end = start + pd.Timedelta(minutes=minutes)
            status, future, result = "available", np.nan, np.nan
            if pd.isna(base):
                status = "missing_alert_close"
            elif alert.cohort == "quiet_day" and any(
                end >= event_start and start < event_end
                for event_start, event_end in protected.get(alert.pair, ())
            ):
                status = "overlaps_known_event_window"
            else:
                future = close_at(alert.pair, end, archive_dir)
                if pd.isna(future):
                    status = "missing_horizon_close"
                else:
                    result = future / base - 1.0
            records.append({
                **alert._asdict(), "minutes": minutes, "horizon_close_time_utc": end,
                "alert_close": base, "horizon_close": future, "return": result, "status": status,
            })
    return pd.DataFrame(records, columns=[
        *alerts.columns, "minutes", "horizon_close_time_utc",
        "alert_close", "horizon_close", "return", "status",
    ])


def summarize(paths):
    rng = np.random.default_rng(SEED)
    records = []
    for cohort in GROUPS:
        for minutes in HORIZONS:
            panel = paths.loc[paths["cohort"].eq(cohort) & paths["minutes"].eq(minutes)]
            available = panel.loc[panel["status"].eq("available")]
            clusters = [group["return"].to_numpy() for _, group in available.groupby("cluster_id")]
            value = available["return"].median() if not available.empty else np.nan
            lo, hi = np.nan, np.nan
            if len(clusters) >= 2:
                samples = rng.integers(len(clusters), size=(BOOTSTRAP_DRAWS, len(clusters)))
                medians = [np.median(np.concatenate([clusters[index] for index in draw])) for draw in samples]
                lo, hi = np.quantile(medians, [0.025, 0.975])
            records.append({
                "cohort": cohort, "minutes": minutes, "alerts_with_return": len(available),
                "total_alerts": len(panel), "clusters": len(clusters),
                "median_return": value, "ci_low": lo, "ci_high": hi,
            })
    return pd.DataFrame(records)


def draw_figure(summary, output, split):
    fig, (axis, counts) = plt.subplots(
        2, 1, figsize=(8.0, 5.2), gridspec_kw={"height_ratios": [4, 1.1]},
        layout="constrained",
    )
    colors = ("#075985", "#a14309")
    axis.axhline(0, color="#64748b", linewidth=1, linestyle="--")
    counts.axis("off")
    count_rows = []
    for index, (cohort, label) in enumerate(GROUPS.items()):
        values = summary.loc[summary["cohort"].eq(cohort)]
        x = values["minutes"] + (-0.17 if index == 0 else 0.17)
        axis.plot(x, values["median_return"], marker="o", color=colors[index], label=label)
        axis.vlines(x, values["ci_low"], values["ci_high"], color=colors[index], linewidth=2)
        count_rows.append([f"{row.alerts_with_return}/{row.total_alerts}"
                           for row in values.itertuples(index=False)])
    panel_name = "Chronological test" if split == PANELS[0] else "Unseen-coin test (exploratory)"
    axis.set_title(f"XGBoost post-alert price path\n{panel_name}", loc="left", fontweight="bold")
    axis.set(xlabel="Minutes after alert", ylabel="Median return from alert close")
    axis.set_xticks(HORIZONS)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.18)
    axis.legend(frameon=False)
    counts.table(cellText=count_rows, rowLabels=list(GROUPS.values()),
                 colLabels=["+1 min", "+5 min", "+15 min"], cellLoc="center",
                 bbox=(0.30, 0.25, 0.69, 0.70))
    counts.text(0.0, 0.02, "Counts show available / total alerts. Bars are pointwise 95% cluster-bootstrap intervals.",
                transform=counts.transAxes, fontsize=8, color="#334155")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--archive-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split", choices=PANELS, default=PANELS[0])
    args = parser.parse_args()
    events = pd.read_csv(args.processed / "binance_event_splits.csv")
    for name in ("event_time_utc", "peak_close_time_utc"):
        events[name] = pd.to_datetime(events[name], utc=True, format="ISO8601")
    matched = matched_alerts(args.processed, events, args.split)
    quiet = quiet_alerts(args.processed, args.archive_dir, args.split)
    alerts = pd.concat([matched, quiet], ignore_index=True)
    alerts["alert_close_time_utc"] = pd.to_datetime(alerts["alert_close_time_utc"], utc=True, format="ISO8601")
    if alerts["alert_close_time_utc"].isna().any():
        raise ValueError("An alert is missing its UTC candle close.")
    paths = return_paths(alerts, events, args.archive_dir)
    summary = summarize(paths)
    output = args.processed / "post_alert_study" / args.split
    output.mkdir(parents=True, exist_ok=True)
    alerts.to_csv(output / "alert_timestamps.csv", index=False)
    paths.to_csv(output / "alert_returns.csv", index=False)
    summary.to_csv(output / "post_alert_summary.csv", index=False)
    draw_figure(summary, output / "post_alert_price_path.png", args.split)
    display = summary.assign(
        median_pct=summary["median_return"] * 100,
        ci_low_pct=summary["ci_low"] * 100,
        ci_high_pct=summary["ci_high"] * 100,
    )
    print(display[["cohort", "minutes", "alerts_with_return", "total_alerts",
                   "clusters", "median_pct", "ci_low_pct", "ci_high_pct"]].round(4).to_string(index=False))
    print(f"\nSaved post-alert study to {output}")


if __name__ == "__main__":
    main()
