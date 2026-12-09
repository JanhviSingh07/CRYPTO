"""Explain one-minute recall misses using frozen reference XGBoost artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.evaluation.score_price_volume_baseline import COOLDOWN, PANELS, evaluate_alerts

SPLIT = "test_chronological"
LEAD = pd.Timedelta(minutes=1)
EVENT_COLUMNS = ("event_id", "pair", "split", "event_time_utc", "peak_close_time_utc")
KEY_COLUMNS = ["pair", "alert_close_time_utc", "matched_event_id"]


def read_times(frame, columns):
    for column in columns:
        frame[column] = pd.to_datetime(frame[column], utc=True, format="ISO8601")
    if frame[list(columns)].isna().any().any():
        raise ValueError("An input artifact contains missing timestamps.")
    return frame


def load_panel(events_path, model_dir, split):
    policy = json.loads((model_dir / "model_policy.json").read_text(encoding="utf-8"))
    expected_hash = policy.get("input_sha256", {}).get("events")
    if expected_hash:
        with events_path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected_hash:
            raise ValueError("The event CSV differs from the reference model's frozen input.")
    if pd.Timedelta(minutes=policy["cooldown_minutes"]) != COOLDOWN:
        raise ValueError("Saved cooldown differs from the benchmark alert policy.")

    events = pd.read_csv(events_path, usecols=EVENT_COLUMNS)
    events = read_times(events.loc[events["split"].eq(split)].copy(), EVENT_COLUMNS[-2:])
    if events.empty or events["event_id"].duplicated().any():
        raise ValueError("The selected split needs a nonempty catalog with unique event IDs.")
    started = events["event_time_utc"]
    if started.ne(started.dt.floor("min")).any() or events["peak_close_time_utc"].lt(started).any():
        raise ValueError("Expected minute-aligned announcements and peaks at or after announcement.")

    scores = pd.read_csv(
        model_dir / "xgboost_scores.csv", dtype={"score": "float32"},
        usecols=["pair", "split", "close_time", "row_label", "score"],
    )
    scores = read_times(scores.loc[scores["split"].eq(split)].copy(), ("close_time",))
    if scores.duplicated(["pair", "close_time"]).any() or not scores["score"].between(0, 1).all():
        raise ValueError("Expected unique candle scores in [0, 1].")
    scores = scores.sort_values(["pair", "close_time"]).reset_index(drop=True)

    ledger = pd.read_csv(model_dir / "model_alerts.csv", keep_default_na=False)
    ledger = ledger.loc[ledger["model"].eq("xgboost") & ledger["split"].eq(split), KEY_COLUMNS].copy()
    ledger = read_times(ledger, ("alert_close_time_utc",))
    threshold = policy["thresholds"]["xgboost"]

    # Confirm the saved scores and matching/cooldown policy reproduce the exact emitted-alert ledger.
    _, replay = evaluate_alerts(scores, events, threshold)
    reproduced = pd.DataFrame(replay, columns=KEY_COLUMNS + ["lead_seconds"])
    saved_keys = set(ledger.itertuples(index=False, name=None))
    replayed_keys = set(reproduced[KEY_COLUMNS].itertuples(index=False, name=None))
    if saved_keys != replayed_keys or len(ledger) != len(reproduced):
        raise ValueError("Scores, policy and events do not reproduce the saved XGBoost alert ledger.")
    return events, scores, reproduced, threshold


def diagnose(events, scores, alerts, threshold):
    scores_by_pair = {key: group for key, group in scores.groupby("pair", sort=False)}
    emitted_by_pair = {
        key: group["alert_close_time_utc"]
        for key, group in alerts.groupby("pair", sort=False)
    }
    matched = {
        alert.matched_event_id: alert
        for alert in alerts.itertuples(index=False)
        if alert.matched_event_id
    }
    diagnostics = []
    for event in events.itertuples(index=False):
        start, peak = event.event_time_utc, event.peak_close_time_utc
        pair_scores = scores_by_pair.get(event.pair, scores.iloc[:0])
        eligible = pair_scores.loc[pair_scores["close_time"].between(start, peak - LEAD)]
        first_candle_peak = peak.floor("min") == start
        qualifying = eligible.loc[eligible["score"].ge(threshold)] if threshold is not None else eligible.iloc[:0]
        emitted_times = emitted_by_pair.get(event.pair, pd.Series(dtype="datetime64[ns, UTC]"))
        emitted = int(qualifying["close_time"].isin(emitted_times).sum())
        alert = matched.get(event.event_id)
        if alert is not None and alert.lead_seconds >= LEAD.total_seconds():
            reason = "hit"
        elif first_candle_peak:
            reason = "first_candle_peak"
        elif eligible.empty:
            reason = "no_scoreable_candle_at_1m_lead"
        elif alert is not None:
            reason = "matched_with_under_1m_lead"
        elif threshold is None:
            reason = "threshold_disabled"
        elif qualifying.empty:
            reason = "below_threshold"
        elif emitted:
            reason = "alert_assigned_to_other_event"
        else:
            reason = "cooldown"

        diagnostics.append({
            **event._asdict(),
            "reason": reason,
            "first_candle_peak": first_candle_peak,
            "scoreable_candles_at_1m_lead": len(eligible),
            "best_score_at_1m_lead": eligible["score"].max(),
            "threshold": threshold,
            "above_threshold_candles_at_1m_lead": len(qualifying),
            "emitted_alerts_at_1m_lead": emitted,
            "cooldown_suppressed_candles_at_1m_lead": len(qualifying) - emitted,
            "matched_alert_close_utc": alert.alert_close_time_utc if alert else None,
            "matched_lead_seconds": alert.lead_seconds if alert else None,
        })
    return pd.DataFrame(diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/processed/binance_event_splits.csv"))
    parser.add_argument("--reference-dir", type=Path, default=Path("data/processed/reference_models"))
    parser.add_argument("--split", choices=PANELS, default=SPLIT)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/missed_events"))
    args = parser.parse_args()

    details = diagnose(*load_panel(args.events, args.reference_dir, args.split))
    hits = int(details["reason"].eq("hit").sum())
    detectable = int(details["scoreable_candles_at_1m_lead"].gt(0).sum())
    misses = details.loc[details["reason"].ne("hit")]
    summary = misses["reason"].value_counts().rename_axis("reason").reset_index(name="events")
    summary["share_of_misses"] = summary["events"] / len(misses)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.out_dir / f"{args.split}_event_diagnostics.csv", index=False)
    summary.to_csv(args.out_dir / f"{args.split}_miss_summary.csv", index=False)

    print(f"XGBoost {args.split} at a 1-minute lead")
    print(f"Event recall: {hits}/{len(details)}")
    print(f"Detected among scoreable events: {hits}/{detectable}")
    print(f"Missed events: {len(misses)}")
    print(summary.to_string(index=False) if not summary.empty else "No misses")
    print(f"\nSaved event diagnostics and miss summary to {args.out_dir}")


if __name__ == "__main__":
    main()
