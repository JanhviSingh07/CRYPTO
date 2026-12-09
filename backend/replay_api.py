"""Local FastAPI endpoints for historical XGBoost replay."""

from functools import lru_cache
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MODELS = DATA / "reference_models"
TEST_SPLITS = ("test_chronological", "test_unseen_coin")

app = FastAPI(title="Crypto Detector Historical Replay")


@lru_cache(maxsize=1)
def replay_data():
    policy = json.loads((MODELS / "model_policy.json").read_text(encoding="utf-8"))
    model = XGBClassifier()
    model.load_model(MODELS / "xgboost.json")
    events = pd.read_csv(DATA / "binance_event_splits.csv")
    events = events.loc[events["split"].isin(TEST_SPLITS)].set_index("event_id")
    for name in ("event_time_utc", "peak_close_time_utc", "window_end_exclusive_utc"):
        events[name] = pd.to_datetime(events[name], utc=True, format="ISO8601")
    alerts = pd.read_csv(MODELS / "model_alerts.csv", keep_default_na=False)
    alerts = alerts.loc[alerts["model"].eq("xgboost")].copy()
    alerts["alert_close_time_utc"] = pd.to_datetime(alerts["alert_close_time_utc"], utc=True, format="ISO8601")
    names = policy["feature_order"]
    columns = ["close_time", "pair", "split", "close", *names]
    rows = pd.read_csv(DATA / "baseline_rows.csv", usecols=columns)
    rows = rows.loc[rows["split"].isin(TEST_SPLITS)].copy()
    rows["close_time"] = pd.to_datetime(rows["close_time"], utc=True, format="ISO8601")
    return policy, model, events, alerts, rows


def load_or_503():
    try:
        return replay_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail="Run Days 7–12 data preparation and scoring first.") from exc


@app.get("/api/events")
def events_list():
    _, _, events, alerts, _ = load_or_503()
    hits = set(alerts["matched_event_id"])
    return [
        {"id": event.Index, "pair": event.pair, "split": event.split,
         "announcement": event.event_time_utc.isoformat(), "has_recorded_match": event.Index in hits}
        for event in events.sort_values("event_time_utc").itertuples()
    ]


@app.get("/api/replay/{event_id}")
def replay(event_id: str):
    policy, model, events, alerts, rows = load_or_503()
    if event_id not in events.index:
        raise HTTPException(status_code=404, detail="Replay event not found.")
    event = events.loc[event_id]
    start, peak = event["event_time_utc"], event["peak_close_time_utc"]
    window = rows.loc[
        rows["pair"].eq(event["pair"]) & rows["split"].eq(event["split"])
        & rows["close_time"].between(start - pd.Timedelta(minutes=30),
                                     event["window_end_exclusive_utc"], inclusive="left")
    ].sort_values("close_time")
    if window.empty:
        raise HTTPException(status_code=404, detail="No scoring-ready rows for this event.")
    scores = model.predict_proba(window[policy["feature_order"]])[:, 1]
    recorded = alerts.loc[alerts["pair"].eq(event["pair"]) & alerts["split"].eq(event["split"])]
    emissions = recorded.set_index("alert_close_time_utc")["matched_event_id"]
    threshold = policy["thresholds"]["xgboost"]
    points = []
    for bar, score in zip(window.itertuples(index=False), scores):
        timestamp = bar.close_time
        points.append({
            "time": timestamp.isoformat(), "close": bar.close, "score": float(score),
            "passes_threshold": threshold is not None and float(score) >= threshold,
            "recorded_alert": timestamp in emissions,
            "matched_this_event": emissions.get(timestamp) == event_id,
        })
    return {"mode": "historical_replay", "pair": event["pair"], "split": event["split"],
            "announcement": start.isoformat(), "peak": peak.isoformat(),
            "threshold": threshold, "points": points}


@app.get("/api/post-alert-study/figure")
def post_alert_figure():
    figure = DATA / "post_alert_study/test_chronological/post_alert_price_path.png"
    if not figure.is_file():
        raise HTTPException(status_code=404, detail="Generate the chronological post-alert study first.")
    return FileResponse(figure, media_type="image/png")


DIST = ROOT / "frontend/dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
