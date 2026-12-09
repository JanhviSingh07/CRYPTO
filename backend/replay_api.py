"""Local FastAPI endpoints for historical XGBoost replay."""

import asyncio
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from xgboost.core import XGBoostError

from backend.alert_explanations import explain_alerts
from backend.live_feed import SYMBOL, LiveFeed
from backend.live_features import compare_with_offline
from backend.live_scoring import REFERENCE_MODELS, load_reference_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
MODELS = REFERENCE_MODELS
TEST_SPLITS = ("test_chronological", "test_unseen_coin")

@asynccontextmanager
async def lifespan(application):
    application.state.live_feed = LiveFeed(model_dir=MODELS)
    task = asyncio.create_task(application.state.live_feed.run())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="Crypto Detector", lifespan=lifespan)


@app.get("/api/live")
async def live_status():
    return app.state.live_feed.snapshot()


@app.post("/api/live/features/check")
async def live_feature_check():
    latest = app.state.live_feed.features
    if latest["state"] != "ready" or latest["source"] != "websocket":
        raise HTTPException(status_code=409, detail="Wait for a closed WebSocket candle with ready features.")
    try:
        return await asyncio.to_thread(compare_with_offline, SYMBOL, latest)
    except (RuntimeError, OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="The matching REST history is unavailable. Try again shortly.") from exc


@lru_cache(maxsize=1)
def replay_data():
    policy, model = load_reference_model(MODELS)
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
    except (ValueError, OSError, XGBoostError) as exc:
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
    features = window[policy["feature_order"]]
    scores = model.predict_proba(features)[:, 1]
    recorded = alerts.loc[alerts["pair"].eq(event["pair"]) & alerts["split"].eq(event["split"])]
    emissions = recorded.set_index("alert_close_time_utc")["matched_event_id"]
    threshold = policy["thresholds"]["xgboost"]
    alert_rows = window["close_time"].isin(emissions.index).to_numpy()
    explanations = iter(explain_alerts(model, features.loc[alert_rows]) if alert_rows.any() else [])
    points = []
    for bar, score in zip(window.itertuples(index=False), scores):
        timestamp = bar.close_time
        points.append({
            "time": timestamp.isoformat(), "close": bar.close, "score": float(score),
            "passes_threshold": threshold is not None and float(score) >= threshold,
            "recorded_alert": timestamp in emissions,
            "matched_this_event": emissions.get(timestamp) == event_id,
            "explanation": next(explanations) if timestamp in emissions else None,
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
