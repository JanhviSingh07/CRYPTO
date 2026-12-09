"""Score closed WebSocket candles with the frozen reference XGBoost model."""

from functools import lru_cache
import json
import logging
import math
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from src.features.engineering import FEATURE_COLUMNS

REFERENCE_MODELS = Path(__file__).resolve().parents[1] / "data/processed/reference_models"
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_reference_model(directory):
    policy = json.loads((directory / "model_policy.json").read_text(encoding="utf-8"))
    model = XGBClassifier(n_jobs=1)
    model.load_model(directory / "xgboost.json")
    return policy, model


class LiveScoring:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.latest = {"state": "awaiting_websocket"}
        self.last_alert_close_ms = None

    def update(self, features):
        if features["state"] != "ready":
            self.latest = {"state": "awaiting_features"}
            return
        if features["source"] != "websocket":
            self.latest = {"state": "awaiting_websocket"}
            return

        close_ms = features["close_ms"]
        try:
            policy, model = load_reference_model(self.model_dir)
            names = policy["feature_order"]
            if len(names) != len(FEATURE_COLUMNS) or set(names) != set(FEATURE_COLUMNS):
                raise ValueError("Saved policy feature list differs from live features.")
            threshold = policy["thresholds"]["xgboost"]
            if threshold is not None and not 0 <= float(threshold) <= 1:
                raise ValueError("Saved validation threshold must be between zero and one.")
            threshold = float(threshold) if threshold is not None else None
            cooldown_ms = float(policy["cooldown_minutes"]) * 60_000
            if not math.isfinite(cooldown_ms) or cooldown_ms < 0:
                raise ValueError("Saved cooldown must be a finite non-negative duration.")
            row = pd.DataFrame([features["values"]], columns=names)
            score = float(model.predict_proba(row)[0, 1])
            if not math.isfinite(score):
                raise ValueError("Model produced a non-finite score.")
        except (OSError, ValueError, KeyError, TypeError, XGBoostError) as exc:
            log.warning("Live reference model unavailable: %s", exc)
            self.latest = {"state": "model_unavailable"}
            return

        decision = "alerts_disabled"
        if threshold is not None:
            if score < threshold:
                decision = "below_threshold"
            elif self.last_alert_close_ms is not None and close_ms - self.last_alert_close_ms < cooldown_ms:
                decision = "cooldown"
            else:
                self.last_alert_close_ms = close_ms
                decision = "demo_alert"

        self.latest = {
            "state": "scored", "close_ms": close_ms, "score": score,
            "threshold": threshold, "decision": decision, "cooldown_minutes": cooldown_ms / 60_000,
        }

    def snapshot(self):
        return {**self.latest, "last_alert_close_ms": self.last_alert_close_ms}
