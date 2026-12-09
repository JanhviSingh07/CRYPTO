"""Receive closed one-minute candles from Binance's public Spot feed."""

import asyncio
from collections import deque
import json
import logging
import math
import time

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from backend.live_features import HISTORY_MINUTES, MINUTE_MS, WARMUP, history, latest_features
from backend.live_scoring import REFERENCE_MODELS, LiveScoring

SYMBOL = "BTCUSDT"
STREAM_URL = "wss://data-stream.binance.vision:443/ws/btcusdt@kline_1m"
STALE_MS = 90_000
log = logging.getLogger(__name__)


def now_ms():
    return time.time_ns() // 1_000_000


def closed_candle(message, received_ms):
    """Return a validated final candle, or None for other messages."""
    try:
        packet = json.loads(message)
        if packet.get("e") != "kline":
            return None
        candle = packet["k"]
        if candle.get("x") is not True or candle.get("s") != SYMBOL or candle.get("i") != "1m":
            return None
        opened, closed = int(candle["t"]), int(candle["T"])
        fields = {"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v",
                  "quote_volume": "q", "trade_count": "n", "taker_buy_base": "V", "taker_buy_quote": "Q"}
        values = {name: float(candle[key]) for name, key in fields.items()}
        if (
            opened <= 0 or opened % MINUTE_MS
            or not opened <= closed < opened + MINUTE_MS
            or not all(math.isfinite(value) and value >= 0 for value in values.values())
            or values["low"] <= 0 or values["low"] > min(values["open"], values["close"])
            or values["high"] < max(values["open"], values["close"])
            or values["taker_buy_base"] > values["volume"]
        ):
            return None
        return {"open_ms": opened, "close_ms": closed, "source": "websocket",
                "received_ms": received_ms, **values}
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None


class LiveFeed:
    def __init__(self, url=STREAM_URL, *, model_dir=REFERENCE_MODELS):
        self.url = url
        self.connection = "connecting"
        self.candles = deque(maxlen=HISTORY_MINUTES * 2)
        self.last_message_ms = None
        self.missed_minutes = 0
        self.features = latest_features(SYMBOL, [])
        self.scoring = LiveScoring(model_dir)
        self.latency_samples = deque(maxlen=120)

    def extend(self, candles):
        changed = False
        for candle in candles:
            if self.candles:
                difference = candle["open_ms"] - self.candles[-1]["open_ms"]
                if difference <= 0:
                    continue
                self.missed_minutes += difference // MINUTE_MS - 1
            self.candles.append(candle)
            changed = True
        if changed:
            try:
                self.features = latest_features(SYMBOL, list(self.candles))
            except ValueError as exc:
                log.warning("Could not compute live features: %s", exc)
                self.features = {"state": "invalid_window", "consecutive_candles": 0,
                                 "required_candles": WARMUP}
            self.scoring.update(self.features)

    async def accept_closed_candle(self, candle, received_ns):
        gap = bool(self.candles and candle["open_ms"] > self.candles[-1]["open_ms"] + MINUTE_MS)
        if gap:
            await self.restore_history(candle["open_ms"])
        # A duplicate must not generate a second timing sample.
        if self.candles and candle["open_ms"] <= self.candles[-1]["open_ms"]:
            return
        self.extend([candle])
        processing_ms = (time.perf_counter_ns() - received_ns) / 1_000_000
        latest = self.scoring.latest
        if latest["state"] != "scored":
            return

        close_to_receive_ms = candle["received_ms"] - candle["close_ms"]
        self.latency_samples.append({
            "close_ms": candle["close_ms"],
            "received_ms": candle["received_ms"],
            "close_to_receive_ms": close_to_receive_ms,
            "receive_to_score_ms": processing_ms,
            "close_to_score_ms": close_to_receive_ms + processing_ms,
            "first_score_in_session": not self.latency_samples,
            "gap_repair_attempted": gap,
        })

    async def restore_history(self, end_ms):
        start_ms = end_ms - HISTORY_MINUTES * MINUTE_MS
        if self.candles:
            start_ms = max(start_ms, self.candles[-1]["open_ms"] + MINUTE_MS)
        if start_ms >= end_ms:
            return
        try:
            candles = await asyncio.to_thread(history, SYMBOL, start_ms, end_ms)
        except (OSError, RuntimeError, ValueError) as exc:
            log.warning("REST candle history unavailable (%s). Continuing with closed stream candles.",
                        type(exc).__name__)
            return
        self.extend(candles)

    def snapshot(self):
        current = now_ms()
        last = self.candles[-1] if self.candles else None
        age = max(0, current - last["close_ms"]) if last else None
        if self.connection != "connected":
            status = self.connection
        elif last is None:
            status = "awaiting_close"
        else:
            status = "stale" if age > STALE_MS else "live"
        return {
            "symbol": SYMBOL, "interval": "1m", "status": status,
            "server_ms": current, "last_message_ms": self.last_message_ms,
            "last_candle_age_ms": age, "missed_minutes": self.missed_minutes,
            "candles": list(reversed(self.candles))[:20], "features": self.features,
            "scoring": self.scoring.snapshot(),
            "latency_samples": list(self.latency_samples),
        }

    async def run(self):
        delay = 1
        while True:
            try:
                async with connect(self.url, open_timeout=10, close_timeout=3) as socket:
                    self.connection = "connected"
                    await self.restore_history(now_ms() // MINUTE_MS * MINUTE_MS)
                    while True:
                        message = await asyncio.wait_for(socket.recv(), timeout=45)
                        received_ns = time.perf_counter_ns()
                        self.last_message_ms = now_ms()
                        candle = closed_candle(message, self.last_message_ms)
                        delay = 1
                        if candle is None:
                            continue
                        await self.accept_closed_candle(candle, received_ns)
            except (OSError, TimeoutError, WebSocketException) as exc:
                self.connection = "reconnecting"
                log.warning("Binance candle feed disconnected (%s). Retrying in %s seconds.",
                            type(exc).__name__, delay)
                await asyncio.sleep(delay)
                delay = min(30, delay * 2)
