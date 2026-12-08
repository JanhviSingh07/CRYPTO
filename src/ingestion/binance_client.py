"""Binance Spot public one-minute market data."""
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

BASE_URL = "https://data-api.binance.vision/api/v3/klines"
MINUTE_MS = 60_000


def request_page(symbol, start_ms, end_ms):
    params = urlencode(
        dict(symbol=symbol, interval="1m", startTime=start_ms, endTime=end_ms - 1, limit=1000)
    )
    for attempt in range(3):
        try:
            with urlopen(f"{BASE_URL}?{params}", timeout=15) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"Binance returned HTTP {exc.code} for {symbol}") from exc
            retry_after = exc.headers.get("Retry-After", "")
            time.sleep(max(2 ** attempt, int(retry_after)) if retry_after.isdigit() else 2 ** attempt)
        except (URLError, TimeoutError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Binance request failed for {symbol}: {exc}") from exc
            time.sleep(2 ** attempt)


def fetch_klines(symbol, start_ms, end_ms):
    """Fetch pages for the half-open UTC interval [start, end)."""
    cursor = start_ms
    while cursor < end_ms:
        page = request_page(symbol, cursor, end_ms)
        if not page:
            break
        next_cursor = int(page[-1][0]) + MINUTE_MS
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination failed to advance")
        yield from page
        cursor = next_cursor
