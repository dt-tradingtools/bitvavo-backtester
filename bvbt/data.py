"""Public market data from the Bitvavo REST API (no API key needed), with a CSV cache."""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_URL = "https://api.bitvavo.com/v2"
USER_AGENT = "bitvavo-backtester/0.1"
MAX_LIMIT = 1440  # Bitvavo returns at most 1440 candles per request
DAY_MS = 86_400_000

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": DAY_MS,
}

_MARKET_RE = re.compile(r"^[A-Z0-9]{1,12}-[A-Z]{2,6}$")


@dataclass(frozen=True)
class Candle:
    ts: int  # candle open time, ms since epoch (UTC)
    open: float
    high: float
    low: float
    close: float
    volume: float


def validate(market: str, interval: str) -> None:
    if not _MARKET_RE.match(market):
        raise ValueError(f"Invalid market '{market}', expected something like BTC-EUR")
    if interval not in INTERVAL_MS:
        raise ValueError(f"Invalid interval '{interval}', choose one of {', '.join(INTERVAL_MS)}")


def _get(path: str, params: dict | None = None):
    url = BASE_URL + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as err:
            body = err.read().decode(errors="replace")
            if err.code == 429 or err.code >= 500:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(f"Bitvavo API error {err.code}: {body}") from err
        except urllib.error.URLError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Bitvavo API not reachable after several attempts")


def server_time_ms() -> int:
    return int(_get("/time")["time"])


def fetch_candles(market: str, interval: str, start_ms: int, end_ms: int) -> list[Candle]:
    """Fetch all candles with open time in [start_ms, end_ms], oldest first."""
    validate(market, interval)
    found: dict[int, Candle] = {}
    cursor_end = end_ms
    while cursor_end >= start_ms:
        rows = _get(
            f"/{market}/candles",
            {"interval": interval, "limit": MAX_LIMIT, "start": start_ms, "end": cursor_end},
        )
        if isinstance(rows, dict):
            raise RuntimeError(f"Bitvavo API error: {rows}")
        if not rows:
            break
        for row in rows:
            candle = Candle(int(row[0]), *(float(x) for x in row[1:6]))
            found[candle.ts] = candle
        if len(rows) < MAX_LIMIT:
            break
        cursor_end = min(int(row[0]) for row in rows) - 1
        time.sleep(0.1)  # stay far below the public rate limit
    return [found[ts] for ts in sorted(found) if start_ms <= ts <= end_ms]


def _read_csv(path: Path) -> list[Candle]:
    with path.open(newline="") as f:
        return [
            Candle(int(r["ts"]), float(r["open"]), float(r["high"]), float(r["low"]),
                   float(r["close"]), float(r["volume"]))
            for r in csv.DictReader(f)
        ]


def _write_csv(path: Path, candles: list[Candle]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ts", "open", "high", "low", "close", "volume"])
        for c in candles:
            writer.writerow([c.ts, c.open, c.high, c.low, c.close, c.volume])


def load_candles(market: str, interval: str, days: float, cache_dir: str | Path = "data") -> list[Candle]:
    """Closed candles for the last `days` days. Cached on disk; only missing data is downloaded."""
    validate(market, interval)
    step = INTERVAL_MS[interval]
    now = server_time_ms()
    start = int(now - days * DAY_MS)
    start -= start % step

    path = Path(cache_dir) / f"{market}_{interval}.csv"
    cached = _read_csv(path) if path.exists() else []
    by_ts = {c.ts: c for c in cached}

    if not cached or cached[0].ts > start:
        older_end = cached[0].ts - 1 if cached else now
        for c in fetch_candles(market, interval, start, older_end):
            by_ts[c.ts] = c
    if cached:
        for c in fetch_candles(market, interval, cached[-1].ts + step, now):
            by_ts[c.ts] = c

    closed = [by_ts[ts] for ts in sorted(by_ts) if ts + step <= now]  # drop the candle still forming
    _write_csv(path, closed)
    return [c for c in closed if c.ts >= start]
