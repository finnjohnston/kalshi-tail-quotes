"""Fetch 1-minute Kalshi candles for one market over one time window.

Two endpoints, depending on whether the market settled before Kalshi's historical cutoff
(markets.csv records which one serves each market):
    historical: /historical/markets/{ticker}/candlesticks
    live:       /series/{series}/markets/{ticker}/candlesticks
They name fields differently (e.g. "close" vs "close_dollars", "volume" vs "volume_fp");
normalize() maps both onto one schema.

Kalshi only emits a candle for a minute in which something changed (quote, trade or OI),
so the output is sparse; forward-fill onto a full minute grid before using it.

Raw responses are cached in data/raw/candles/<ticker>/<start>_<end>_<interval>.json, so a
rerun of the same request does not hit the API. Empty responses are cached too.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src import http
from src.config import DATA_RAW, KALSHI_BASE

MAX_CANDLES = 5000  # per request, per Kalshi docs
COLUMNS = [
    "ticker", "ts", "bid_open", "bid_high", "bid_low", "bid_close",
    "ask_open", "ask_high", "ask_low", "ask_close", "trade_close", "volume", "open_interest",
]


def _to_epoch(t) -> int:
    if isinstance(t, (int, float)):
        return int(t)
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp())


def _url(ticker: str, source: str, series: str) -> str:
    if source == "historical":
        return f"{KALSHI_BASE}/historical/markets/{ticker}/candlesticks"
    if source == "live":
        return f"{KALSHI_BASE}/series/{series}/markets/{ticker}/candlesticks"
    raise ValueError(f"unknown source {source!r}")


def _cache_path(ticker: str, start: int, end: int, interval: int):
    return DATA_RAW / "candles" / ticker / f"{start}_{end}_{interval}.json"


def fetch_raw(ticker: str, start, end, *, source: str = "historical", series: str = "KXFED",
              interval: int = 1, use_cache: bool = True) -> list[dict]:
    """Raw candle dicts for [start, end] (UTC; epoch seconds, ISO string or Timestamp)."""
    start_s, end_s = _to_epoch(start), _to_epoch(end)
    cache = _cache_path(ticker, start_s, end_s, interval)
    if use_cache and cache.exists():
        return json.loads(cache.read_text())

    candles: list[dict] = []
    chunk = MAX_CANDLES * interval * 60
    lo = start_s
    while lo <= end_s:
        hi = min(lo + chunk, end_s)
        d = http.get_json(_url(ticker, source, series),
                          {"start_ts": lo, "end_ts": hi, "period_interval": interval})
        candles.extend(d.get("candlesticks") or [])
        lo = hi + 1
    # chunk edges can overlap by one candle
    candles = list({c["end_period_ts"]: c for c in candles}.values())
    candles.sort(key=lambda c: c["end_period_ts"])

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(candles))
    return candles


def _num(d: dict | None, *keys: str) -> float | None:
    """First present, non-null field among keys, as float (prices are in dollars, 0-1)."""
    if not d:
        return None
    for k in keys:
        v = d.get(k)
        if v is not None:
            return float(v)
    return None


def normalize(ticker: str, candles: list[dict]) -> pd.DataFrame:
    rows = []
    for c in candles:
        bid, ask, price = c.get("yes_bid"), c.get("yes_ask"), c.get("price")
        rows.append({
            "ticker": ticker,
            "ts": datetime.fromtimestamp(c["end_period_ts"], tz=timezone.utc),
            **{f"bid_{f}": _num(bid, f, f"{f}_dollars") for f in ("open", "high", "low", "close")},
            **{f"ask_{f}": _num(ask, f, f"{f}_dollars") for f in ("open", "high", "low", "close")},
            "trade_close": _num(price, "close", "close_dollars"),
            "volume": _num(c, "volume", "volume_fp") or 0.0,
            "open_interest": _num(c, "open_interest", "open_interest_fp"),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def fetch_candles(ticker: str, start, end, **kw) -> pd.DataFrame:
    """Normalized, sparse 1-minute candles. ts is the END of each minute (UTC)."""
    return normalize(ticker, fetch_raw(ticker, start, end, **kw))


def main() -> None:
    """Demo: the Sept 6, 2024 jobs report (12:30 UTC) for the FED-24SEP strikes."""
    for strike in ("4.50", "4.75", "5.00", "5.25"):
        df = fetch_candles(f"FED-24SEP-T{strike}", "2024-09-06 11:00", "2024-09-06 15:00")
        print(f"T{strike}: {len(df)} candles")
        if strike == "5.00":
            print(df[(df.ts >= "2024-09-06 12:24Z") & (df.ts <= "2024-09-06 12:36Z")]
                  [["ts", "bid_close", "ask_close", "volume"]].to_string(index=False))


if __name__ == "__main__":
    main()
