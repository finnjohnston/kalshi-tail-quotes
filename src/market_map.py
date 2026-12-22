"""Map every Kalshi Fed-rate threshold event to its strike markets.

Events come from /events?series_ticker=KXFED (which also returns the legacy FED-* events).
Markets come from two listings: /historical/markets (settled before Kalshi's historical
cutoff) and /markets (everything newer). We take the union and record which endpoint
serves each market, because candles must be requested from the matching endpoint.

Output: data/processed/markets.csv
    event_ticker, series, ticker, strike, meeting_ts, open_time, close_time,
    status, result, volume, source
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src import http
from src.config import DATA_PROCESSED, DATA_RAW, FED_SERIES, KALSHI_BASE


def _paginate(path: str, key: str, params: dict) -> list[dict]:
    out, cursor = [], None
    while True:
        p = dict(params, limit=200)
        if cursor:
            p["cursor"] = cursor
        d = http.get_json(f"{KALSHI_BASE}{path}", p)
        out.extend(d.get(key, []))
        cursor = d.get("cursor")
        if not cursor:
            return out


def list_events() -> list[dict]:
    events = {}
    for s in FED_SERIES:
        for e in _paginate("/events", "events", {"series_ticker": s}):
            events[e["event_ticker"]] = e
    return sorted(events.values(), key=lambda e: e["event_ticker"])


_STRIKE_IN_TICKER = re.compile(r"-T(\d+(?:\.\d+)?)$")


def _strike(m: dict) -> float | None:
    """floor_strike when present; older (2021-22) markets only carry it in the ticker."""
    if m.get("floor_strike") is not None:
        return float(m["floor_strike"])
    hit = _STRIKE_IN_TICKER.search(m["ticker"])
    return float(hit.group(1)) if hit else None


def list_markets(event_ticker: str) -> list[dict]:
    """Union of historical and live listings; historical wins when a market is in both."""
    by_ticker: dict[str, dict] = {}
    for path, source in (("/markets", "live"), ("/historical/markets", "historical")):
        for m in _paginate(path, "markets", {"event_ticker": event_ticker}):
            by_ticker[m["ticker"]] = dict(m, _source=source)
    return list(by_ticker.values())


def build_map() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = list_events()
    raw_dir = DATA_RAW / "kalshi_markets"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "events.json").write_text(json.dumps(events, indent=1))

    rows = []
    for e in events:
        et = e["event_ticker"]
        markets = list_markets(et)
        (raw_dir / f"{et}.json").write_text(json.dumps(markets, indent=1))
        for m in markets:
            rows.append(
                {
                    "event_ticker": et,
                    "series": e["series_ticker"],
                    "ticker": m["ticker"],
                    "strike": _strike(m),
                    "strike_type": m.get("strike_type") or ("greater" if _STRIKE_IN_TICKER.search(m["ticker"]) else None),
                    # Older events have no strike_date; markets close 5 min before the 2pm ET statement.
                    "meeting_ts": e.get("strike_date") or max(x["close_time"] for x in markets),
                    "open_time": m.get("open_time"),
                    "close_time": m.get("close_time"),
                    "status": m.get("status"),
                    "result": m.get("result"),
                    "volume": float(m.get("volume_fp") or m.get("volume") or 0),
                    "source": m["_source"],
                }
            )
    markets_df = pd.DataFrame(rows).sort_values(["meeting_ts", "strike"]).reset_index(drop=True)
    events_df = (
        markets_df.groupby(["event_ticker", "meeting_ts"])
        .agg(n_strikes=("ticker", "size"), min_strike=("strike", "min"), max_strike=("strike", "max"),
             volume=("volume", "sum"), first_open=("open_time", "min"),
             sources=("source", lambda s: ",".join(sorted(set(s)))))
        .reset_index()
        .sort_values("meeting_ts")
    )
    return markets_df, events_df


def validate(markets: pd.DataFrame, n_events_listed: int) -> list[str]:
    problems = []
    if markets["ticker"].duplicated().any():
        problems.append("duplicate tickers")
    if markets["strike"].isna().any():
        problems.append("markets with no strike")
    if (markets["strike_type"] != "greater").any():
        problems.append("non-threshold ('greater') markets present")
    in_ticker = markets["ticker"].str.extract(_STRIKE_IN_TICKER, expand=False).astype(float)
    bad = markets[(in_ticker - markets["strike"]).abs() > 1e-9]
    if len(bad):
        problems.append(f"ticker/strike mismatch: {bad['ticker'].tolist()[:5]}")
    if markets["event_ticker"].nunique() != n_events_listed:
        problems.append(f"{n_events_listed - markets['event_ticker'].nunique()} listed events have no markets")
    return problems


def main() -> None:
    markets, events = build_map()
    markets.to_csv(DATA_PROCESSED / "markets.csv", index=False)
    events.to_csv(DATA_PROCESSED / "events.csv", index=False)
    print(f"wrote markets.csv ({len(markets)} markets) and events.csv ({len(events)} events)")
    with pd.option_context("display.width", 160, "display.max_rows", 100):
        print(events[["event_ticker", "n_strikes", "min_strike", "max_strike", "volume", "sources"]].to_string(index=False))
    problems = validate(markets, len(events))
    print("\nvalidation:", "OK" if not problems else problems)


if __name__ == "__main__":
    main()
