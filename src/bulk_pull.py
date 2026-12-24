"""Download Kalshi candles for every (release, strike) pair in the sample.

For each release at time t0:
  * meetings: the next N_MEETINGS Fed meetings after t0 that have at least one strike open at t0
  * strikes:  every strike of those meetings that was open at t0
  * minute candles over [t0 - PRE_MIN, t0 + POST_MIN]

Candles only appear in minutes when something changed, and tail strikes can go days without
a change, so the minute window alone often can't tell us the quote standing at its start.
For that we also pull hourly candles once per contract over its whole life. The window
starts on the hour (8:00 ET = 12:00 or 13:00 UTC), so the last hourly candle ending at or
before the window start gives the exact standing quote.

Outputs (data/processed/):
  pairs.csv        one row per (release, strike): metadata, standing quote, candle counts, status
  candles_1m.parquet  sparse minute candles, tagged with release_id
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from src import pull_kalshi
from src.config import DATA_PROCESSED, processed

N_MEETINGS = 3
PRE_MIN = 30
POST_MIN = 120


def select_pairs(releases: pd.DataFrame, markets: pd.DataFrame, n_meetings: int = N_MEETINGS) -> pd.DataFrame:
    """(release, strike) pairs to download. Pure function of the two tables."""
    mk = markets.copy()
    for c in ("meeting_ts", "open_time", "close_time"):
        mk[c] = pd.to_datetime(mk[c], utc=True)
    rows = []
    for rel in releases.itertuples(index=False):
        t0 = pd.Timestamp(rel.datetime_utc)
        live = mk[(mk.open_time <= t0) & (mk.close_time > t0) & (mk.meeting_ts > t0)]
        meetings = live.groupby("event_ticker")["meeting_ts"].first().sort_values()
        for rank, (event, meeting_ts) in enumerate(meetings.iloc[:n_meetings].items(), start=1):
            for m in live[live.event_ticker == event].itertuples(index=False):
                rows.append({
                    "release_id": rel.release_id, "type": rel.type, "t0": t0,
                    "event_ticker": event, "meeting_rank": rank, "meeting_ts": meeting_ts,
                    "ticker": m.ticker, "strike": m.strike, "series": m.series, "source": m.source,
                    "open_time": m.open_time, "close_time": m.close_time,
                })
    return pd.DataFrame(rows)


def standing_quote(hourly: pd.DataFrame, at: pd.Timestamp) -> dict:
    """Bid/ask in force at `at`, from the last hourly candle ending at or before it."""
    before = hourly[hourly.ts <= at]
    if before.empty:
        return {"prior_ts": pd.NaT, "prior_bid": None, "prior_ask": None}
    last = before.iloc[-1]
    return {"prior_ts": last.ts, "prior_bid": last.bid_close, "prior_ask": last.ask_close}


def run(limit: int | None = None, placebo: bool = False) -> None:
    releases = pd.read_csv(DATA_PROCESSED / ("placebo_days.csv" if placebo else "releases.csv"))
    markets = pd.read_csv(DATA_PROCESSED / "markets.csv")
    pairs = select_pairs(releases, markets)
    if limit:
        pairs = pairs[pairs.release_id.isin(pairs.release_id.unique()[:limit])]
    print(f"{len(pairs)} pairs, {pairs.release_id.nunique()} releases, {pairs.ticker.nunique()} contracts")

    # Hourly candles once per contract, over its life.
    hourly: dict[str, pd.DataFrame] = {}
    contracts = pairs.drop_duplicates("ticker")
    t_start = time.monotonic()
    for i, c in enumerate(contracts.itertuples(index=False), 1):
        try:
            hourly[c.ticker] = pull_kalshi.fetch_candles(
                c.ticker, c.open_time, c.close_time, source=c.source, series=c.series, interval=60)
        except Exception as e:  # logged per pair below
            print(f"  hourly FAILED {c.ticker}: {e}")
        if i % 50 == 0:
            print(f"  hourly {i}/{len(contracts)}  ({time.monotonic() - t_start:.0f}s)")

    # Minute candles per pair.
    frames, log = [], []
    for i, p in enumerate(pairs.itertuples(index=False), 1):
        start = p.t0 - pd.Timedelta(minutes=PRE_MIN)
        end = p.t0 + pd.Timedelta(minutes=POST_MIN)
        rec = p._asdict()
        try:
            df = pull_kalshi.fetch_candles(p.ticker, start, end, source=p.source, series=p.series)
            df.insert(0, "release_id", p.release_id)
            frames.append(df)
            rec.update(status="ok", n_candles=len(df), n_trades=int((df.volume > 0).sum()),
                       **standing_quote(hourly.get(p.ticker, pd.DataFrame(columns=["ts"])), start))
            if p.ticker not in hourly:
                rec["status"] = "no_hourly"
        except Exception as e:
            rec.update(status=f"error: {e}", n_candles=0, n_trades=0)
        log.append(rec)
        if i % 250 == 0:
            print(f"  minute {i}/{len(pairs)}  ({time.monotonic() - t_start:.0f}s)")

    log_df = pd.DataFrame(log)
    candles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    log_df.to_csv(processed("pairs.csv", placebo), index=False)
    candles.to_parquet(processed("candles_1m.parquet", placebo), index=False)
    print(f"\nwrote {processed('pairs.csv', placebo).name} ({len(log_df)} rows) and {processed('candles_1m.parquet', placebo).name} ({len(candles)} rows)")
    print(log_df.status.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N releases (for a quick trial)")
    ap.add_argument("--placebo", action="store_true", help="download the placebo (quiet) days")
    args = ap.parse_args()
    run(args.limit, args.placebo)
