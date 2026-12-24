"""Turn sparse candles into a full minute-by-minute quote panel.

For every (release, strike) pair, build a grid of minutes k = -PRE_MIN..POST_MIN relative
to the release (k = 0 is the minute ending at 8:30 ET). The quote at minute k is the quote
in force at the end of that minute: start from the standing quote at the window start
(from hourly candles), then apply each minute candle as it arrives and carry it forward.

Quote conventions on Kalshi: a bid of 0 means nobody is bidding and an ask of 1.00 means
nobody is offering, i.e. that side of the book is empty. A 1c bid with a 99c ask is a
placeholder left when market makers pull out: the book is effectively empty.

Output: data/processed/panel.parquet, one row per (release, strike, minute):
    release_id, type, event_ticker, meeting_rank, ticker, strike, k,
    bid, ask, mid, spread, updated, volume, one_sided, empty_book, narrow_one_sided,
    wide, crossed, valid, usable
    updated           a candle arrived this minute (something changed)
    one_sided         bid == 0 or ask == 1
    empty_book        bid <= 1c and ask >= 99c: no information about the price
    narrow_one_sided  one-sided but still pins the price within NARROW (e.g. bid 0 / ask 2c
                      means the price is in [0, 2c]; mid = ask/2 and spread = ask still apply)
    wide              spread > WIDE_SPREAD (legacy flag; the analysis weights by spread instead)
    crossed           bid >= ask: a data error
    valid             two-sided, not wide, not crossed (legacy definition)
    usable            the mid carries information: two-sided and not empty or crossed,
                      or narrow one-sided
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.bulk_pull import POST_MIN, PRE_MIN
from src.config import placebo_flag, processed

WIDE_SPREAD = 0.20
EMPTY_BID, EMPTY_ASK = 0.01, 0.99
NARROW = 0.05

PAIR_COLS = ["release_id", "type", "event_ticker", "meeting_rank", "ticker", "strike"]


def build_panel(pairs: pd.DataFrame, candles: pd.DataFrame) -> pd.DataFrame:
    pairs = pairs.copy()
    pairs["t0"] = pd.to_datetime(pairs["t0"], utc=True)
    ks = np.arange(-PRE_MIN, POST_MIN + 1)

    # Full grid: every pair x every minute.
    grid = pairs[PAIR_COLS + ["t0", "prior_bid", "prior_ask"]].loc[pairs.index.repeat(len(ks))].reset_index(drop=True)
    grid["k"] = np.tile(ks, len(pairs))

    # Place candles on the grid.
    c = candles[["release_id", "ticker", "ts", "bid_close", "ask_close", "volume"]].copy()
    c["ts"] = pd.to_datetime(c["ts"], utc=True)
    c = c.merge(pairs[["release_id", "ticker", "t0"]], on=["release_id", "ticker"])
    c["k"] = ((c["ts"] - c["t0"]).dt.total_seconds() // 60).astype(int)
    c = c[(c.k >= -PRE_MIN) & (c.k <= POST_MIN)].drop(columns=["ts", "t0"])

    panel = grid.merge(c, on=["release_id", "ticker", "k"], how="left")
    panel["updated"] = panel["bid_close"].notna()
    panel["volume"] = panel["volume"].fillna(0.0)

    # The window's first minute starts from the standing quote unless a candle overrides it.
    first = panel.k == -PRE_MIN
    panel.loc[first, "bid_close"] = panel.loc[first, "bid_close"].fillna(panel.loc[first, "prior_bid"])
    panel.loc[first, "ask_close"] = panel.loc[first, "ask_close"].fillna(panel.loc[first, "prior_ask"])

    panel = panel.sort_values(["release_id", "ticker", "k"]).reset_index(drop=True)
    g = panel.groupby(["release_id", "ticker"], sort=False)
    panel["bid"] = g["bid_close"].ffill()
    panel["ask"] = g["ask_close"].ffill()

    panel["mid"] = (panel.bid + panel.ask) / 2
    panel["spread"] = panel.ask - panel.bid
    panel["one_sided"] = (panel.bid <= 0) | (panel.ask >= 1)
    panel["wide"] = panel.spread > WIDE_SPREAD
    panel["crossed"] = panel.spread <= 0
    panel["valid"] = ~(panel.one_sided | panel.wide | panel.crossed)
    panel["empty_book"] = (panel.bid <= EMPTY_BID) & (panel.ask >= EMPTY_ASK)
    panel["narrow_one_sided"] = panel.one_sided & (panel.spread <= NARROW) & ~panel.crossed
    two_sided = ~(panel.one_sided | panel.empty_book | panel.crossed)
    panel["usable"] = two_sided | panel.narrow_one_sided

    return panel[PAIR_COLS + ["k", "bid", "ask", "mid", "spread", "updated", "volume",
                              "one_sided", "empty_book", "narrow_one_sided", "wide", "crossed",
                              "valid", "usable"]]


def monotonicity_violations(panel: pd.DataFrame, tol: float = 0.02) -> pd.Series:
    """Share of (release, meeting, minute) ladders where P(rate > s) rises with s by more than tol.

    Thresholds must be non-increasing in the strike; violations come from stale or wide quotes.
    """
    v = panel[panel.valid].sort_values(["release_id", "event_ticker", "k", "strike"])
    jump = v.groupby(["release_id", "event_ticker", "k"])["mid"].diff()
    bad = (jump > tol).groupby([v.release_id, v.event_ticker, v.k]).any()
    return bad


def main() -> None:
    placebo = placebo_flag()
    pairs = pd.read_csv(processed("pairs.csv", placebo))
    candles = pd.read_parquet(processed("candles_1m.parquet", placebo))
    panel = build_panel(pairs, candles)
    out = processed("panel.parquet", placebo)
    panel.to_parquet(out, index=False)

    print(f"wrote {out}: {len(panel):,} rows = {panel.groupby(['release_id', 'ticker']).ngroups:,} pairs x "
          f"{panel.k.nunique()} minutes")
    print(f"minutes with an update: {panel.updated.mean():.1%}")
    print(f"flags: one-sided {panel.one_sided.mean():.1%}, wide {panel.wide.mean():.1%}, "
          f"crossed {panel.crossed.mean():.2%}, valid {panel.valid.mean():.1%}")
    print(f"empty books (1c/99c) {panel.empty_book.mean():.2%}, narrow one-sided {panel.narrow_one_sided.mean():.1%}, "
          f"usable {panel.usable.mean():.1%}")
    bad = monotonicity_violations(panel)
    print(f"strike ladders violating monotonicity (>2c): {bad.mean():.2%} of {len(bad):,}")
    problems = validate(panel, len(pairs))
    print("validation:", "OK" if not problems else problems)


def validate(panel: pd.DataFrame, n_pairs: int) -> list[str]:
    problems = []
    if len(panel) != n_pairs * (PRE_MIN + POST_MIN + 1):
        problems.append("grid is not complete")
    if panel[["bid", "ask"]].isna().any().any():
        problems.append("missing quotes after forward-fill")
    if not panel[["bid", "ask"]].stack().between(0, 1).all():
        problems.append("quote outside [0, 1]")
    return problems


if __name__ == "__main__":
    main()
