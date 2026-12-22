"""Checks on the candle fetcher. Tests marked `network` hit the Kalshi API."""
import pandas as pd
import pytest

from src import pull_kalshi

HIST = {"end_period_ts": 1725624420, "open_interest": "218012.00", "volume": "5.00",
        "price": {"close": "0.6200", "previous": "0.6600"},
        "yes_ask": {"open": "0.66", "high": "0.66", "low": "0.66", "close": "0.66"},
        "yes_bid": {"open": "0.60", "high": "0.61", "low": "0.60", "close": "0.61"}}
LIVE = {"end_period_ts": 1796907660, "open_interest_fp": "2710.12", "volume_fp": "0.00",
        "price": {"previous_dollars": "0.99"},
        "yes_ask": {"open_dollars": "1.00", "high_dollars": "1.00", "low_dollars": "1.00", "close_dollars": "1.00"},
        "yes_bid": {"open_dollars": "0.96", "high_dollars": "0.97", "low_dollars": "0.96", "close_dollars": "0.97"}}


def test_normalize_both_schemas():
    df = pull_kalshi.normalize("X", [HIST, LIVE])
    assert list(df.columns) == pull_kalshi.COLUMNS
    assert df.loc[0, "bid_close"] == 0.61 and df.loc[0, "ask_close"] == 0.66
    assert df.loc[0, "trade_close"] == 0.62 and df.loc[0, "volume"] == 5.0
    assert df.loc[1, "bid_close"] == 0.97 and df.loc[1, "ask_close"] == 1.0
    assert pd.isna(df.loc[1, "trade_close"]) and df.loc[1, "open_interest"] == 2710.12
    assert str(df.loc[0, "ts"]) == "2024-09-06 12:07:00+00:00"


@pytest.mark.network
def test_reproduces_sept_2024_example():
    counts = {s: len(pull_kalshi.fetch_candles(f"FED-24SEP-T{s}", "2024-09-06 11:00", "2024-09-06 15:00",
                                               use_cache=False))
              for s in ("4.50", "4.75", "5.00", "5.25")}
    assert counts == {"4.50": 0, "4.75": 3, "5.00": 84, "5.25": 6}
    df = pull_kalshi.fetch_candles("FED-24SEP-T5.00", "2024-09-06 11:00", "2024-09-06 15:00")
    row = df[df.ts == pd.Timestamp("2024-09-06 12:28Z")].iloc[0]
    assert (row.bid_close, row.ask_close) == (0.58, 0.89)


@pytest.mark.network
def test_live_endpoint():
    # Dec 10, 2026 CPI (13:30 UTC) on a market only the live endpoint serves
    df = pull_kalshi.fetch_candles("KXFED-27JAN-T3.50", "2026-12-10 13:00", "2026-12-10 15:30",
                                   source="live", use_cache=False)
    assert len(df) > 0 and df["bid_close"].between(0, 1).all()
