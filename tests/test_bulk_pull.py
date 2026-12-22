"""Checks on pair selection and standing-quote logic (offline, synthetic tables)."""
import pandas as pd

from src.bulk_pull import select_pairs, standing_quote

RELEASES = pd.DataFrame({"release_id": ["CPI-X"], "type": ["CPI"],
                         "datetime_utc": ["2024-09-11T12:30:00+00:00"]})


def _market(event, strike, meeting, open_time="2024-01-01T00:00:00Z", close=None):
    close = close or meeting
    return {"event_ticker": event, "ticker": f"{event}-T{strike:.2f}", "strike": strike,
            "series": "FED", "source": "historical", "meeting_ts": meeting,
            "open_time": open_time, "close_time": close}


MARKETS = pd.DataFrame([
    _market("FED-24JUL", 5.0, "2024-07-31T18:00:00Z"),                      # already happened
    _market("FED-24SEP", 5.0, "2024-09-18T18:00:00Z"),
    _market("FED-24SEP", 5.25, "2024-09-18T18:00:00Z"),
    _market("FED-24SEP", 4.0, "2024-09-18T18:00:00Z", open_time="2024-09-12T00:00:00Z"),  # not open yet
    _market("FED-24NOV", 5.0, "2024-11-07T19:00:00Z"),
    _market("FED-24DEC", 5.0, "2024-12-18T19:00:00Z"),
    _market("FED-25JAN", 5.0, "2025-01-29T19:00:00Z"),                      # 4th meeting
])


def test_next_three_meetings_only():
    p = select_pairs(RELEASES, MARKETS)
    assert list(p.drop_duplicates("event_ticker").event_ticker) == ["FED-24SEP", "FED-24NOV", "FED-24DEC"]
    assert list(p.drop_duplicates("event_ticker").meeting_rank) == [1, 2, 3]


def test_only_strikes_open_at_release():
    p = select_pairs(RELEASES, MARKETS)
    assert set(p[p.event_ticker == "FED-24SEP"].strike) == {5.0, 5.25}


def test_standing_quote_uses_last_candle_at_or_before():
    hourly = pd.DataFrame({"ts": pd.to_datetime(["2024-08-27 14:00Z", "2024-09-11 12:00Z", "2024-09-11 13:00Z"]),
                           "bid_close": [0.98, 0.97, 0.50], "ask_close": [1.0, 0.99, 0.60]})
    q = standing_quote(hourly, pd.Timestamp("2024-09-11 12:00Z"))
    assert (q["prior_bid"], q["prior_ask"]) == (0.97, 0.99)
    assert pd.isna(standing_quote(hourly, pd.Timestamp("2024-01-01", tz="UTC"))["prior_ts"])
