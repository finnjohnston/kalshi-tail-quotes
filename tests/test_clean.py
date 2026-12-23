"""Checks on building the minute panel from sparse candles (offline, synthetic data)."""
import pandas as pd
import pytest

from src.bulk_pull import POST_MIN, PRE_MIN
from src.clean import build_panel, monotonicity_violations, validate

T0 = "2024-09-06T12:30:00+00:00"


def _pair(ticker, strike, bid, ask):
    return {"release_id": "NFP-X", "type": "NFP", "event_ticker": "FED-24SEP", "meeting_rank": 1,
            "ticker": ticker, "strike": strike, "t0": T0, "prior_bid": bid, "prior_ask": ask}


def _candle(ticker, minute, bid, ask, volume=0.0):
    return {"release_id": "NFP-X", "ticker": ticker,
            "ts": pd.Timestamp(T0) + pd.Timedelta(minutes=minute),
            "bid_close": bid, "ask_close": ask, "volume": volume}


@pytest.fixture
def panel():
    pairs = pd.DataFrame([_pair("A", 5.0, 0.60, 0.66), _pair("B", 5.25, 0.00, 0.13),
                          _pair("C", 5.50, 0.00, 0.02), _pair("D", 4.75, 0.95, 0.99)])
    candles = pd.DataFrame([
        _candle("A", -23, 0.61, 0.66),
        _candle("A", 2, 0.58, 0.89),            # quote pulled wide after the release
        _candle("A", 6, 0.62, 0.65, volume=100),
        _candle("A", 500, 0.10, 0.20),          # outside the window: ignored
        _candle("D", -3, 0.01, 0.99),           # market maker pulls out: empty book
    ])
    return build_panel(pairs, candles)


def _at(panel, ticker, k):
    return panel[(panel.ticker == ticker) & (panel.k == k)].iloc[0]


def test_grid_is_complete(panel):
    assert len(panel) == 4 * (PRE_MIN + POST_MIN + 1)
    assert validate(panel, 4) == []


def test_starts_from_standing_quote_and_carries_forward(panel):
    assert (_at(panel, "A", -30).bid, _at(panel, "A", -30).ask) == (0.60, 0.66)
    assert (_at(panel, "A", -24).bid, _at(panel, "A", -24).ask) == (0.60, 0.66)
    assert (_at(panel, "A", -23).bid, _at(panel, "A", 1).bid) == (0.61, 0.61)
    assert _at(panel, "A", 5).ask == 0.89
    assert _at(panel, "A", 120).mid == pytest.approx(0.635)


def test_updates_and_volume(panel):
    a = panel[panel.ticker == "A"]
    assert a.updated.sum() == 3 and a.volume.sum() == 100
    assert not panel[panel.ticker == "B"].updated.any()


def test_flags(panel):
    assert _at(panel, "A", 3).wide and not _at(panel, "A", 3).valid
    assert _at(panel, "A", 6).valid
    assert _at(panel, "B", 0).one_sided and not _at(panel, "B", 0).valid


def test_narrow_one_sided_is_usable_wide_one_sided_is_not(panel):
    c, b = _at(panel, "C", 0), _at(panel, "B", 0)
    assert c.narrow_one_sided and c.usable and c.mid == pytest.approx(0.01)  # price in [0, 2c]
    assert b.one_sided and not b.narrow_one_sided and not b.usable           # [0, 13c] is too wide


def test_empty_book_is_not_usable(panel):
    assert _at(panel, "D", -4).usable and not _at(panel, "D", -4).empty_book
    d = _at(panel, "D", 0)
    assert d.empty_book and not d.usable and not d.one_sided  # 1c/99c slips past the one-sided flag


def test_monotonicity_check():
    pairs = pd.DataFrame([_pair("A", 5.0, 0.30, 0.34), _pair("B", 5.25, 0.50, 0.54)])  # higher strike priced higher
    bad = monotonicity_violations(build_panel(pairs, pd.DataFrame(columns=["release_id", "ticker", "ts",
                                                                           "bid_close", "ask_close", "volume"])))
    assert bad.all()
