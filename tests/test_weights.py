"""Checks on the drift-variance estimate and the staleness-adjusted weights (offline, synthetic)."""
import numpy as np
import pandas as pd
import pytest

from src.moves import ENDPOINTS, HORIZONS, clean_mids, measure
from src.weights import add_variances, change_events, estimate_sigma2, price_bin


def _path(quotes, ticker="C", strike=4.50):
    rows, cur = [], None
    for k in range(-30, 121):
        updated = k in quotes
        if updated:
            cur = quotes[k]
        bid, ask = cur
        rows.append({"release_id": "CPI-X", "type": "CPI", "event_ticker": "E", "meeting_rank": 2,
                     "ticker": ticker, "strike": strike, "k": k, "bid": bid, "ask": ask,
                     "mid": (bid + ask) / 2, "spread": ask - bid, "updated": updated,
                     "usable": not (bid <= 0 or ask >= 1) or ask - bid <= 0.05})
    return pd.DataFrame(rows)


def test_price_bins_are_symmetric():
    b = price_bin(pd.Series([0.01, 0.99, 0.30, 0.70]))
    assert b[0] == b[1] == "<2c" and b[2] == b[3] == "25-50c"


def test_change_events_measure_gaps_from_the_release():
    p = clean_mids(_path({-30: (0.38, 0.42), -10: (0.39, 0.43), 4: (0.48, 0.52), 10: (0.50, 0.54)}))
    ev = change_events(p)
    assert list(ev.gap) == [4, 6]                       # first gap counted from the release
    assert ev.dM.tolist() == pytest.approx([0.09, 0.02])  # from the 41c level in force at the release
    assert ev.noise.tolist() == pytest.approx([2 * 0.04**2 / 12] * 2)


def test_sigma2_recovers_random_walk_variance():
    rng = np.random.default_rng(1)
    n = 20000
    ev = pd.DataFrame({"gap": rng.integers(1, 10, n)})
    ev["dM"] = rng.normal(0, np.sqrt(0.0004 * ev.gap))  # true sigma = 2c per sqrt(minute)
    ev["noise"] = 0.0
    ev["bin"] = pd.Categorical(["25-50c"] * n, categories=["<2c", "2-5c", "5-10c", "10-25c", "25-50c"])
    s2 = estimate_sigma2(ev)
    assert s2["25-50c"] == pytest.approx(0.0004, rel=0.05)
    assert s2["<2c"] == pytest.approx(s2["25-50c"])     # empty bins fall back to the pooled value


def test_stale_quote_gets_less_weight_than_fresh_one():
    stale = _path({-30: (0.03, 0.04)}, "T", 5.25)                        # tight, untouched since before
    fresh = _path({-30: (0.38, 0.42), 1: (0.44, 0.48), 29: (0.45, 0.49)}, "C")  # wide, just updated
    panel = pd.concat([stale, fresh], ignore_index=True)
    p = clean_mids(panel)
    sigma2 = pd.Series(0.0004, index=["<2c", "2-5c", "5-10c", "10-25c", "25-50c"])
    m = add_variances(measure(panel, p), p, sigma2, HORIZONS, ENDPOINTS).set_index("ticker")
    # spread only: the stale 1c-spread quote would look 16x more precise than the 4c one
    assert m.loc["T", "var_mid_1"] == pytest.approx(0.01**2 / 12 + 0.0004 * 1)
    assert m.loc["C", "var_mid_1"] == pytest.approx(0.04**2 / 12)        # age 0
    assert m.loc["T", "var_mid_30"] > m.loc["C", "var_mid_30"]           # staleness now dominates
    assert m.loc["C", "var_d_30"] == pytest.approx(m.loc["C", "var_mid_30"] + m.loc["C", "var_m0"])
