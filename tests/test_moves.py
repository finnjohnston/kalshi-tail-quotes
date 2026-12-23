"""Checks on measuring moves, the spread rule, endpoints and the half-life fit (offline, synthetic)."""
import numpy as np
import pandas as pd
import pytest

from src.moves import fit_lambda, half_life, measure


def _path(quotes, ticker="E-T4.50", strike=4.50):
    """Panel rows for one strike. quotes: {k: (bid, ask)}; carried forward between entries."""
    rows, cur = [], None
    for k in range(-30, 121):
        updated = k in quotes
        if updated:
            cur = quotes[k]
        bid, ask = cur
        one_sided = bid <= 0 or ask >= 1
        rows.append({"release_id": "CPI-X", "type": "CPI", "event_ticker": "E", "meeting_rank": 2,
                     "ticker": ticker, "strike": strike, "k": k, "bid": bid, "ask": ask,
                     "mid": (bid + ask) / 2, "spread": ask - bid, "updated": updated,
                     "usable": (not one_sided) or (ask - bid <= 0.05)})
    return pd.DataFrame(rows)


def test_move_endpoint_and_completion():
    # 30c -> 46c at k=1 -> 50c from k=5 on (spread 4c throughout)
    q = {-30: (0.28, 0.32), 1: (0.44, 0.48), 5: (0.48, 0.52)}
    m = measure(_path(q)).iloc[0]
    assert m.m0 == pytest.approx(0.30)
    assert m.d_1 == pytest.approx(0.16) and m.dinf_60 == pytest.approx(0.20)
    assert m.cr_1 == pytest.approx(0.80) and m.cr_5 == pytest.approx(1.0)
    assert m.last_change_1 == 1 and m.last_change_30 == 5


def test_m0_uses_only_the_pre_window():
    q = {-30: (0.28, 0.32), -4: (0.58, 0.62)}  # change at k=-4 is after the pre-window ends
    assert measure(_path(q)).iloc[0].m0 == pytest.approx(0.30)


def test_pulled_bid_does_not_count_as_a_move():
    # market maker pulls the bid at k=1 (44/48 -> 30/48): mid 46 -> 39 with no repricing
    q = {-30: (0.44, 0.48), 1: (0.30, 0.48), 3: (0.44, 0.48)}
    m = measure(_path(q)).iloc[0]
    assert m.d_1 == pytest.approx(0.0)              # clean mid carried forward
    assert m.d_raw_1 == pytest.approx(-0.07)        # raw mid would show a fake 7c drop


def test_narrow_one_sided_tail_is_measured():
    q = {-30: (0.00, 0.02), 10: (0.02, 0.04)}       # deep tail: [0, 2c] -> 3c
    m = measure(_path(q, "E-T5.25", 5.25)).iloc[0]
    assert m.m0 == pytest.approx(0.01) and m.dinf_60 == pytest.approx(0.02)
    assert m.d_5 == pytest.approx(0.0) and m.cr_10 == pytest.approx(1.0)


def test_no_move_gives_undefined_ratio():
    m = measure(_path({-30: (0.00, 0.01)})).iloc[0]
    assert m.dinf_60 == 0 and np.isnan(m.cr_1)


def test_alternative_endpoints():
    q = {-30: (0.28, 0.32), 1: (0.38, 0.42), 40: (0.48, 0.52), 100: (0.58, 0.62)}
    m = measure(_path(q)).iloc[0]
    assert (m.dinf_30, m.dinf_60, m.dinf_120) == pytest.approx((0.10, 0.20, 0.30))


def test_fit_lambda_recovers_true_rate():
    t = np.tile([1, 2, 5, 10, 30], 50).astype(float)
    rng = np.random.default_rng(0)
    cr = 1 - np.exp(-0.35 * t) + rng.normal(0, 0.05, t.size)
    lam = fit_lambda(t, cr)
    assert lam == pytest.approx(0.35, rel=0.1)
    assert half_life(lam) == pytest.approx(np.log(2) / 0.35, rel=0.1)
