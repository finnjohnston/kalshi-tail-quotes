"""Checks on the implied distribution, sample rules and labels (offline, synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from src.strike_labels import build, difference_matrix, implied_distribution

STRIKES = np.array([4.00, 4.25, 4.50, 4.75, 5.00])
PROBS = np.array([0.95, 0.80, 0.45, 0.15, 0.04])  # P(rate > s), the worked example


def test_difference_matrix_shape_and_rows():
    D = difference_matrix(3)
    assert D.shape == (4, 5)
    assert (D.sum(axis=1) == 0).all()  # each bucket is a difference of two thresholds


def test_bucket_probabilities_sum_to_one_and_match_example():
    d = implied_distribution(STRIKES, PROBS)
    assert d["pi"].sum() == pytest.approx(1.0)
    assert d["pi"] == pytest.approx([0.05, 0.15, 0.35, 0.30, 0.11, 0.04])
    # 0.05*4.00 + 0.15*4.50 ... with bucket values [4.00, 4.25, 4.50, 4.75, 5.00, 5.25]
    assert d["mean"] == pytest.approx(0.05*4.00 + 0.15*4.25 + 0.35*4.50 + 0.30*4.75 + 0.11*5.00 + 0.04*5.25)


def test_isotonic_fixes_non_monotone_ladder():
    d = implied_distribution(STRIKES, np.array([0.95, 0.60, 0.65, 0.15, 0.04]))
    assert (np.diff(d["p_iso"]) <= 1e-12).all()
    assert (d["pi"] >= -1e-12).all()
    assert d["p_iso"][1] == pytest.approx(0.625) and d["p_iso"][2] == pytest.approx(0.625)


def test_order_of_input_does_not_matter():
    perm = np.array([3, 0, 4, 1, 2])
    a, b = implied_distribution(STRIKES, PROBS), implied_distribution(STRIKES[perm], PROBS[perm])
    assert a["mean"] == pytest.approx(b["mean"])
    assert b["p_iso"] == pytest.approx(PROBS[perm])


def _panel(mids, one_sided=None):
    """Pre-window panel for one release/meeting with constant quotes."""
    rows = []
    for i, (s, m) in enumerate(zip(STRIKES, mids)):
        for k in range(-30, -4):
            rows.append({"release_id": "CPI-X", "type": "CPI", "event_ticker": "E", "meeting_rank": 2,
                         "ticker": f"E-T{s:.2f}", "strike": s, "k": k, "mid": m, "spread": 0.04,
                         "one_sided": bool(one_sided and one_sided[i]), "volume": 0.0, "updated": False})
    return pd.DataFrame(rows)


RELEASES = pd.DataFrame({"release_id": ["CPI-X"], "contaminated": [False]})


def test_sample_rules_and_labels():
    st, meet = build(_panel(PROBS, one_sided=[False, False, False, False, True]), RELEASES)
    st = st.set_index("strike")
    assert not st.loc[5.00, "in_sample"]                       # one-sided
    assert st.loc[[4.00, 4.25, 4.50, 4.75], "in_sample"].all()
    # E[r] = 4.60: strike 4.50 sits at 4.625 (2.5bp away) -> central; 4.00 at 4.125 (47.5bp) -> middle
    assert st.loc[4.50, "label"] == "central" and st.loc[4.00, "label"] == "middle"
    assert st.loc[5.00, "label"] == "tail" and meet.n_in_sample.iat[0] == 4  # 5.125 is 52.5bp away


def test_meeting_needs_three_strikes():
    st, _ = build(_panel(PROBS, one_sided=[True, True, True, False, False]), RELEASES)
    assert not st.in_sample.any()
