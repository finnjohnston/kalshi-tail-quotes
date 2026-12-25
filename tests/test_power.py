"""Checks on the power-analysis helpers (offline, synthetic)."""
import numpy as np
import pandas as pd
import pytest

from src.power import base_path, lag_g_for, quote_lag_for, summarize


def test_base_path_shape():
    p = base_path()
    assert p[0] == 0 and p[1] == pytest.approx(1 - np.exp(-0.5)) and p[50] == 1 and p[120] == 1


def test_lag_g_gives_the_requested_shortfall_for_a_three_step_tail():
    p = base_path()
    for behind in (0.1, 0.25, 0.5):
        g = lag_g_for(behind, p)
        assert p[1] ** (1 + 3 * g) == pytest.approx(p[1] * (1 - behind))
    assert lag_g_for(0.0, p) == 0.0


def test_summarize_power_formula():
    # shift of 2.5 SE: power at 5% one-sided = Phi(2.5 - 1.645) = 0.80; no shift -> alpha
    null = pd.DataFrame({"world": "value", "behind": 0.0, "gamma_comb": [0.01] * 3, "se_gamma_comb": 0.1})
    lag = pd.DataFrame({"world": "value", "behind": 0.5, "gamma_comb": [0.01 - 0.25] * 3, "se_gamma_comb": 0.1})
    s = summarize(pd.concat([null, lag])).set_index("behind_at_minute_1")
    assert s.loc[0.0, "power_gamma_comb_a0.05"] == pytest.approx(0.05)
    assert s.loc[0.5, "power_gamma_comb_a0.05"] == pytest.approx(0.80, abs=0.005)


def test_quote_lag_gives_the_requested_rate_for_a_three_step_tail():
    for behind in (0.0, 0.25, 0.5):
        assert quote_lag_for(behind) ** 3 == pytest.approx(1 - behind)


def test_quote_lag_gives_the_requested_rate_for_a_three_step_tail():
    for behind in (0.0, 0.25, 0.5):
        assert quote_lag_for(behind) ** 3 == pytest.approx(1 - behind)
