"""Checks on the main-test logic (offline, synthetic). The full script is also checked end to
end on fake worlds built from the real frictions (equal speed, late quotes, slow value)."""
import pandas as pd
import pytest

from src.main_test import t2, verdict
from tests.test_completion import fake


def test_verdict_rule():
    assert verdict({"p_one_sided": 0.01, "p_opposite": 0.99}) == "supported"
    assert verdict({"p_one_sided": 0.20, "p_opposite": 0.80}) == "not supported"
    assert verdict({"p_one_sided": 0.99, "p_opposite": 0.01}).startswith("opposite")
    assert verdict({"p_one_sided": 0.05, "p_opposite": 0.95}) == "not supported"   # strict < 0.05


def test_t2_is_measured_against_the_simulation_benchmark():
    # Noise makes gamma look negative (-0.03 here); a benchmark with the same fake lag cancels it.
    df = fake(n_rel=60, gamma=-0.1, seed=2)
    for k in (2, 5):
        df[f"d_{k}"], df[f"var_d_{k}"] = df.d_1, df.var_d_1
    df["type"], df["m0"], df["in_sample_b"] = "CPI", 0.3, True
    sim_a = pd.DataFrame({"comb__main": [-0.03] * 10})
    r = t2(df, sim_a)
    assert r["benchmark"] == pytest.approx(-0.03)
    assert r["gamma_vs_benchmark"] == pytest.approx(r["gamma"] + 0.03)
    assert r["gap_3_steps"] == pytest.approx(3 * r["gamma_vs_benchmark"])
    assert r["ci_low"] < r["gamma_vs_benchmark"] < r["ci_high"]
