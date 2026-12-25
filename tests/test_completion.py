"""Checks on the completion regression, on fake data where the true answer is known."""
import numpy as np
import pandas as pd
import pytest

from src.completion import (effective_releases, fit_bands, fit_combined, fit_completion,
                            leave_one_out, prepare, run_horizons, weight_shares)


def fake(n_rel=60, per_rel=10, gamma=0.0, beta=0.8, beta_sd=0.05, v_m0=1e-6, v_k=1e-6, v_end=1e-6,
         seed=0, steps_by_release=None, beta_by_release=None):
    """Releases with strikes at random distances. Tails move less (x* shrinks with distance).

    True completion at minute 1: beta_e + gamma * steps. Errors: m0, minute-1 and endpoint
    levels each get independent noise with the given variances (m0 noise is shared).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_rel):
        surprise = rng.choice([-1, 1]) * rng.uniform(0.05, 0.20)
        b_e = beta_by_release(e) if beta_by_release else beta + rng.normal(0, beta_sd)
        for j in range(per_rel):
            steps = steps_by_release(e, j, rng) if steps_by_release else rng.uniform(0, 4)
            x_true = surprise * np.exp(-steps / 1.5)
            y_true = (b_e + gamma * steps) * x_true
            e_m0, e_k, e_end = (rng.normal(0, np.sqrt(v)) for v in (v_m0, v_k, v_end))
            rows.append({"release_id": f"R{e:02d}", "meeting_rank": 1 + j % 3, "steps": steps,
                         "d_1": y_true + e_k - e_m0, "dinf_60": x_true + e_end - e_m0,
                         "d_2": y_true + e_k - e_m0, "d_5": y_true + e_k - e_m0,
                         "var_d_1": v_k + v_m0, "var_d_2": v_k + v_m0, "var_d_5": v_k + v_m0,
                         "var_dinf_60": v_end + v_m0, "var_m0": v_m0})
    return pd.DataFrame(rows)


def test_recovers_a_true_tail_lag():
    r = fit_completion(fake(gamma=-0.10), k=1)
    assert r["gamma"] == pytest.approx(-0.10, abs=0.01)
    assert r["beta_center"] == pytest.approx(0.80, abs=0.03)
    assert r["p_one_sided"] < 0.001


def test_equal_speed_gives_no_lag():
    r = fit_completion(fake(gamma=0.0), k=1)
    assert abs(r["gamma"]) < 0.01 and r["p_one_sided"] > 0.05


def test_per_release_beta_removes_lag_from_mixing_releases():
    # No lag inside any release, but fast releases only have central strikes and slow releases
    # have far strikes: a single pooled beta would read that as a tail lag.
    steps = lambda e, j, rng: rng.uniform(0, 1) if e % 2 == 0 else rng.uniform(0, 4)
    betas = lambda e: 0.95 if e % 2 == 0 else 0.55
    df = fake(gamma=0.0, steps_by_release=steps, beta_by_release=betas)
    pooled = fit_completion(df, k=1, per_release=False)
    within = fit_completion(df, k=1, per_release=True)
    assert pooled["gamma"] < -0.05                       # spurious lag
    assert abs(within["gamma"]) < 0.01                    # gone when comparing within releases


def test_noise_in_eventual_move_fakes_a_lag():
    # Equal speed, but the endpoint is noisy relative to small tail moves (attenuation): the
    # reason every real estimate is compared with the equal-speed simulation.
    df = fake(n_rel=80, gamma=0.0, v_end=0.01**2, v_k=0.005**2, v_m0=1e-6, seed=3)
    assert fit_completion(df, k=1)["gamma"] < -0.03


def test_combined_recovers_lag_and_is_sharper_than_one_minute():
    # independent minute noise at each horizon, so stacking horizons adds information
    rng = np.random.default_rng(5)
    df = fake(n_rel=60, gamma=-0.1, v_k=0.003**2, seed=5)
    for k in (2, 5):
        df[f"d_{k}"] = df.d_1 + rng.normal(0, 0.003, len(df))
        df[f"var_d_{k}"] = df.var_d_1 + 0.003**2
    c = fit_combined(df)
    one = fit_completion(df, k=1)
    assert c["gamma"] == pytest.approx(-0.1, abs=3 * c["se"]) and c["p_one_sided"] < 0.01
    assert c["se"] < one["se"]
    null = fake(n_rel=60, gamma=0.0, seed=6)
    assert abs(fit_combined(null)["gamma"]) < 0.02


def test_bands_follow_the_true_line():
    b = fit_bands(fake(gamma=-0.10, n_rel=100), k=1).set_index("band")
    assert b.loc["1-2", "diff_vs_center"] == pytest.approx(-0.10, abs=0.04)
    assert b.loc["2-3", "diff_vs_center"] == pytest.approx(-0.20, abs=0.06)
    assert b.weight_share.sum() == pytest.approx(1.0)
    assert b.loc["0-1", "weight_share"] > b.loc["3+", "weight_share"]  # tails move less, weigh less


def test_effective_releases_and_shares():
    d = prepare(fake(), k=1)
    assert 1 <= effective_releases(d) <= d.release_id.nunique()
    assert weight_shares(d).sum() == pytest.approx(1.0)


def test_zero_eventual_moves_are_dropped():
    df = fake()
    df.loc[:4, "dinf_60"] = 0.0
    assert len(prepare(df, k=1)) == len(df) - 5


def test_run_horizons_holm_and_endpoint():
    tab = run_horizons(fake(gamma=-0.05), horizons=[1, 2, 5])
    assert list(tab.k) == [1, 2, 5]
    assert (tab.p_holm >= tab.p_one_sided - 1e-12).all()


def test_leave_one_out_has_one_row_per_release():
    df = fake(n_rel=12, gamma=-0.1)
    loo = leave_one_out(df, k=1)
    assert len(loo) == 12 and (loo.gamma < 0).all()
