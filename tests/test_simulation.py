"""Checks on the equal-speed simulation (offline, synthetic)."""
import numpy as np
import pandas as pd
import pytest

from src.simulation import central_path, estimates, measure_simulated, real_changes, simulate_panel

INSTANT = np.r_[0.0, np.ones(120)]          # everything done from minute 1


def world(n_rel=3, strikes=((4.50, 0.5, 0.30, 0.20, 0.02),), real_update_ks=(1,)):
    """Real-looking inputs. strikes: (strike, steps, m0, dinf, spread). Real quotes change at the
    given minutes only (and are otherwise flat), which version (b) copies."""
    panel, moves, st = [], [], []
    for e in range(n_rel):
        rid = f"CPI-R{e}"
        for strike, steps, m0, dinf, spread in strikes:
            tk = f"E{e}-T{strike:.2f}"
            for k in range(-30, 121):
                bump = 0.01 if k in real_update_ks else 0.0   # a one-minute real quote change
                bid = round(m0 - spread / 2 + bump, 2)
                panel.append({"release_id": rid, "type": "CPI", "event_ticker": f"E{e}", "meeting_rank": 2,
                              "ticker": tk, "strike": strike, "k": k, "bid": bid, "ask": bid + spread,
                              "spread": spread})
            moves.append({"release_id": rid, "ticker": tk, "m0": m0, "dinf_60": dinf, "steps": steps})
            st.append({"release_id": rid, "ticker": tk, "in_sample": True, "in_sample_b": True,
                       "label": "tail" if steps >= 2 else "central", "steps": steps, "dist_bp": steps * 25,
                       "contaminated": False, "pre_spread": spread, "pre_updates": 3, "pre_volume": 10})
    return pd.DataFrame(panel), pd.DataFrame(moves), pd.DataFrame(st)


def _at(sim, k, ticker=None):
    s = sim[sim.k == k]
    return s if ticker is None else s[s.ticker == ticker].iloc[0]


def test_version_a_follows_the_true_value_with_real_spread():
    panel, moves, _ = world()
    sim = simulate_panel(panel, moves, INSTANT, "a", np.random.default_rng(0))
    before, after = _at(sim, -10).iloc[0], _at(sim, 5).iloc[0]
    assert before.bid <= 0.30 <= before.ask and after.bid <= 0.50 <= after.ask
    assert after.spread == pytest.approx(0.02)
    assert np.allclose((sim.bid * 100) % 1, 0) or np.allclose(np.round(sim.bid * 100), sim.bid * 100)  # whole cents


def test_version_b_only_changes_when_the_real_quote_changed():
    panel, moves, _ = world(real_update_ks=(40,))   # real quote first changes at minute 40
    sim = simulate_panel(panel, moves, INSTANT, "b", np.random.default_rng(0))
    assert _at(sim, 39).iloc[0].mid == pytest.approx(_at(sim, 0).iloc[0].mid)   # stale until 40
    assert _at(sim, 40).iloc[0].mid == pytest.approx(0.50, abs=0.01)            # then jumps fully


def test_floor_makes_quote_one_sided():
    panel, moves, _ = world(strikes=((5.25, 3.0, 0.02, -0.02, 0.02),))
    sim = simulate_panel(panel, moves, INSTANT, "a", np.random.default_rng(0))
    q = _at(sim, 60).iloc[0]
    assert q.bid == 0.0 and q.ask <= 0.02 and q.usable              # narrow one-sided, still usable


def test_same_seed_same_world():
    panel, moves, _ = world()
    a = simulate_panel(panel, moves, INSTANT, "a", np.random.default_rng(7))
    b = simulate_panel(panel, moves, INSTANT, "a", np.random.default_rng(7))
    pd.testing.assert_frame_equal(a, b)


def test_real_changes_flags_only_actual_quote_moves():
    panel, _, _ = world(real_update_ks=(5, 9))
    ch = panel[real_changes(panel)]
    assert set(ch.k) <= {5, 6, 9, 10}                                # on and off the bumps


def test_pipeline_runs_and_equal_speed_with_big_moves_shows_no_lag():
    rng = np.random.default_rng(1)
    strikes = [(4.00 + 0.25 * i, s, 0.5, float(rng.choice([-1, 1])) * 0.15, 0.02)
               for i, s in enumerate([0.2, 0.6, 1.2, 1.8, 2.5, 3.2])]
    half = np.r_[0.0, 1 - np.exp(-0.5 * np.arange(1, 121))]
    panel, moves, st = world(n_rel=40, strikes=strikes)
    # vary the move size and sign per release so releases differ
    moves["dinf_60"] *= np.repeat(rng.uniform(0.5, 1.5, 40) * rng.choice([-1, 1], 40), len(strikes))
    sim = simulate_panel(panel, moves, half, "a", np.random.default_rng(2))
    mv = measure_simulated(sim, st)
    assert len(mv) == 40 * len(strikes) and mv.event.notna().all()
    est = estimates(mv, horizons=(1, 5))
    assert abs(est["gamma_1"]) < 0.03 and abs(est["gamma_5"]) < 0.03   # same speed everywhere
    assert np.isfinite(est["hr_steps"])


def test_central_path_recovers_central_completion_and_reaches_one():
    rng = np.random.default_rng(0)
    n = 400
    dinf = rng.choice([-1, 1], n) * rng.uniform(0.05, 0.2, n)
    true = {1: 0.4, 2: 0.6, 5: 0.8, 10: 0.9, 30: 1.0}
    mv = pd.DataFrame({"steps": rng.uniform(0, 3, n), "dinf_60": dinf})
    for k, c in true.items():
        mv[f"d_{k}"] = c * dinf + rng.normal(0, 0.002, n)
        mv[f"var_d_{k}"] = 1e-4
    path = central_path(mv)
    assert path[0] == 0 and path[50] == 1 and path[120] == 1
    for k, c in true.items():
        assert path[k] == pytest.approx(c, abs=0.02)
    assert path[3] == pytest.approx((2 * true[2] + true[5]) / 3, abs=0.02)   # straight line between 2 and 5


def test_end_to_end_pipeline_finds_a_built_in_tail_lag():
    # Same world as the equal-speed test, but tails trail the center: the full chain
    # (quotes -> spread rule -> moves -> weights -> estimators) must report gamma < 0.
    rng = np.random.default_rng(1)
    strikes = [(4.00 + 0.25 * i, s, 0.5, 0.15, 0.02) for i, s in enumerate([0.2, 0.6, 1.2, 1.8, 2.5, 3.2])]
    half = np.r_[0.0, 1 - np.exp(-0.5 * np.arange(1, 121))]
    half[50:] = 1.0
    panel, moves, st = world(n_rel=40, strikes=strikes)
    moves["dinf_60"] *= np.repeat(rng.uniform(0.5, 1.5, 40) * rng.choice([-1, 1], 40), len(strikes))

    est = {g: estimates(measure_simulated(simulate_panel(panel, moves, half, "a", np.random.default_rng(2), g), st),
                        horizons=(1,))
           for g in (0.0, 0.3)}
    assert abs(est[0.0]["gamma_1"]) < 0.03
    assert est[0.3]["gamma_1"] < -0.05                   # the lag shows up end to end


def test_version_q_quiet_day_keeps_value_and_late_quotes_update_later():
    from src.simulation import update_minutes
    strikes = [(4.00 + 0.25 * i, s, 0.5, 0.15, 0.02) for i, s in enumerate([0.2, 0.6, 1.2, 1.8, 2.5, 3.2])]
    panel, moves, st = world(n_rel=300, strikes=strikes)    # big enough that update counts are not noise
    quiet = simulate_panel(panel, moves, INSTANT, "q", np.random.default_rng(0), news=False)
    assert quiet.mid.between(0.47, 0.53).all()                       # value stays at m0 = 0.50
    # late quotes: far strikes' refresh minutes are rarer after news
    p = panel.merge(moves[["release_id", "ticker", "steps"]], on=["release_id", "ticker"])
    up = update_minutes(p, np.random.default_rng(1), news=True, quote_lag=0.3)
    rate = pd.Series(up).groupby(p.steps.to_numpy() > 2).mean()
    assert rate[True] < rate[False]
    eq = measure_simulated(simulate_panel(panel, moves, INSTANT, "q", np.random.default_rng(2)), st)
    lag = measure_simulated(simulate_panel(panel, moves, INSTANT, "q", np.random.default_rng(2), quote_lag=0.3), st)
    far = lambda mv: mv[mv.steps > 2].t_first.mean()
    assert far(lag) > far(eq)
