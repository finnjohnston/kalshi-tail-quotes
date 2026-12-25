"""Checks on the survival analysis, on fake data where the true answer is known."""
import numpy as np
import pandas as pd
import pytest

from src.survival import cox_vs_placebo, fit_cox, km_table, logrank, ph_split


def fake(n_rel=80, per_rel=12, base_rate=0.05, hr_steps=1.0, news_mult=1.0, seed=0, prefix="R"):
    """First-update times: exponential with hazard base_rate * news_mult * hr_steps**steps,
    rounded up to whole minutes, censored at 120."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_rel):
        for j in range(per_rel):
            steps = rng.uniform(0, 4)
            rate = base_rate * news_mult * hr_steps**steps
            t = int(np.ceil(rng.exponential(1 / rate)))
            rows.append({"release_id": f"{prefix}{e:02d}", "steps": steps, "meeting_rank": 1 + j % 3,
                         "t_first": min(t, 120), "event": int(t <= 120),
                         "t_first_clean": min(t, 120), "event_clean": int(t <= 120),
                         "pre_spread": rng.uniform(0.01, 0.1), "pre_updates": rng.integers(0, 20),
                         "pre_volume": rng.integers(0, 500),
                         "label": "tail" if steps >= 2 else "central"})
    return pd.DataFrame(rows)


def test_cox_recovers_true_hazard_ratio():
    r = fit_cox(fake(n_rel=300, hr_steps=0.7)).loc["steps"]
    assert r.hazard_ratio == pytest.approx(0.7, abs=3 * r.se)


def test_cox_no_effect_when_speed_is_equal():
    r = fit_cox(fake(n_rel=300, hr_steps=1.0)).loc["steps"]
    assert r.hazard_ratio == pytest.approx(1.0, abs=3 * r.se) and r.p_one_sided_below_1 > 0.01


def test_km_equals_plain_share_when_everyone_is_watched_120_minutes():
    df = fake(hr_steps=0.7)
    km = km_table(df, "label")
    for g in ["central", "tail"]:
        d = df[df.label == g]
        assert km.loc[10, g] == pytest.approx((d.t_first > 10).mean())
        assert km.loc[120, g] == pytest.approx(1 - d.event.mean())
    assert (km["tail"] >= km["central"]).all()              # tails wait longer


def test_logrank_detects_difference_only_when_there_is_one():
    assert logrank(fake(hr_steps=0.7), "label")["p"] < 0.001
    # with no difference, p < 0.05 should happen about 5% of the time, not more
    false_alarms = np.mean([logrank(fake(n_rel=30, hr_steps=1.0, seed=s), "label")["p"] < 0.05
                            for s in range(40)])
    assert false_alarms <= 0.15


def test_placebo_interaction_separates_news_reaction_from_rare_updating():
    # Tails update rarely on every day (hr 0.8 per step), but news speeds everyone up equally:
    # the plain Cox shows "slow tails", the interaction correctly shows no extra lag.
    news = fake(hr_steps=0.8, news_mult=3.0, seed=1)
    quiet = fake(hr_steps=0.8, news_mult=1.0, seed=2, prefix="P")
    assert fit_cox(news).loc["steps", "hazard_ratio"] < 0.9
    r = cox_vs_placebo(news, quiet).loc["steps_x_news"]
    assert r.hazard_ratio == pytest.approx(1.0, abs=0.08)
    # Now news speeds central strikes much more than tails: the interaction picks it up.
    lag = pd.concat([fake(hr_steps=0.8 * 0.7, news_mult=3.0, seed=3)])
    r2 = cox_vs_placebo(lag, quiet).loc["steps_x_news"]
    assert r2.hazard_ratio == pytest.approx(0.7, abs=0.07) and r2.p_one_sided_below_1 < 0.001


def test_ph_split_returns_both_windows():
    s = ph_split(fake(hr_steps=0.7))
    assert list(s.window) == ["1-10", "11-120"]
    assert (s.hazard_ratio < 1).all()


def test_stratified_cox_is_not_fooled_by_days_with_different_news_size():
    # Equal speed within each day, but big-news days (fast for everyone) happen to have only
    # central strikes: pooled Cox invents a tail lag, stratified Cox does not.
    rng = np.random.default_rng(4)
    parts = []
    for e in range(120):
        big = e % 2 == 0
        d = fake(n_rel=1, per_rel=12, base_rate=0.2 if big else 0.02, hr_steps=1.0, seed=e, prefix=f"D{e}-")
        d["steps"] = rng.uniform(0, 1.5, len(d)) if big else rng.uniform(1.5, 4, len(d))
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    assert fit_cox(df, stratified=False).loc["steps", "hazard_ratio"] < 0.7
    r = fit_cox(df).loc["steps"]
    assert r.hazard_ratio == pytest.approx(1.0, abs=3 * r.se)


def test_stratified_logrank_is_not_fooled_by_days_with_different_news_size():
    # Equal speed within each day; big-news days are mostly central, dull days mostly tail.
    rng = np.random.default_rng(7)
    parts = []
    for e in range(150):
        big = e % 2 == 0
        d = fake(n_rel=1, per_rel=12, base_rate=0.2 if big else 0.02, seed=100 + e, prefix=f"D{e}-")
        tail = rng.uniform(size=len(d)) < (0.2 if big else 0.8)
        d["label"] = np.where(tail, "tail", "central")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    assert logrank(df, "label", stratified=False)["p"] < 0.001
    assert logrank(df, "label")["p"] > 0.01


def test_days_without_any_update_do_not_break_standard_errors():
    df = fake(n_rel=60, hr_steps=0.8)
    quiet_day = df[df.release_id == "R00"].index
    df.loc[quiet_day, ["t_first", "event"]] = [120, 0]
    r = fit_cox(df)
    assert np.isfinite(r.se).all()
    news, quiet = fake(news_mult=3.0, seed=1), fake(seed=2, prefix="P")
    quiet.loc[quiet.release_id == "P00", ["t_first", "event"]] = [120, 0]
    assert np.isfinite(cox_vs_placebo(news, quiet).se).all()
