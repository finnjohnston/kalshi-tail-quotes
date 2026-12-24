"""Precision weights for each measured price: spread noise plus staleness.

A mid's error has two parts:

    Var(mid) = spread^2 / 12  +  sigma2(p) * age

  spread^2 / 12   the true price is anywhere in [bid, ask] (uniform error)
  sigma2(p) * age a quote unchanged for `age` minutes since the release may have drifted from
                  the true price like a random walk, whose variance grows linearly with time.
                  age = k - max(last change, 0): a quote set before the release counts as
                  stale from the release onward.

sigma2(p) is the per-minute drift variance after releases, estimated from quotes that did
update (pooled over all strikes, by price level p = distance of the price from 0 or $1):

    for each post-release change in the clean mid, from level a (at minute k_a, or the
    release if the previous change came earlier) to level b at minute k_b:
        sigma2 = sum(dM^2) / sum(k_b - k_a)

Spread noise is not subtracted. Most changes are one tick, and consecutive quotes from the
same market makers have strongly correlated placement errors, so subtracting two independent
spread errors (spread^2/12 each) removed more than the noise actually present and drove
three of five price bins to zero. Without it sigma2 is slightly overstated, which only makes
stale quotes count for a little less. It is estimated from post-release data, so it is
never used for pre-release labels.

Columns added to moves (horizons k and endpoint windows):
    var_mid_k, var_m0, var_d_k = var_mid_k + var_m0, var_end_60 (and _30, _120),
    var_dinf_60 = var_end_60 + var_m0 (and _30, _120)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_BINS = [0.0, 0.02, 0.05, 0.10, 0.25, 0.51]  # distance of the price from 0 or $1
BIN_LABELS = ["<2c", "2-5c", "5-10c", "10-25c", "25-50c"]
SIGMA2_FLOOR = 1e-6  # (0.1c)^2 per minute
KEYS = ["release_id", "ticker"]


def price_bin(p: pd.Series) -> pd.Series:
    edge = np.minimum(p, 1 - p)
    return pd.cut(edge, PRICE_BINS, labels=BIN_LABELS, right=False)


def change_events(p: pd.DataFrame) -> pd.DataFrame:
    """Post-release changes in the clean mid, with the level and time they start from.

    p is the output of moves.clean_mids for minutes k >= 0.
    """
    p = p[p.k >= 0].sort_values(KEYS + ["k"])
    g = p.groupby(KEYS, sort=False)
    changed = g["mid_clean"].diff().abs() > 1e-9
    starts = p.k.eq(0) | changed  # the release minute is a starting point for every strike
    pts = p[starts | changed].copy()
    pts["prev_mid"] = pts.groupby(KEYS)["mid_clean"].shift()
    pts["prev_spread"] = pts.groupby(KEYS)["spread_clean"].shift()
    pts["prev_k"] = pts.groupby(KEYS)["k"].shift()
    ev = pts[pts.k > 0].dropna(subset=["prev_mid", "prev_spread", "spread_clean"])
    return pd.DataFrame({"dM": ev.mid_clean - ev.prev_mid, "gap": ev.k - ev.prev_k,
                         "noise": (ev.prev_spread**2 + ev.spread_clean**2) / 12,
                         "bin": price_bin(ev.prev_mid)})


def estimate_sigma2(events: pd.DataFrame) -> pd.Series:
    """Per-minute drift variance by price bin (floored); pooled value for empty bins."""
    def est(e: pd.DataFrame) -> float:
        if e.gap.sum() == 0:
            return np.nan
        return max(float((e.dM**2).sum() / e.gap.sum()), SIGMA2_FLOOR)

    pooled = est(events)
    by_bin = events.groupby("bin", observed=False)[["dM", "noise", "gap"]].apply(est)
    return by_bin.reindex(BIN_LABELS).fillna(pooled)


def add_variances(moves: pd.DataFrame, p: pd.DataFrame, sigma2: pd.Series,
                  horizons: list[int], endpoints: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Add var_* columns to moves. p is moves.clean_mids output (all minutes)."""
    out = moves.set_index(KEYS)
    out["var_m0"] = out.pre_spread_med**2 / 12

    q = p[p.k >= 1].copy()
    q["age"] = q.k - q.last_change_k.clip(lower=0).fillna(0)
    q["sig2"] = price_bin(q.mid_clean).map(sigma2).astype(float)
    q["var_mid"] = q.spread_clean**2 / 12 + q.sig2 * q.age
    by_k = q.set_index(KEYS + ["k"])["var_mid"]
    for k in horizons:
        out[f"var_mid_{k}"] = by_k.xs(k, level="k")
        out[f"var_d_{k}"] = out[f"var_mid_{k}"] + out.var_m0
    for name, (a, b) in endpoints.items():
        out[f"var_end_{name}"] = q[q.k.between(a, b)].groupby(KEYS)["var_mid"].mean()
        out[f"var_dinf_{name}"] = out[f"var_end_{name}"] + out.var_m0
    return out.reset_index()
