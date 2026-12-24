"""Select the strikes that enter the test and label them central / middle / tail.

All inputs come from the pre-release window (k = -30..-5 minutes), so no label uses
information from after the release.

Per (release, meeting):
  1. Pre-window probability of each strike, p_s = mean mid (the price of "rate > s").
  2. Fix small inconsistencies with isotonic regression: p_s must be non-increasing in s.
  3. Difference matrix D turns the threshold ladder into outcome ("bucket") probabilities,
     which sum to 1. With strikes s_1 < ... < s_n spaced 25 bp:
         q = [1, p_1, ..., p_n, 0],   pi = D q,   pi_j = q_j - q_{j+1}
     bucket 0 is "rate <= s_1", bucket j is "rate = s_j + 25bp" (j = 1..n, the last one
     meaning "s_n + 25bp or higher").
  4. Implied mean E[r] = sum pi_j v_j and implied SD.

Per strike:
  * in-sample rule (main): the quote is usable (two-sided, or narrow one-sided such as
    bid 0 / ask 2c, never an empty 1c/99c book) for at least half of the pre-window; its
    meeting must keep at least MIN_STRIKES such strikes. No price limit, so deep tails stay.
  * in_sample_b (robustness): the earlier rule, two-sided for at least half of the
    pre-window and pre-window mid in [PRICE_LO, PRICE_HI], with the same meeting minimum.
  * distance from the center: d = (s + 12.5bp) - E[r]  (a threshold strike s is the boundary
    between outcomes s and s + 25bp). steps = |d| / 25bp. z = d / SD.
  * chart label: central if |d| < 25bp, tail if |d| >= 50bp, middle otherwise.

Outputs (data/processed/):
  strikes.parquet   one row per (release, strike), all strikes, with in_sample flag
  meetings.parquet  one row per (release, meeting): implied mean, SD, sample counts
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

from src.config import DATA_PROCESSED, placebo_flag, processed

PRE_WINDOW = (-30, -5)
MIN_USABLE = 0.5
PRICE_LO, PRICE_HI = 0.03, 0.97
MIN_STRIKES = 3
STEP = 0.25  # one Fed move, in percentage points
CENTRAL_MAX, TAIL_MIN = 1.0, 2.0  # in steps of 25bp


def difference_matrix(n: int) -> np.ndarray:
    """(n+1) x (n+2) matrix with pi = D @ [1, p_1..p_n, 0]."""
    D = np.zeros((n + 1, n + 2))
    idx = np.arange(n + 1)
    D[idx, idx] = 1.0
    D[idx, idx + 1] = -1.0
    return D


def bucket_values(strikes: np.ndarray) -> np.ndarray:
    """Representative rate for each bucket: s_1 for 'rate <= s_1', else s_j + 25bp."""
    return np.concatenate([[strikes[0]], strikes + STEP])


def implied_distribution(strikes: np.ndarray, probs: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """Isotonic-corrected threshold probabilities -> bucket probabilities, mean, SD."""
    order = np.argsort(strikes)
    s, p = strikes[order], np.clip(probs[order], 0.0, 1.0)
    w = None if weights is None else weights[order]
    p_iso = isotonic_regression(p, weights=w, increasing=False).x
    pi = difference_matrix(len(s)) @ np.concatenate([[1.0], p_iso, [0.0]])
    v = bucket_values(s)
    mean = float(pi @ v)
    sd = float(np.sqrt(max(pi @ (v - mean) ** 2, 0.0)))
    p_iso_orig = np.empty_like(p_iso)
    p_iso_orig[order] = p_iso
    return {"pi": pi, "values": v, "mean": mean, "sd": sd, "p_iso": p_iso_orig}


def pre_window_summary(panel: pd.DataFrame) -> pd.DataFrame:
    pre = panel[panel.k.between(*PRE_WINDOW)].copy()
    pre["two_sided"] = ~(pre.one_sided | pre.empty_book)
    keys = ["release_id", "ticker"]
    out = pre.groupby(keys).agg(
        type=("type", "first"), event_ticker=("event_ticker", "first"),
        meeting_rank=("meeting_rank", "first"), strike=("strike", "first"),
        two_sided_share=("two_sided", "mean"), usable_share=("usable", "mean"),
        pre_volume=("volume", "sum"), pre_updates=("updated", "sum"),
    )
    use = pre[pre.usable]
    # Price and precision from usable minutes only; strikes with none fall back to all
    # minutes and get a spread of 1 (almost no weight in the isotonic fit).
    out["pre_mid"] = use.groupby(keys)["mid"].mean()
    out["pre_mid"] = out["pre_mid"].fillna(pre.groupby(keys)["mid"].mean())
    out["pre_spread"] = use.groupby(keys)["spread"].mean()
    return out.reset_index()


def build(panel: pd.DataFrame, releases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = pre_window_summary(panel)
    st["pass_quotes"] = st.usable_share >= MIN_USABLE
    st["pass_price"] = st.pre_mid.between(PRICE_LO, PRICE_HI)
    st["pass_quotes_b"] = st.two_sided_share >= MIN_USABLE

    meet_rows, parts = [], []
    for (rid, ev), g in st.groupby(["release_id", "event_ticker"], sort=False):
        g = g.copy()
        spread = g.pre_spread.fillna(1.0).clip(lower=0.01).to_numpy()
        dist = implied_distribution(g.strike.to_numpy(), g.pre_mid.to_numpy(), weights=1.0 / spread**2)
        g["pre_mid_iso"] = dist["p_iso"]
        g["exp_rate"], g["sd_rate"] = dist["mean"], dist["sd"]
        d = g.strike + STEP / 2 - dist["mean"]
        g["dist_bp"] = d * 100
        g["steps"] = d.abs() / STEP
        g["z"] = d / dist["sd"] if dist["sd"] > 0 else np.nan
        g["above_center"] = d > 0
        g["is_most_traded"] = g.pre_volume.eq(g.pre_volume.max()) & (g.pre_volume.max() > 0)
        cand = g.pass_quotes
        g["in_sample"] = cand & (cand.sum() >= MIN_STRIKES)
        cand_b = g.pass_quotes_b & g.pass_price
        g["in_sample_b"] = cand_b & (cand_b.sum() >= MIN_STRIKES)
        parts.append(g)
        meet_rows.append({"release_id": rid, "event_ticker": ev, "meeting_rank": g.meeting_rank.iat[0],
                          "type": g.type.iat[0], "exp_rate": dist["mean"], "sd_rate": dist["sd"],
                          "n_strikes": len(g), "n_in_sample": int(g.in_sample.sum()),
                          "iso_max_adjust": float((g.pre_mid_iso - g.pre_mid).abs().max())})

    strikes = pd.concat(parts, ignore_index=True)
    strikes["label"] = np.select([strikes.steps < CENTRAL_MAX, strikes.steps >= TAIL_MIN],
                                 ["central", "tail"], "middle")
    contaminated = releases.set_index("release_id")["contaminated"]
    strikes["contaminated"] = strikes.release_id.map(contaminated).fillna(False).astype(bool)
    meetings = pd.DataFrame(meet_rows)
    meetings["contaminated"] = meetings.release_id.map(contaminated).fillna(False).astype(bool)
    return strikes, meetings


def realized_rates(markets: pd.DataFrame) -> pd.Series:
    """Upper bound actually set at each settled meeting, from the strikes' results."""
    out = {}
    for ev, g in markets[markets.result.isin(["yes", "no"])].groupby("event_ticker"):
        g = g.sort_values("strike")
        yes = g[g.result == "yes"]
        out[ev] = (yes.strike.max() + STEP) if len(yes) else g.strike.min()
    return pd.Series(out, name="realized_rate")


def main() -> None:
    placebo = placebo_flag()
    panel = pd.read_parquet(processed("panel.parquet", placebo))
    releases = pd.read_csv(DATA_PROCESSED / ("placebo_days.csv" if placebo else "releases.csv"))
    strikes, meetings = build(panel, releases)
    strikes.to_parquet(processed("strikes.parquet", placebo), index=False)
    meetings.to_parquet(processed("meetings.parquet", placebo), index=False)

    s = strikes[strikes.in_sample]
    print(f"wrote strikes.parquet ({len(strikes):,} rows, {len(s):,} in sample) and meetings.parquet ({len(meetings):,})")
    rel = s.drop_duplicates("release_id")
    print("releases in sample:", rel.type.value_counts().to_dict(),
          "| excluding same-morning:", rel[~rel.contaminated].type.value_counts().to_dict())
    print("in-sample strikes by label:", s.label.value_counts().to_dict())
    print("in-sample strikes by meeting rank:", s.meeting_rank.value_counts().sort_index().to_dict())
    b = strikes[strikes.in_sample_b]
    print(f"robustness sample (old rule): {len(b):,} strikes, by label {b.label.value_counts().to_dict()}")
    print(f"isotonic correction: median {meetings.iso_max_adjust.median()*100:.2f}c, "
          f"95th pct {meetings.iso_max_adjust.quantile(.95)*100:.2f}c (largest per meeting ladder)")

    # Sanity check: next-meeting implied mean vs. the rate the Fed actually set.
    real = realized_rates(pd.read_csv(DATA_PROCESSED / "markets.csv"))
    m1 = meetings[meetings.meeting_rank == 1].join(real, on="event_ticker").dropna(subset=["realized_rate"])
    err = (m1.exp_rate - m1.realized_rate) * 100
    print(f"next-meeting implied mean minus realized rate: median |error| {err.abs().median():.1f} bp, "
          f"share within 12.5bp {(err.abs() <= 12.5).mean():.0%} (n={len(m1)})")


if __name__ == "__main__":
    main()
