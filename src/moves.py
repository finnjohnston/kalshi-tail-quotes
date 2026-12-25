"""Measure how far each strike moved after the release, and by when.

For every (release, strike) in either sample (main or old-rule robustness):

  m0        starting level: mean usable mid over the pre-window k = -30..-5
  clean mid the mid that counts as a price: usable, and spread no wider than
            max(SPREAD_MULT x the strike's pre-window median spread, MIN_SPREAD_THRESHOLD).
            Minutes that fail carry the last clean mid forward, so a market maker pulling a
            bid (mid falls with no repricing) does not count as a move.
  d_k       move by horizon k: clean mid at minute k minus m0, k in HORIZONS
  dinf_X    eventual move: mean clean mid over an endpoint window minus m0
            dinf_60  = minutes +50..+59 (ends before the 9:30 ET stock-market open; main)
            dinf_30  = +25..+34,  dinf_120 = +110..+119 (endpoint checks)
  cr_k      completion ratio d_k / dinf_60 (NaN when dinf_60 == 0; moves under 1e-9 are set to 0)

Raw versions (usable mid, no spread rule) are kept for the robustness check.

main() also adds, from their own modules:
  time to first update (src/first_update.py): t_first, event, t_first_clean, event_clean
  precision weights (src/weights.py): var_d_k, var_dinf_X (spread noise + staleness)
and the pre-release liquidity controls from strikes.parquet (pre_spread, pre_updates, pre_volume).

Output: data/processed/moves.parquet, one row per (release, strike).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import period_of, placebo_flag, processed
from src.first_update import first_update
from src.strike_labels import PRE_WINDOW
from src.weights import add_variances, change_events, estimate_sigma2

HORIZONS = [1, 2, 5, 10, 30]
ENDPOINTS = {"60": (50, 59), "30": (25, 34), "120": (110, 119)}
SPREAD_MULT = 1.5
MIN_SPREAD_THRESHOLD = 0.02  # a 1c-spread strike may widen to 2c and still count

KEYS = ["release_id", "ticker"]


def clean_mids(panel: pd.DataFrame) -> pd.DataFrame:
    """Add pre_spread_med, threshold, mid_raw, mid_clean, spread_clean, last_change_k."""
    p = panel.sort_values(KEYS + ["k"]).copy()
    pre = p[p.k.between(*PRE_WINDOW) & p.usable]
    med = pre.groupby(KEYS)["spread"].median().rename("pre_spread_med")
    p = p.join(med, on=KEYS)
    p["threshold"] = np.maximum(SPREAD_MULT * p.pre_spread_med, MIN_SPREAD_THRESHOLD)

    g = p.groupby(KEYS, sort=False)
    p["mid_raw"] = p.mid.where(p.usable)
    p["mid_raw"] = g["mid_raw"].ffill()
    ok = p.usable & (p.spread <= p.threshold)
    p["mid_clean"] = p.mid.where(ok)
    p["spread_clean"] = p.spread.where(ok)
    p["mid_clean"] = g["mid_clean"].ffill()
    p["spread_clean"] = g["spread_clean"].ffill()
    p["last_change_k"] = p.k.where(p.updated)
    p["last_change_k"] = g["last_change_k"].ffill()
    return p


def measure(panel: pd.DataFrame, p: pd.DataFrame | None = None) -> pd.DataFrame:
    p = clean_mids(panel) if p is None else p
    g = p.groupby(KEYS)
    out = g.agg(type=("type", "first"), event_ticker=("event_ticker", "first"),
                meeting_rank=("meeting_rank", "first"), strike=("strike", "first"),
                pre_spread_med=("pre_spread_med", "first"))

    pre = p[p.k.between(*PRE_WINDOW) & p.usable]
    out["m0"] = pre.groupby(KEYS)["mid"].mean()
    out["m0_n"] = pre.groupby(KEYS).size()
    out["m0_n"] = out["m0_n"].fillna(0).astype(int)

    by_k = p.set_index(KEYS + ["k"])
    for k in HORIZONS:
        at = by_k.xs(k, level="k")
        out[f"mid_{k}"] = at["mid_clean"]
        out[f"d_{k}"] = at["mid_clean"] - out.m0
        out[f"d_raw_{k}"] = at["mid_raw"] - out.m0
        out[f"spread_{k}"] = at["spread_clean"]
        out[f"last_change_{k}"] = at["last_change_k"]

    for name, (a, b) in ENDPOINTS.items():
        w = p[p.k.between(a, b)].groupby(KEYS)
        out[f"end_{name}"] = w["mid_clean"].mean()
        out[f"dinf_{name}"] = out[f"end_{name}"] - out.m0
        out[f"dinf_raw_{name}"] = w["mid_raw"].mean() - out.m0
        out[f"end_spread_{name}"] = w["spread_clean"].mean()

    # Averages of identical prices can differ by ~1e-17; treat those as exactly zero.
    move_cols = [c for c in out.columns if c.startswith(("d_", "dinf_"))]
    out[move_cols] = out[move_cols].mask(out[move_cols].abs() < 1e-9, 0.0)
    for k in HORIZONS:
        out[f"cr_{k}"] = out[f"d_{k}"] / out.dinf_60.where(out.dinf_60 != 0)
    return out.reset_index()


def validate(moves: pd.DataFrame) -> list[str]:
    problems = []
    if moves.duplicated(KEYS).any():
        problems.append("duplicate (release, strike) rows")
    lhs = moves.dinf_60 - (moves.end_60 - moves.m0)
    if (lhs.abs() > 1e-8).any():
        problems.append("dinf_60 != end_60 - m0")
    if moves.m0.dropna().lt(0).any() or moves.m0.dropna().gt(1).any():
        problems.append("m0 outside [0, 1]")
    return problems


def main() -> None:
    placebo = placebo_flag()
    panel = pd.read_parquet(processed("panel.parquet", placebo))
    strikes = pd.read_parquet(processed("strikes.parquet", placebo))
    keep = strikes[strikes.in_sample | strikes.in_sample_b]
    panel = panel.merge(keep[KEYS], on=KEYS)
    p = clean_mids(panel)
    moves = measure(panel, p).merge(first_update(p), on=KEYS).merge(
        keep[KEYS + ["in_sample", "in_sample_b", "label", "steps", "dist_bp", "contaminated",
                     "pre_spread", "pre_updates", "pre_volume"]], on=KEYS)

    # Drift variance is pooled over main-sample strikes by price level (not by label), and
    # estimated separately per period (before 2024 / from 2024), so one half's weights never
    # use the other half's data and a time-split replication stays independent.
    moves["period"] = moves.release_id.map(period_of)
    keyed = keep[KEYS].assign(period=keep.release_id.map(period_of), main=keep.in_sample.to_numpy())
    parts, sigma2_by_period = [], {}
    for per, mv in moves.groupby("period"):
        main_keys = keyed.loc[keyed.main & (keyed.period == per), KEYS]
        sigma2_by_period[per] = estimate_sigma2(change_events(p.merge(main_keys, on=KEYS)))
        parts.append(add_variances(mv, p.merge(mv[KEYS], on=KEYS), sigma2_by_period[per], HORIZONS, ENDPOINTS))
    moves = pd.concat(parts, ignore_index=True)
    out = processed("moves.parquet", placebo)
    moves.to_parquet(out, index=False)

    # Overall counts only: no comparison of tail vs central speed before the pre-registration commit.
    main_s = moves[moves.in_sample]
    print(f"wrote {out}: {len(moves):,} strike-releases ({len(main_s):,} in the main sample)")
    print(f"m0 defined: {main_s.m0.notna().mean():.1%}; endpoint (+50..+59) defined: {main_s.end_60.notna().mean():.1%}")
    for name in ENDPOINTS:
        moved = (main_s[f"dinf_{name}"].abs() >= 0.02).mean()
        print(f"eventual move ({name} min) of 2c or more: {moved:.1%} of main-sample strikes")
    print("early-period drift variance per minute, as SD in cents:",
          {b: round(float(np.sqrt(v)) * 100, 2) for b, v in sigma2_by_period["early"].items()})
    print(f"quote changed within 120 min: {main_s.event.mean():.1%} (clean mid: {main_s.event_clean.mean():.1%}); "
          f"the rest are censored at 120")
    print("validation:", "OK" if not (pr := validate(moves)) else pr)


if __name__ == "__main__":
    main()
