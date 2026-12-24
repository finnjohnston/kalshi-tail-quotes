"""Time to first update: how long each strike's quote sits untouched after the release.

For every (release, strike):
  t_first        first minute k >= 1 in which the bid or the ask differs from the minute
                 before (any change counts, including a market maker pulling a quote)
  event          1 if that happened by POST_MIN, else 0 (censored: we only know T > POST_MIN)
  t_first_clean  same, counting only changes in the clean mid (spread rule applied)
  event_clean
Censored strikes get t = POST_MIN. They are kept, never dropped: dropping them would remove
the slowest strikes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.bulk_pull import POST_MIN

KEYS = ["release_id", "ticker"]


def _first_k(flag: pd.Series, k: pd.Series) -> pd.Series:
    first = k.where(flag).groupby(level=KEYS).min()
    return first


def first_update(p: pd.DataFrame) -> pd.DataFrame:
    """p: moves.clean_mids output (all minutes). Returns one row per (release, strike)."""
    p = p.sort_values(KEYS + ["k"]).set_index(KEYS)
    g = p.groupby(level=KEYS, sort=False)
    quote_changed = (g["bid"].diff().abs() > 1e-9) | (g["ask"].diff().abs() > 1e-9)
    clean_changed = g["mid_clean"].diff().abs() > 1e-9
    post = p.k >= 1

    out = pd.DataFrame(index=p.index.unique())
    for name, flag in [("", quote_changed), ("_clean", clean_changed)]:
        first = _first_k(flag & post, p.k).reindex(out.index)
        out[f"event{name}"] = first.notna().astype(int)
        out[f"t_first{name}"] = first.fillna(POST_MIN).astype(int)
    return out.reset_index()
