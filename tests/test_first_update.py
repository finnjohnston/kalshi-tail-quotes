"""Checks on time to first update and censoring (offline, synthetic)."""
import pandas as pd

from src.first_update import first_update
from src.moves import clean_mids


def _path(quotes, ticker):
    rows, cur = [], None
    for k in range(-30, 121):
        updated = k in quotes
        if updated:
            cur = quotes[k]
        bid, ask = cur
        rows.append({"release_id": "CPI-X", "ticker": ticker, "k": k, "bid": bid, "ask": ask,
                     "mid": (bid + ask) / 2, "spread": ask - bid, "updated": updated,
                     "usable": not (bid <= 0 or ask >= 1) or ask - bid <= 0.05})
    return pd.DataFrame(rows)


def _run(*paths):
    return first_update(clean_mids(pd.concat(paths, ignore_index=True))).set_index("ticker")


def test_first_change_after_release():
    fu = _run(_path({-30: (0.44, 0.48), -10: (0.45, 0.49), 1: (0.50, 0.54)}, "C"),
              _path({-30: (0.00, 0.02), 7: (0.00, 0.01)}, "T"))
    assert (fu.loc["C", "t_first"], fu.loc["C", "event"]) == (1, 1)   # pre-release change ignored
    assert (fu.loc["T", "t_first"], fu.loc["T", "event"]) == (7, 1)   # deep tail: ask 2c -> 1c


def test_never_updated_is_censored_not_dropped():
    fu = _run(_path({-30: (0.00, 0.02)}, "T"))
    assert len(fu) == 1
    assert (fu.loc["T", "t_first"], fu.loc["T", "event"]) == (120, 0)


def test_candle_without_a_quote_change_is_not_an_update():
    fu = _run(_path({-30: (0.44, 0.48), 3: (0.44, 0.48), 9: (0.45, 0.49)}, "C"))
    assert fu.loc["C", "t_first"] == 9


def test_pulled_quote_counts_as_update_but_not_as_clean_change():
    fu = _run(_path({-30: (0.44, 0.48), 2: (0.30, 0.48), 4: (0.44, 0.48), 15: (0.50, 0.54)}, "C"))
    assert fu.loc["C", "t_first"] == 2         # market maker pulled the bid: a reaction
    assert fu.loc["C", "t_first_clean"] == 15  # the clean mid only changes at the real repricing
