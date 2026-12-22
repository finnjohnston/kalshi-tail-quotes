"""Checks on the built market map (data/processed/markets.csv)."""
import pandas as pd
import pytest

from src.config import DATA_PROCESSED
from src.market_map import validate


@pytest.fixture(scope="module")
def markets():
    return pd.read_csv(DATA_PROCESSED / "markets.csv")


def test_passes_validation(markets):
    assert validate(markets, markets["event_ticker"].nunique()) == []


def test_coverage(markets):
    assert markets["event_ticker"].nunique() >= 50
    sep24 = markets[markets["event_ticker"] == "FED-24SEP"]
    assert set(sep24["strike"]) >= {4.5, 4.75, 5.0, 5.25}
    assert (sep24["source"] == "historical").all()


def test_legacy_strikes_parsed_from_ticker(markets):
    old = markets[markets["event_ticker"] == "FED-22DEC"]
    assert len(old) > 0 and old["strike"].notna().all()
