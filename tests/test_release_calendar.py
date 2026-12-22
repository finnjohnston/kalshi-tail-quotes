"""Checks on the built release calendar (data/processed/releases.csv)."""
import pandas as pd
import pytest

from src.config import DATA_PROCESSED
from src.release_calendar import validate


@pytest.fixture(scope="module")
def releases():
    return pd.read_csv(DATA_PROCESSED / "releases.csv")


def test_passes_validation(releases):
    assert validate(releases) == []


def test_counts(releases):
    counts = releases["type"].value_counts()
    assert counts["CPI"] >= 60 and counts["NFP"] >= 60


@pytest.mark.parametrize("rid,utc", [
    ("CPI-2022-06-10", "2022-06-10T12:30:00+00:00"),  # May 2022 CPI, EDT
    ("NFP-2024-09-06", "2024-09-06T12:30:00+00:00"),  # the example release, EDT
    ("CPI-2025-12-18", "2025-12-18T13:30:00+00:00"),  # shutdown catch-up, EST
    ("NFP-2025-11-20", "2025-11-20T13:30:00+00:00"),  # delayed Sept report, EST
])
def test_known_releases(releases, rid, utc):
    assert releases.set_index("release_id").loc[rid, "datetime_utc"] == utc


def test_revisions_excluded(releases):
    ids = set(releases["release_id"])
    assert "CPI-2024-02-09" not in ids  # seasonal-factor revision
    assert "CPI-2024-02-13" in ids      # the real January CPI
