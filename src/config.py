"""Project-wide paths and constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
# PM_PROCESSED / PM_RESULTS redirect processed data and results (used to check the main test
# end to end on fake data without touching the real files).
DATA_PROCESSED = Path(os.environ.get("PM_PROCESSED", ROOT / "data" / "processed"))
RESULTS = Path(os.environ.get("PM_RESULTS", ROOT / "results"))

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ALFRED_DATES_URL = "https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt"

# Sample period: first Kalshi Fed-rate event is FED-21JUL.
SAMPLE_START = "2021-06-01"

# Kalshi's Fed-rate threshold markets were listed under FED until 2025, then KXFED.
FED_SERIES = ["KXFED"]  # the KXFED events listing also returns the legacy FED-* events


# Split for estimating drift variance (and a possible time-split replication): the 2022-23
# hiking cycle and everything before it vs 2024 onward.
PERIOD_SPLIT = "2024-01-01"


def period_of(date_or_id: str) -> str:
    """'early' or 'late' from a date or an id ending in YYYY-MM-DD (release or placebo id)."""
    return "early" if str(date_or_id)[-10:] < PERIOD_SPLIT else "late"


def processed(name: str, placebo: bool = False) -> Path:
    """Path of a processed file; placebo runs use the same names with a placebo_ prefix."""
    return DATA_PROCESSED / (f"placebo_{name}" if placebo else name)


def placebo_flag() -> bool:
    """True when a module is run with --placebo."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo", action="store_true", help="run on the placebo (quiet) days")
    return ap.parse_known_args()[0].placebo
