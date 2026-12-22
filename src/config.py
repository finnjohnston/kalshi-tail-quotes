"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
ALFRED_DATES_URL = "https://alfred.stlouisfed.org/release/downloaddates?rid={rid}&ff=txt"

# Sample period: first Kalshi Fed-rate event is FED-21JUL.
SAMPLE_START = "2021-06-01"

# Kalshi's Fed-rate threshold markets were listed under FED until 2025, then KXFED.
FED_SERIES = ["KXFED"]  # the KXFED events listing also returns the legacy FED-* events
