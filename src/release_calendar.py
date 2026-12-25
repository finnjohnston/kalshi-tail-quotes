"""Release calendar: 8:30 a.m. ET news days with a major macro release.

An event is a morning on which at least one of six major releases came out at 8:30 ET:
CPI, the jobs report (NFP), PCE (personal income and outlays), PPI, retail sales, GDP. These
are the releases prior research finds move interest-rate expectations. Several can land on the
same morning; the market sees one burst of news, so each morning is one event. Its `type` is
the most important release that morning (order below) and `releases` lists all of them.

Source: ALFRED (St. Louis Fed) release-date archives, which record the date each release was
published (BLS's own site blocks scripted access). Times are converted to UTC with DST handled
by zoneinfo.

Output: data/processed/releases.csv
    release_id, type, releases, date, datetime_et, datetime_utc, weekday, period,
    contaminated, same_morning
"""
from __future__ import annotations

import re
from zoneinfo import ZoneInfo

import pandas as pd

from src import http
from src.config import ALFRED_DATES_URL, DATA_PROCESSED, DATA_RAW, SAMPLE_START, period_of

ET = ZoneInfo("America/New_York")

# ALFRED release ids of the six major releases, in order of importance (sets `type`).
EVENT_RELEASES = {"CPI": 10, "NFP": 50, "PCE": 54, "PPI": 46, "RETAIL": 9, "GDP": 53}
# Minor 8:30 releases that can share the morning. Recorded (contaminated, same_morning), not events.
CONTAMINATING_RELEASES = {"jobless_claims": 180, "import_prices": 188}

# ALFRED also logs publications that are not the headline monthly release. Excluded by hand,
# each with its reason; validate() flags any new same-month duplicates for review.
NOT_HEADLINE = {
    "CPI-2022-02-08": "annual seasonal-factor revision (headline Jan CPI was 2022-02-10)",
    "CPI-2023-02-10": "annual seasonal-factor revision (headline Jan CPI was 2023-02-14)",
    "CPI-2024-02-09": "annual seasonal-factor revision (headline Jan CPI was 2024-02-13)",
    "NFP-2024-01-10": "data revision/reload, not a jobs report (Dec 2023 report was 2024-01-05)",
    "NFP-2024-08-21": "preliminary benchmark revision, 10:00 ET, not a jobs report",
    "PPI-2022-02-11": "annual seasonal-factor revision (headline Jan PPI was 2022-02-15)",
    "PPI-2023-02-14": "annual seasonal-factor revision (headline Jan PPI was 2023-02-16)",
    "PPI-2024-02-14": "annual seasonal-factor revision (headline Jan PPI was 2024-02-16)",
    "RETAIL-2022-04-25": "annual retail trade revision, not the monthly report",
    "RETAIL-2023-04-24": "annual retail trade revision, not the monthly report",
    "RETAIL-2024-04-23": "annual retail trade revision, not the monthly report",
    "RETAIL-2025-04-25": "annual retail trade revision, not the monthly report",
}
# Same-month pairs checked and kept: both are headline reports (schedule catch-ups, or GDP's
# several estimates). Anything not listed here or above fails validate() until reviewed.
REVIEWED_PAIRS = {"PPI": {"2026-01"}, "PCE": {"2021-10", "2022-12", "2025-12", "2026-04"},
                  "RETAIL": {"2026-04", "2026-09"}, "GDP": "all"}

_DATE_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2})\s*$")


def fetch_release_dates(rid: int, use_cache: bool = True) -> list[str]:
    """Return every publication date (YYYY-MM-DD) of an ALFRED release."""
    cache = DATA_RAW / "alfred" / f"release_{rid}.txt"
    if use_cache and cache.exists():
        text = cache.read_text()
    else:
        text = http.get(ALFRED_DATES_URL.format(rid=rid)).text
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text)
    # Header lines also contain dates, but always followed by more columns; date rows stand alone.
    return sorted({m.group(1) for line in text.splitlines() if (m := _DATE_LINE.match(line))})


def build_calendar(start: str = SAMPLE_START, use_cache: bool = True) -> pd.DataFrame:
    minor: dict[str, list[str]] = {}
    for name, rid in CONTAMINATING_RELEASES.items():
        for d in fetch_release_dates(rid, use_cache):
            minor.setdefault(d, []).append(name)

    major: dict[str, list[str]] = {}
    for typ, rid in EVENT_RELEASES.items():          # dict order = importance order
        for d in fetch_release_dates(rid, use_cache):
            if d >= start and f"{typ}-{d}" not in NOT_HEADLINE:
                major.setdefault(d, []).append(typ)

    rows = []
    for d, types in major.items():
        et = pd.Timestamp(f"{d} 08:30").tz_localize(ET)
        same = sorted(minor.get(d, []))
        rows.append({
            "release_id": f"{types[0]}-{d}", "type": types[0], "releases": ";".join(types),
            "date": d, "datetime_et": et.isoformat(), "datetime_utc": et.tz_convert("UTC").isoformat(),
            "weekday": et.day_name(), "period": period_of(d),
            "contaminated": bool(same), "same_morning": ";".join(same),
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty means the calendar passes)."""
    problems = []
    if df["release_id"].duplicated().any() or df["date"].duplicated().any():
        problems.append("duplicate release_id or date")
    utc_times = pd.to_datetime(df["datetime_utc"]).dt.strftime("%H:%M")
    if not utc_times.isin(["12:30", "13:30"]).all():
        problems.append("a release time is not 12:30 or 13:30 UTC")
    if df["weekday"].isin(["Saturday", "Sunday"]).any():
        problems.append("a release falls on a weekend")
    long = df.assign(r=df.releases.str.split(";")).explode("r")
    for typ in EVENT_RELEASES:
        sub = long[long.r == typ]
        months = pd.to_datetime(sub["date"]).dt.to_period("M").astype(str)
        dup = sorted(set(months[months.duplicated(keep=False)]))
        ok = REVIEWED_PAIRS.get(typ, set())
        unreviewed = [] if ok == "all" else [m for m in dup if m not in ok]
        # CPI/NFP 2025 shutdown catch-ups are genuine double months.
        unreviewed = [m for m in unreviewed if not (typ in ("CPI", "NFP") and m.startswith("2025-1"))]
        if unreviewed:
            problems.append(f"{typ}: two releases in a month, not reviewed: {unreviewed}")
    return problems


def main() -> None:
    df = build_calendar()
    out = DATA_PROCESSED / "releases.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} news days, {(df.releases.str.contains(';')).sum()} with several releases)")
    print(df.groupby("type").agg(n=("date", "size"), first=("date", "min"), last=("date", "max")))
    print("by period:", df.period.value_counts().sort_index().to_dict())
    problems = validate(df)
    print("\nvalidation:", "OK" if not problems else problems)


if __name__ == "__main__":
    main()
