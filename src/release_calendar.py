"""CPI and jobs-report (NFP) release calendar.

Source: ALFRED (St. Louis Fed) release-date archives, which record the date each BLS
release was published (BLS's own site blocks scripted access). All of these releases
come out at 8:30 a.m. Eastern; we convert to UTC with DST handled by zoneinfo.

Output: data/processed/releases.csv
    release_id, type, date, datetime_et, datetime_utc, weekday, contaminated, same_morning
"""
from __future__ import annotations

import re
from zoneinfo import ZoneInfo

import pandas as pd

from src import http
from src.config import ALFRED_DATES_URL, DATA_PROCESSED, DATA_RAW, SAMPLE_START

ET = ZoneInfo("America/New_York")

# ALFRED release ids.
EVENT_RELEASES = {"CPI": 10, "NFP": 50}
# Other 8:30 ET releases that can land on the same morning and move rate expectations.
CONTAMINATING_RELEASES = {
    "retail_sales": 9,
    "ppi": 46,
    "gdp": 53,
    "pce": 54,
    "jobless_claims": 180,
    "import_prices": 188,
}

# ALFRED also logs publications that are not the headline monthly release. Excluded by hand,
# each with its reason; validate() flags any new same-month duplicates for review.
NOT_HEADLINE = {
    "CPI-2022-02-08": "annual seasonal-factor revision (headline Jan CPI was 2022-02-10)",
    "CPI-2023-02-10": "annual seasonal-factor revision (headline Jan CPI was 2023-02-14)",
    "CPI-2024-02-09": "annual seasonal-factor revision (headline Jan CPI was 2024-02-13)",
    "NFP-2024-01-10": "data revision/reload, not a jobs report (Dec 2023 report was 2024-01-05)",
    "NFP-2024-08-21": "preliminary benchmark revision, 10:00 ET, not a jobs report",
}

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
    other: dict[str, list[str]] = {}
    for name, rid in CONTAMINATING_RELEASES.items():
        for d in fetch_release_dates(rid, use_cache):
            other.setdefault(d, []).append(name)

    rows = []
    for typ, rid in EVENT_RELEASES.items():
        for d in fetch_release_dates(rid, use_cache):
            if d < start or f"{typ}-{d}" in NOT_HEADLINE:
                continue
            et = pd.Timestamp(f"{d} 08:30").tz_localize(ET)
            same = sorted(other.get(d, []))
            rows.append(
                {
                    "release_id": f"{typ}-{d}",
                    "type": typ,
                    "date": d,
                    "datetime_et": et.isoformat(),
                    "datetime_utc": et.tz_convert("UTC").isoformat(),
                    "weekday": et.day_name(),
                    "contaminated": bool(same),
                    "same_morning": ";".join(same),
                }
            )
    df = pd.DataFrame(rows).sort_values(["date", "type"]).reset_index(drop=True)
    return df


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty means the calendar passes)."""
    problems = []
    if df["release_id"].duplicated().any():
        problems.append("duplicate release_id")
    utc_times = pd.to_datetime(df["datetime_utc"]).dt.strftime("%H:%M")
    if not utc_times.isin(["12:30", "13:30"]).all():
        problems.append("a release time is not 12:30 or 13:30 UTC")
    if df["weekday"].isin(["Saturday", "Sunday"]).any():
        problems.append("a release falls on a weekend")
    for typ in EVENT_RELEASES:
        sub = df[df["type"] == typ]
        months = pd.to_datetime(sub["date"]).dt.to_period("M")
        if months.duplicated().any():
            # Allowed only where BLS genuinely published twice in a month (2025 shutdown catch-up).
            dup = sub[months.duplicated(keep=False)]["date"].tolist()
            problems.append(f"{typ}: two releases in one month: {dup} (check by hand)")
    return problems


def main() -> None:
    df = build_calendar()
    out = DATA_PROCESSED / "releases.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} rows)")
    print(df.groupby("type").agg(n=("date", "size"), first=("date", "min"), last=("date", "max"),
                                 contaminated=("contaminated", "sum")))
    nfp_not_fri = df[(df["type"] == "NFP") & (df["weekday"] != "Friday")]
    if len(nfp_not_fri):
        print("\nNFP releases not on a Friday (expected around holidays/shutdowns):")
        print(nfp_not_fri[["date", "weekday"]].to_string(index=False))
    problems = validate(df)
    print("\nvalidation:", "OK" if not problems else problems)


if __name__ == "__main__":
    main()
