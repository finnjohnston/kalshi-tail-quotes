"""Quiet days for the placebo: 8:30 ET windows with no scheduled news.

For each real release, pick the nearest day with the same weekday before it and after it
(within MAX_GAP_DAYS) that has no 8:30 ET release of any tracked kind and is not a federal
holiday. Matching the weekday and staying close in time keeps the same Fed meetings and
similar market conditions, so the only intended difference is the absence of news.

Excluded release types (ALFRED ids): the six major releases and the minor ones in
release_calendar, plus other 8:30 reports: housing starts (27), trade balance (51), durable
goods / factory orders (95), employment cost index (11), productivity (47), Empire State
survey (321), Philadelphia Fed survey (351). Thursdays always carry jobless claims, so they
are never quiet. The Oct 1 - Nov 14, 2025 government shutdown (official releases suspended,
including claims) is excluded as an abnormal market environment, not a quiet one.

Output: data/processed/placebo_days.csv with the columns of releases.csv
(release_id = PL-<date>, type = the matched news day's type; a quiet day near several news
days appears once) plus matched_release.
Run the usual pipeline on it with --placebo:
    python -m src.placebo
    python -m src.bulk_pull --placebo
    python -m src.clean --placebo
    python -m src.strike_labels --placebo
    python -m src.moves --placebo
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.config import DATA_PROCESSED
from src.release_calendar import CONTAMINATING_RELEASES, ET, EVENT_RELEASES, fetch_release_dates

OTHER_830_RELEASES = {"housing_starts": 27, "trade_balance": 51, "durable_goods": 95,
                      "employment_cost_index": 11, "productivity": 47,
                      "empire_state": 321, "philly_fed": 351}
MAX_GAP_DAYS = 21
SHUTDOWN = ("2025-10-01", "2025-11-14")


def news_days() -> set[str]:
    days: set[str] = set()
    for rid in [*EVENT_RELEASES.values(), *CONTAMINATING_RELEASES.values(), *OTHER_830_RELEASES.values()]:
        days.update(fetch_release_dates(rid))
    return days


def quiet_days(start: str, end: str, busy: set[str]) -> pd.DatetimeIndex:
    days = pd.bdate_range(start, end)
    holidays = USFederalHolidayCalendar().holidays(start, end)
    days = days[~days.isin(holidays) & (days.day_name() != "Thursday")]
    days = days[~((days >= SHUTDOWN[0]) & (days <= SHUTDOWN[1]))]
    return days[~days.strftime("%Y-%m-%d").isin(busy)]


def choose(releases: pd.DataFrame, quiet: pd.DatetimeIndex, max_gap: int = MAX_GAP_DAYS) -> pd.DataFrame:
    """Nearest same-weekday quiet day before and after each release."""
    quiet_set = set(quiet)
    rows = []
    for rel in releases.itertuples(index=False):
        d0 = pd.Timestamp(rel.date)
        for direction in (-1, 1):
            for weeks in range(1, max_gap // 7 + 1):
                d = d0 + pd.Timedelta(days=7 * weeks * direction)
                if d in quiet_set:
                    et = pd.Timestamp(f"{d:%Y-%m-%d} 08:30").tz_localize(ET)
                    rows.append({"release_id": f"PL-{d:%Y-%m-%d}", "type": rel.type,
                                 "date": f"{d:%Y-%m-%d}", "datetime_et": et.isoformat(),
                                 "datetime_utc": et.tz_convert("UTC").isoformat(),
                                 "weekday": et.day_name(), "contaminated": False, "same_morning": "",
                                 "matched_release": rel.release_id})
                    break
    cols = ["release_id", "type", "date", "datetime_et", "datetime_utc", "weekday", "contaminated",
            "same_morning", "matched_release"]
    # A quiet day near two news days is kept once (matched to the first).
    out = pd.DataFrame(rows, columns=cols)
    return out.drop_duplicates("release_id").sort_values("date").reset_index(drop=True)


def main() -> None:
    releases = pd.read_csv(DATA_PROCESSED / "releases.csv")
    end = (pd.Timestamp(releases.date.max()) + pd.Timedelta(days=MAX_GAP_DAYS)).strftime("%Y-%m-%d")
    quiet = quiet_days(releases.date.min(), end, news_days())
    days = choose(releases, quiet)
    # Never later than the last real release window we could download.
    days = days[days.date <= releases.date.max()]
    out = DATA_PROCESSED / "placebo_days.csv"
    days.to_csv(out, index=False)
    print(f"wrote {out}: {len(days)} placebo days for {days.matched_release.nunique()} of {len(releases)} releases")
    print(days.groupby("type").size().to_dict(), "| weekdays:", days.weekday.value_counts().to_dict())


if __name__ == "__main__":
    main()
