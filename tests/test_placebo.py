"""Checks on choosing quiet placebo days (offline, synthetic)."""
import pandas as pd

from src.placebo import choose, quiet_days


def test_quiet_days_exclude_news_thursdays_holidays_and_shutdown():
    q = quiet_days("2024-07-01", "2024-07-12", busy={"2024-07-02", "2024-07-05"})
    days = set(q.strftime("%Y-%m-%d"))
    assert "2024-07-02" not in days and "2024-07-05" not in days   # scheduled news
    assert "2024-07-04" not in days                                # holiday (and a Thursday)
    assert "2024-07-11" not in days                                # Thursday: jobless claims
    assert {"2024-07-01", "2024-07-03", "2024-07-08", "2024-07-09", "2024-07-10", "2024-07-12"} <= days
    assert len(quiet_days("2025-10-01", "2025-11-14", busy=set())) == 0  # 2025 shutdown


def test_choose_nearest_same_weekday_before_and_after():
    rel = pd.DataFrame({"release_id": ["CPI-2024-07-10"], "type": ["CPI"], "date": ["2024-07-10"]})
    q = quiet_days("2024-06-01", "2024-08-31", busy={"2024-07-03", "2024-07-10"})  # week before is busy
    days = choose(rel, q)
    assert days.date.tolist() == ["2024-06-26", "2024-07-17"]       # skips the busy Wednesday
    assert (days.weekday == "Wednesday").all() and (days.matched_release == "CPI-2024-07-10").all()
    assert days.release_id.tolist() == ["PL-CPI-2024-06-26", "PL-CPI-2024-07-17"]
    assert days.datetime_utc.str.endswith("12:30:00+00:00").all()  # 8:30 ET in summer


def test_no_quiet_day_within_three_weeks_gives_none():
    rel = pd.DataFrame({"release_id": ["NFP-2024-07-05"], "type": ["NFP"], "date": ["2024-07-05"]})
    q = quiet_days("2024-06-01", "2024-08-31", busy={"2024-06-28", "2024-06-21", "2024-06-14",
                                                      "2024-07-12", "2024-07-19", "2024-07-26"})
    assert choose(rel, q).empty
