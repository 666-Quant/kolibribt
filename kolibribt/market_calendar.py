"""Rule-based US market holiday calendar helpers.

These helpers cover the regular full-day holiday schedule observed by US
equity and CME equity-index markets (New Year's Day, MLK Day, Washington's
Birthday, Good Friday, Memorial Day, Juneteenth, Independence Day, Labor Day,
Thanksgiving and Christmas) using standard weekend observation rules. They do
not model product-specific CME Globex session hours, early-close days or
intraday maintenance breaks; use exchange calendars for those details.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

__all__ = [
    "us_market_holidays",
    "is_us_market_holiday",
    "is_us_trading_day",
]


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian Easter algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the ``n``-th weekday (Monday=0) of a month (n >= 1)."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday before
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday after
        return d + timedelta(days=1)
    return d


def us_market_holidays(year: int) -> list[str]:
    """Return full-day US market holidays for ``year`` as sorted ISO dates.

    Uses NYSE-style holiday definitions with weekend observation: if a fixed
    holiday falls on Saturday it is observed the preceding Friday, and on
    Sunday the following Monday. Good Friday is the Friday before Easter
    Sunday. Juneteenth is included for 2022 and later.
    """
    y = int(year)
    if y < 1900 or y > 2200:
        raise ValueError("year must be between 1900 and 2200")
    days = {
        _observed(date(y, 1, 1)),           # New Year's Day
        _nth_weekday(y, 1, 0, 3),           # Martin Luther King Jr. Day
        _nth_weekday(y, 2, 0, 3),           # Washington's Birthday
        _easter_sunday(y) - timedelta(days=2),  # Good Friday
        _last_weekday(y, 5, 0),             # Memorial Day
        _observed(date(y, 7, 4)),           # Independence Day
        _nth_weekday(y, 9, 0, 1),           # Labor Day
        _nth_weekday(y, 11, 3, 4),          # Thanksgiving Day
        _observed(date(y, 12, 25)),         # Christmas Day
    }
    if y >= 2022:
        days.add(_observed(date(y, 6, 19)))  # Juneteenth
    # New Year's Day of year+1 observed on Dec 31 when Jan 1 is a Saturday.
    next_ny = date(y + 1, 1, 1)
    if next_ny.weekday() == 5:
        days.add(date(y, 12, 31))
    return sorted(d.isoformat() for d in days)


def is_us_market_holiday(day: Any) -> bool:
    """True when ``day`` (ISO string, date or datetime) is a US market holiday."""
    if isinstance(day, datetime):
        d = day.date()
    elif isinstance(day, date):
        d = day
    elif isinstance(day, str):
        try:
            d = date.fromisoformat(day[:10])
        except ValueError as exc:
            raise ValueError(f"invalid date: {day!r}") from exc
    elif hasattr(day, "date") and callable(day.date):
        d = day.date()
    else:
        raise TypeError("day must be an ISO string, date, datetime or pandas Timestamp")
    return d.isoformat() in us_market_holidays(d.year)


def is_us_trading_day(day: Any) -> bool:
    """True for Monday-Friday dates that are not full-day US market holidays."""
    if isinstance(day, datetime):
        d = day.date()
    elif isinstance(day, date):
        d = day
    elif isinstance(day, str):
        try:
            d = date.fromisoformat(day[:10])
        except ValueError as exc:
            raise ValueError(f"invalid date: {day!r}") from exc
    else:
        raise TypeError("day must be an ISO string, date or datetime")
    return d.weekday() < 5 and not is_us_market_holiday(d)
