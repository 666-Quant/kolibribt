"""Rule-based US and CME market holiday calendar helpers.

``us_market_holidays`` covers regular full-day US equity-market holidays.
``cme_holiday_schedule`` adds the CME Globex product-group holiday pattern:
full closures, early halts (MLK/Presidents/Memorial/Juneteenth/Independence/
Labor/Thanksgiving), short Good Friday sessions and early closes (day after
Thanksgiving, Christmas Eve) with per-product-group close times in Central
Time. CME finalizes some holiday hours shortly before each date; this helper
encodes the published CME 2026 equity-index/rates pattern with configurable
group defaults and documents the assumption instead of pretending to be a live
exchange calendar feed.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

__all__ = [
    "us_market_holidays",
    "is_us_market_holiday",
    "is_us_trading_day",
    "cme_holiday_schedule",
    "cme_early_closes",
    "cme_session_close_ct",
    "CME_PRODUCT_GROUPS",
]

CME_PRODUCT_GROUPS = (
    "equity_index",
    "interest_rates",
    "energy",
    "metals",
    "fx",
    "grains",
    "livestock",
)

# Close times (America/Chicago) by product group for CME early-close days.
# Holiday early-halt times are the typical 12:00 CT equity/rates schedule;
# other product groups use their published early-close conventions where known.
_GROUP_TIMES = {
    "equity_index": {"halt": "12:00", "early": "12:15", "good_friday": "08:15"},
    "interest_rates": {"halt": "12:00", "early": "12:15", "good_friday": "10:15"},
    "energy": {"halt": "13:00", "christmas_eve": "12:45", "black_friday": "13:45"},
    "metals": {"halt": "13:00", "christmas_eve": "12:45", "black_friday": "13:45"},
    "fx": {"halt": "12:00", "christmas_eve": "12:45", "black_friday": "13:45"},
    "grains": {"halt": "12:05", "christmas_eve": "12:05", "black_friday": "12:05"},
    "livestock": {"halt": "12:05", "christmas_eve": "12:05", "black_friday": "12:05"},
}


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
    elif hasattr(day, "date") and callable(day.date):
        d = day.date()
    else:
        raise TypeError("day must be an ISO string, date or datetime")
    return d.weekday() < 5 and not is_us_market_holiday(d)


def _as_date(day: Any) -> date:
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    if isinstance(day, str):
        try:
            return date.fromisoformat(day[:10])
        except ValueError as exc:
            raise ValueError(f"invalid date: {day!r}") from exc
    if hasattr(day, "date") and callable(day.date):
        return day.date()
    raise TypeError("day must be an ISO string, date or datetime")


def cme_holiday_schedule(year: int, product_group: str = "equity_index") -> dict[str, dict[str, Any]]:
    """Return CME Globex holiday/early-close schedule for ``year`` and group.

    Returns ``{iso_date: {"status": "closed"|"early_close"|"early_halt"|
    "short_session", "close_ct": "HH:MM"|None, "label": str}}``. Dates follow
    the US holiday observation rules (fixed holiday Saturday -> Friday, Sunday
    -> Monday); Good Friday and the day-after-Thanksgiving/Christmas-Eve early
    closes follow the CME published pattern. ``product_group`` must be one of
    :data:`CME_PRODUCT_GROUPS`.
    """
    y = int(year)
    if y < 1900 or y > 2200:
        raise ValueError("year must be between 1900 and 2200")
    group = str(product_group).strip().lower()
    if group not in CME_PRODUCT_GROUPS:
        raise ValueError(f"unknown CME product group {product_group!r}")
    times = _GROUP_TIMES[group]
    rows: dict[str, dict[str, Any]] = {}

    def add(d: date, status: str, close_ct: str | None, label: str) -> None:
        if d.year != y:
            return
        rows[d.isoformat()] = {"status": status, "close_ct": close_ct, "label": label}

    add(_observed(date(y, 1, 1)), "closed", None, "New Year's Day")
    add(_nth_weekday(y, 1, 0, 3), "early_halt", times.get("halt", "12:00"), "Martin Luther King Jr. Day")
    add(_nth_weekday(y, 2, 0, 3), "early_halt", times.get("halt", "12:00"), "Presidents' Day")
    good_friday = _easter_sunday(y) - timedelta(days=2)
    if group in ("energy", "metals", "grains", "livestock"):
        add(good_friday, "closed", None, "Good Friday")
    else:
        add(good_friday, "short_session", times.get("good_friday", "08:15"), "Good Friday")
    add(_last_weekday(y, 5, 0), "early_halt", times.get("halt", "12:00"), "Memorial Day")
    if y >= 2022:
        add(_observed(date(y, 6, 19)), "early_halt", times.get("halt", "12:00"), "Juneteenth")
    add(_observed(date(y, 7, 4)), "early_halt", times.get("halt", "12:00"), "Independence Day")
    add(_nth_weekday(y, 9, 0, 1), "early_halt", times.get("halt", "12:00"), "Labor Day")
    thanksgiving = _nth_weekday(y, 11, 3, 4)
    add(thanksgiving, "early_halt", times.get("halt", "12:00"), "Thanksgiving Day")
    black_friday = thanksgiving + timedelta(days=1)
    add(black_friday, "early_close", times.get("black_friday", times.get("early", "12:15")), "Day after Thanksgiving")
    christmas_eve = date(y, 12, 24)
    if christmas_eve.weekday() < 5:
        add(christmas_eve, "early_close", times.get("christmas_eve", times.get("early", "12:15")), "Christmas Eve")
    add(_observed(date(y, 12, 25)), "closed", None, "Christmas Day")
    return dict(sorted(rows.items()))


def cme_early_closes(year: int, product_group: str = "equity_index") -> dict[str, str]:
    """Map ISO dates of CME early-close/short-session days to close time (CT)."""
    sched = cme_holiday_schedule(year, product_group)
    return {
        day: str(info["close_ct"])
        for day, info in sched.items()
        if info.get("close_ct") is not None and info.get("status") in ("early_close", "short_session", "early_halt")
    }


def cme_session_close_ct(day: Any, product_group: str = "equity_index") -> str | None:
    """Return ``"closed"``, an early close ``"HH:MM"`` (CT), or None on normal days."""
    d = _as_date(day)
    sched = cme_holiday_schedule(d.year, product_group)
    info = sched.get(d.isoformat())
    if info is None:
        return None
    if info.get("status") == "closed":
        return "closed"
    return info.get("close_ct")
