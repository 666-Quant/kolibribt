from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kolibribt as kbt  # noqa: E402


def test_us_market_holidays_rules():
    h2025 = kbt.us_market_holidays(2025)
    assert "2025-01-01" in h2025        # New Year's
    assert "2025-01-20" in h2025        # MLK
    assert "2025-02-17" in h2025        # Presidents
    assert "2025-04-18" in h2025        # Good Friday
    assert "2025-05-26" in h2025        # Memorial
    assert "2025-06-19" in h2025        # Juneteenth
    assert "2025-07-04" in h2025        # Independence
    assert "2025-09-01" in h2025        # Labor
    assert "2025-11-27" in h2025        # Thanksgiving
    assert "2025-12-25" in h2025        # Christmas
    assert h2025 == sorted(h2025)

    h2023 = kbt.us_market_holidays(2023)
    assert "2023-01-02" in h2023        # New Year's Day Sunday -> Monday
    assert "2023-04-07" in h2023        # Good Friday
    assert "2023-11-23" in h2023        # Thanksgiving

    # Jan 1, 2022 is Saturday -> observed Friday Dec 31, 2021 (2021 list).
    assert "2021-12-31" in kbt.us_market_holidays(2021)
    # Juneteenth starts in 2022; 2022-06-19 is Sunday -> observed Monday.
    assert "2021-06-18" not in kbt.us_market_holidays(2021)
    assert "2022-06-20" in kbt.us_market_holidays(2022)

    assert kbt.is_us_market_holiday("2025-12-25")
    assert kbt.is_us_market_holiday(date(2025, 7, 4))
    assert not kbt.is_us_market_holiday("2025-07-03")
    assert kbt.is_us_trading_day("2025-07-03")
    assert not kbt.is_us_trading_day("2025-07-04")
    assert not kbt.is_us_trading_day("2025-07-05")  # Saturday
    assert not kbt.is_us_trading_day("2025-07-06")  # Sunday
    with pytest.raises(ValueError):
        kbt.us_market_holidays(1800)
    with pytest.raises(ValueError):
        kbt.is_us_market_holiday("not-a-date")
    with pytest.raises(TypeError):
        kbt.is_us_trading_day(123)


def test_cme_product_half_day_schedule():
    eq = kbt.cme_holiday_schedule(2026, "equity_index")
    assert eq["2026-01-01"]["status"] == "closed"
    assert eq["2026-01-19"] == {"status": "early_halt", "close_ct": "12:00", "label": "Martin Luther King Jr. Day"}
    assert eq["2026-02-16"]["close_ct"] == "12:00"
    assert eq["2026-04-03"] == {"status": "short_session", "close_ct": "08:15", "label": "Good Friday"}
    assert eq["2026-05-25"]["close_ct"] == "12:00"
    assert eq["2026-06-19"]["close_ct"] == "12:00"
    assert eq["2026-07-03"]["close_ct"] == "12:00"  # Independence observed (Jul 4 Sat)
    assert eq["2026-09-07"]["close_ct"] == "12:00"
    assert eq["2026-11-26"]["close_ct"] == "12:00"
    assert eq["2026-11-27"] == {"status": "early_close", "close_ct": "12:15", "label": "Day after Thanksgiving"}
    assert eq["2026-12-24"]["close_ct"] == "12:15"
    assert eq["2026-12-25"]["status"] == "closed"
    assert "2026-12-31" not in eq  # normal close
    early = kbt.cme_early_closes(2026, "equity_index")
    assert early["2026-12-24"] == "12:15" and "2026-01-01" not in early
    assert kbt.cme_session_close_ct("2026-12-24", "equity_index") == "12:15"
    assert kbt.cme_session_close_ct("2026-12-25", "equity_index") == "closed"
    assert kbt.cme_session_close_ct("2026-12-31", "equity_index") is None

    # Product-group differences: energy early close differs from equity index.
    en = kbt.cme_holiday_schedule(2026, "energy")
    assert en["2026-12-24"]["close_ct"] == "12:45"
    assert en["2026-11-27"]["close_ct"] == "13:45"
    assert en["2026-04-03"]["status"] == "closed"
    gr = kbt.cme_holiday_schedule(2026, "grains")
    assert gr["2026-12-24"]["close_ct"] == "12:05"
    with pytest.raises(ValueError):
        kbt.cme_holiday_schedule(2026, "unknown_product")
    with pytest.raises(ValueError):
        kbt.cme_holiday_schedule(1800)
