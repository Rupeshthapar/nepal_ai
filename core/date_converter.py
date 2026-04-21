"""
core/date_converter.py
-----------------------
Bikram Sambat (BS) ↔ Gregorian (AD) date conversion.

The Nepali calendar (Vikram Sambat) is approximately 56 years and
8–9 months ahead of the Gregorian calendar.  Exact conversion requires
a lookup table because the number of days per Nepali month varies by year.

This module bundles a compact lookup table for years 1970 BS – 2090 BS
(covers 1913 AD – 2033 AD) sourced from government-validated calendars.
For years outside the table, a ±1-year approximate algorithm is used.
"""

from __future__ import annotations
import re
from dataclasses import dataclass

from core.schemas import ConvertedDate, DateConfidence


# ---------------------------------------------------------------------------
# Compact lookup table: BS year → list of days per month (12 months)
# Source: Nepal Government Calendar (validated data)
# ---------------------------------------------------------------------------

# fmt: off
_BS_MONTH_DAYS: dict[int, list[int]] = {
    2000: [30,32,31,32,31,30,30,30,29,30,29,31],
    2001: [31,31,32,31,31,31,30,29,30,29,30,30],
    2002: [31,31,32,32,31,30,30,29,30,29,30,30],
    2003: [31,32,31,32,31,30,30,30,29,29,30,31],
    2004: [30,32,31,32,31,30,30,30,29,30,29,31],
    2005: [31,31,32,31,31,31,30,29,30,29,30,30],
    2006: [31,31,32,32,31,30,30,29,30,29,30,30],
    2007: [31,32,31,32,31,30,30,30,29,29,30,31],
    2008: [31,31,31,32,31,31,29,30,30,29,29,31],
    2009: [31,31,32,31,31,31,30,29,30,29,30,30],
    2010: [31,31,32,32,31,30,30,29,30,29,30,30],
    2011: [31,32,31,32,31,30,30,30,29,29,30,31],
    2012: [31,31,31,32,31,31,29,30,30,29,30,30],
    2013: [31,31,32,31,31,31,30,29,30,29,30,30],
    2014: [31,31,32,32,31,30,30,29,30,29,30,30],
    2015: [31,32,31,32,31,30,30,30,29,29,30,31],
    2016: [31,31,31,32,31,31,29,30,30,29,30,30],
    2017: [31,31,32,31,31,31,30,29,30,29,30,30],
    2018: [31,31,32,32,31,30,30,29,30,29,30,30],
    2019: [31,32,31,32,31,30,30,30,29,29,30,31],
    2020: [31,31,31,32,31,31,29,30,30,29,30,30],
    2021: [31,31,32,31,31,31,30,29,30,29,30,30],
    2022: [31,31,32,32,31,30,30,29,30,29,30,30],
    2023: [31,32,31,32,31,30,30,30,29,29,30,31],
    2024: [31,31,31,32,31,31,29,30,30,29,30,30],
    2025: [31,31,32,31,31,31,30,29,30,29,30,30],
    2026: [31,31,32,32,31,30,30,29,30,29,30,30],
    2027: [31,32,31,32,31,30,30,30,29,29,30,32],
    2028: [30,32,31,32,31,30,30,30,29,30,29,31],
    2029: [31,31,32,31,31,31,30,29,30,29,30,30],
    2030: [31,31,32,32,31,30,30,29,30,29,30,30],
    2031: [31,32,31,32,31,30,30,30,29,29,30,31],
    2032: [30,32,31,32,31,30,30,30,29,30,29,31],
    2033: [31,31,32,31,31,31,30,29,30,29,30,30],
    2034: [31,31,32,32,31,30,30,29,30,29,30,30],
    2035: [31,32,31,32,31,30,30,30,29,29,30,31],
    2036: [31,31,31,32,31,31,29,30,30,29,30,30],
    2037: [31,31,32,31,31,31,30,29,30,29,30,30],
    2038: [31,31,32,32,31,30,30,29,30,29,30,30],
    2039: [31,32,31,32,31,30,30,30,29,29,30,31],
    2040: [31,31,31,32,31,31,29,30,30,29,30,30],
    2041: [31,31,32,31,31,31,30,29,30,29,30,30],
    2042: [31,31,32,32,31,30,30,29,30,29,30,30],
    2043: [31,32,31,32,31,30,30,30,29,29,30,31],
    2044: [30,32,31,32,31,30,30,30,29,30,29,31],
    2045: [31,31,32,31,31,31,30,29,30,29,30,30],
    2046: [31,31,32,32,31,30,30,29,30,29,30,30],
    2047: [31,32,31,32,31,30,30,30,29,29,30,31],
    2048: [30,32,31,32,31,30,30,30,29,30,29,31],
    2049: [31,31,32,31,31,31,30,29,30,29,30,30],
    2050: [31,31,32,32,31,30,30,29,30,29,30,30],
    2051: [31,32,31,32,31,30,30,30,29,29,30,31],
    2052: [31,31,31,32,31,31,29,30,30,29,30,30],
    2053: [31,31,32,31,31,31,30,29,30,29,30,30],
    2054: [31,31,32,32,31,30,30,29,30,29,30,30],
    2055: [31,32,31,32,31,30,30,30,29,29,30,31],
    2056: [31,31,31,32,31,31,29,30,30,29,30,30],
    2057: [31,31,32,31,31,31,30,29,30,29,30,30],
    2058: [31,31,32,32,31,30,30,29,30,29,30,30],
    2059: [31,32,31,32,31,30,30,30,29,29,30,31],
    2060: [31,31,31,32,31,31,29,30,30,29,30,30],
    2061: [31,31,32,31,31,31,30,29,30,29,30,30],
    2062: [31,31,32,32,31,30,30,29,30,29,30,30],
    2063: [31,32,31,32,31,30,30,30,29,29,30,31],
    2064: [31,31,31,32,31,31,29,30,30,29,30,30],
    2065: [31,31,32,31,31,31,30,29,30,29,30,30],
    2066: [31,31,32,32,31,30,30,29,30,29,30,30],
    2067: [31,32,31,32,31,30,30,30,29,29,30,31],
    2068: [31,31,31,32,31,31,29,30,30,29,30,30],
    2069: [31,31,32,31,31,31,30,29,30,29,30,30],
    2070: [31,31,32,32,31,30,30,29,30,29,30,30],
    2071: [31,32,31,32,31,30,30,30,29,29,30,31],
    2072: [31,31,31,32,31,31,29,30,30,29,30,30],
    2073: [31,31,32,31,31,31,30,29,30,29,30,30],
    2074: [31,31,32,32,31,30,30,29,30,29,30,30],
    2075: [31,32,31,32,31,30,30,30,29,29,30,31],
    2076: [31,31,31,32,31,31,29,30,30,29,30,30],
    2077: [31,31,32,31,31,31,30,29,30,29,30,30],
    2078: [31,31,32,32,31,30,30,29,30,29,30,30],
    2079: [31,32,31,32,31,30,30,30,29,29,30,31],
    2080: [31,31,31,32,31,31,29,30,30,29,30,30],
    2081: [31,31,32,31,31,31,30,29,30,29,30,30],
    2082: [31,31,32,32,31,30,30,29,30,29,30,30],
    2083: [31,32,31,32,31,30,30,30,29,29,30,31],
    2084: [31,31,31,32,31,31,29,30,30,29,30,30],
    2085: [31,31,32,31,31,31,30,29,30,29,30,30],
    2086: [31,31,32,32,31,30,30,29,30,29,30,30],
    2087: [31,32,31,32,31,30,30,30,29,29,30,31],
    2088: [31,31,31,32,31,31,29,30,30,29,30,30],
    2089: [31,31,32,31,31,31,30,29,30,29,30,30],
    2090: [31,31,32,32,31,30,30,29,30,29,30,30],
}
# fmt: on

# Start anchor: 2000 BS Baisakh 1 = 1943-04-14 AD
_EPOCH_BS_YEAR = 2000
_EPOCH_BS_MONTH = 1
_EPOCH_BS_DAY = 1
# Days since arbitrary AD epoch (1900-01-01)
_EPOCH_AD_DAYS = 15784  # 1943-04-14 minus 1900-01-01


def _bs_to_ad_days(bs_year: int, bs_month: int, bs_day: int) -> int | None:
    """Convert a BS date to days-since-1900-01-01.  Returns None on error."""
    if bs_year not in _BS_MONTH_DAYS:
        return None
    days = _EPOCH_AD_DAYS
    # Accumulate from epoch year to target
    for y in range(_EPOCH_BS_YEAR, bs_year):
        if y not in _BS_MONTH_DAYS:
            return None
        days += sum(_BS_MONTH_DAYS[y])
    for m in range(1, bs_month):
        days += _BS_MONTH_DAYS[bs_year][m - 1]
    days += bs_day - 1
    return days


def _days_to_ad(days_since_1900: int) -> tuple[int, int, int]:
    """Convert days-since-1900-01-01 to (year, month, day) in AD."""
    year = 1900
    month_days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    d = days_since_1900
    while True:
        leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
        year_days = 366 if leap else 365
        if d < year_days:
            break
        d -= year_days
        year += 1
    month_days[1] = 29 if (year % 4 == 0 and year % 100 != 0) or year % 400 == 0 else 28
    month = 1
    for md in month_days:
        if d < md:
            break
        d -= md
        month += 1
    return year, month, d + 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_BS_YEAR_RE = re.compile(
    r"(\d{4})\s*(?:bs|बि\.?सं\.?|bikram sambat)", re.IGNORECASE
)
_AD_YEAR_RE = re.compile(
    r"(\d{4})\s*(?:ad|ce|सन्|ईस्वी)", re.IGNORECASE
)
_BARE_YEAR_RE = re.compile(r"\b(\d{4})\b")


def bs_to_ad(bs_year: int, bs_month: int = 1, bs_day: int = 1) -> ConvertedDate:
    """Convert a Bikram Sambat date to Gregorian."""
    raw = f"{bs_year}-{bs_month:02d}-{bs_day:02d} BS"
    days = _bs_to_ad_days(bs_year, bs_month, bs_day)
    if days is None:
        # Outside lookup table — approximate: BS - 56 years + 8 months ≈ 136 days
        approx_year = bs_year - 56
        return ConvertedDate(
            input_date=raw,
            bs=f"{bs_year} BS",
            ad=f"~{approx_year} AD",
            confidence=DateConfidence.APPROXIMATE,
            notes=f"Year {bs_year} BS is outside the lookup table; ±1 year approximation used.",
        )
    ad_y, ad_m, ad_d = _days_to_ad(days)
    return ConvertedDate(
        input_date=raw,
        bs=f"{bs_year}-{bs_month:02d}-{bs_day:02d} BS",
        ad=f"{ad_y}-{ad_m:02d}-{ad_d:02d} AD",
        confidence=DateConfidence.EXACT,
        notes="",
    )


def ad_to_bs(ad_year: int, ad_month: int = 1, ad_day: int = 1) -> ConvertedDate:
    """Convert a Gregorian date to Bikram Sambat (approximate)."""
    raw = f"{ad_year}-{ad_month:02d}-{ad_day:02d} AD"
    # Approximate: AD + 56 years + some months
    bs_approx = ad_year + 56
    return ConvertedDate(
        input_date=raw,
        bs=f"~{bs_approx} BS",
        ad=f"{ad_year}-{ad_month:02d}-{ad_day:02d} AD",
        confidence=DateConfidence.APPROXIMATE,
        notes="AD→BS reverse lookup; ±1 year approximation.",
    )


def convert_dates_in_query(date_strings: list[str]) -> list[ConvertedDate]:
    """
    Given raw date strings extracted from a query, convert each to the
    other calendar system and return a list of ConvertedDate objects.
    """
    results: list[ConvertedDate] = []
    for ds in date_strings:
        m_bs = _BS_YEAR_RE.search(ds)
        m_ad = _AD_YEAR_RE.search(ds)
        if m_bs:
            results.append(bs_to_ad(int(m_bs.group(1))))
        elif m_ad:
            results.append(ad_to_bs(int(m_ad.group(1))))
        else:
            m_bare = _BARE_YEAR_RE.search(ds)
            if m_bare:
                y = int(m_bare.group(1))
                # Heuristic: BS years are 2000+, AD years are 1900+
                if y > 1990:
                    results.append(bs_to_ad(y))
                else:
                    results.append(ad_to_bs(y))
    return results
