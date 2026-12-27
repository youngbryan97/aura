"""Working with days, clocks and lengths of time.

A length has months, days and seconds apart, because a month is no fixed number of days. A day moved by months that lands on one the month
does not have stops at its last one.
"""
from __future__ import annotations

import calendar
import datetime as dt
from fractions import Fraction

__all__ = ["day_moved", "days_of_the_week_after", "months_between", "next_time", "shown_as_clock"]

DAY = 86_400


def day_moved(day: dt.date, months: int, days: int) -> dt.date:
    at = day.year * 12 + day.month - 1 + months
    year, month = divmod(at, 12)
    return dt.date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1])) + dt.timedelta(days=days)


def months_between(early: dt.date, late: dt.date) -> int:
    """Whole months from one day to a later one."""
    return (late.year - early.year) * 12 + late.month - early.month - (late.day < early.day)


def next_time(first: dt.date, months: int, days: int, today: dt.date) -> dt.date:
    """The first day after ``today`` that comes after ``first`` by the same length once, twice, or as often as it takes."""
    if months <= 0 and days <= 0:
        raise ValueError("it never comes round")
    if not months:
        times = max((today - first).days // days + 1, 0)
        return first + dt.timedelta(days=times * days)
    times = 0
    while (day := day_moved(first, months * times, days * times)) <= today:
        times += 1
    return day


def days_of_the_week_after(weekday: int, earliest: int, latest: int, seconds: int) -> set[int]:
    """The weekdays it can be so many ``seconds`` after a moment between two on one day, the ``latest`` not counted."""
    return {(weekday + at // DAY) % 7 for at in {earliest + seconds, *range((earliest + seconds) // DAY * DAY + DAY, latest + seconds, DAY)}}


def shown_as_clock(seconds: int | Fraction) -> tuple[int, int, int]:
    """Hours, minutes and seconds, where that comes out whole."""
    if Fraction(seconds).denominator != 1:
        raise ValueError("there is a part of a second over")
    minutes, second = divmod(int(seconds), 60)
    return *divmod(minutes, 60), second
