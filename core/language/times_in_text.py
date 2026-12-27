"""Everything a text says of time, found where it stands: days in any written form, clocks, lengths of time, weekdays and time zones.

Each comes with what it is and, for a day, how it was written, so that another day can be said the same way. A day that no calendar has, such
as the 30th of February, is found too, and is marked as one.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from dataclasses import dataclass

from core.language.days_in_text import MONTHS, WEEKDAYS

__all__ = ["Length", "Spoken", "times_in"]

_MONTH = "|".join(f"{name[:3]}(?:{name[3:]})?" if name[3:] else name for name in MONTHS) + "|Sept"
_UNITS = {"second": (0, 0, 1), "minute": (0, 0, 60), "hour": (0, 0, 3600), "day": (0, 1, 0), "week": (0, 7, 0), "month": (1, 0, 0), "year": (12, 0, 0)}
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_COUNT = rf"(?:\d+|{'|'.join(_WORDS)})"
_FOUND = re.compile(
    rf"(?P<zone>\b(?:[A-Z]{{2,4}}T|UTC|GMT)\s*,?\s*(?:which is\s+(?:UTC|GMT)\s*)?\(?(?P<east>[+-]\d{{2}}:?\d{{2}})\)?|\(?(?P<east2>[+-]\d{{4}})\s+(?:[A-Z]{{2,4}}T|UTC|GMT)\)?|\((?P<east3>[+-]\d{{4}})\))"
    rf"|(?P<ymd>\b\d{{4}}[-/](?:\d{{1,2}}|{_MONTH})[-/]\d{{1,2}}\b)"
    rf"|(?P<dmy>\b\d{{1,2}}[-/](?:\d{{1,2}}|{_MONTH})[-/]\d{{4}}\b)"
    rf"|(?P<month_first>\b(?:{_MONTH})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b)"
    rf"|(?P<day_first>\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})\.?,?\s+\d{{4}}\b)"
    rf"|(?P<month_only>\b(?:{_MONTH}),?\s+\d{{4}}\b)"
    rf"|(?P<clock>\b\d{{1,2}}(?::\d{{2}}){{1,2}}\b(?!:)\s*(?P<half>[AP]M\b|[AP]\.M\.?)?(?P<whole>\s*\(24\s?hr\))?|\b\d{{1,2}}\s*(?P<half2>[AP]M\b|[AP]\.M\.?))"
    rf"|(?P<length>\b{_COUNT}(?:\s+|-)(?:{'|'.join(_UNITS)})s?\b(?:(?:,\s*(?:and\s+)?|\s+and\s+){_COUNT}\s+(?:{'|'.join(_UNITS)})s?\b)*)"
    rf"|(?P<weekday>\b(?:{'|'.join(WEEKDAYS)})\b)", re.IGNORECASE)

#: Months, days and seconds, none of which can be turned into another by itself.
Length = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class Spoken:
    """One thing said of time. ``kind`` is "day", "clock", "length", "weekday" or "zone".

    A clock and a length of hours are in seconds, a zone in seconds east. ``day`` is None for one that no calendar has. ``like_it`` says
    another day the way this one is said, ``whole`` is whether it names a day and no less than a second of a clock."""

    kind: str
    span: tuple[int, int]
    day: dt.date | None = None
    seconds: int = 0
    length: Length = (0, 0, 0)
    weekday: int = 0
    whole: bool = True
    marked: bool = True
    like_it: Callable[[dt.date], str] | None = None


def _month(said: str) -> int:
    return int(said) if said.isdigit() else next(at for at, name in enumerate(MONTHS, 1) if name.startswith(said.lower()[:3]))


@dataclass(frozen=True, slots=True)
class _Habit:
    """What the days of one text show about how it writes them all: the day before the month in figures, months cut to three letters."""

    day_first: bool
    short: bool

    @classmethod
    def of(cls, text: str) -> _Habit:
        figures = re.findall(r"\b(\d{1,2})[-/](\d{1,2})[-/]\d{4}\b", text)
        months = {one.lower() for one in re.findall(rf"\b({_MONTH})\b", text, re.IGNORECASE)} - {"may"}
        return cls(any(int(first) > 12 for first, _ in figures) and all(int(second) <= 12 for _, second in figures), any(len(one) < 5 and one not in MONTHS for one in months))


def _name(said: str, habit: _Habit) -> Callable[[int], str]:
    """How a month is written: in full, by its first three letters, or in figures."""
    if said.isdigit():
        return lambda month: f"{month:02}"
    full = not habit.short if said.lower() == "may" else said.lower() in MONTHS
    return lambda month: (MONTHS[month - 1] if full else MONTHS[month - 1][:3]).capitalize()


def _dated(kind: str, said: str, span: tuple[int, int], habit: _Habit) -> Spoken:
    parts = [one for one in re.split(r"[-/,.\s]+", re.sub(r"(?<=\d)(?:st|nd|rd|th)\b|\bof\b", "", said)) if one]
    between = "/" if "/" in said else "-"
    if kind == "ymd":
        year, month, day = parts
        name = _name(month, habit)
        like = lambda one: f"{one.year}{between}{name(one.month)}{between}{one.day:02}"  # noqa: E731
    elif kind == "dmy":
        first, second, year = parts
        turned = not second.isdigit() or int(first) > 12 or habit.day_first
        day, month = (first, second) if turned else (second, first)
        if turned:
            name = _name(month, habit)
            like = lambda one: f"{one.day:02}{between}{name(one.month)}{between}{one.year}"  # noqa: E731
        else:
            like = lambda one: f"{one.month:02}{between}{one.day:02}{between}{one.year}"  # noqa: E731
    elif kind == "month_first":
        month, day, year = parts
        name = _name(month, habit)
        like = lambda one: f"{name(one.month)} {one.day:02}, {one.year}"  # noqa: E731
    elif kind == "day_first":
        day, month, year = parts
        name, comma = _name(month, habit), "," if "," in said else ""
        like = lambda one: f"{one.day:02} {name(one.month)}{comma} {one.year}"  # noqa: E731
    else:
        month, year, day = *parts, "1"
        name = _name(month, habit)
        like = lambda one: f"{name(one.month)} {one.year}"  # noqa: E731
    try:
        found = dt.date(int(year), _month(month), int(day))
    except ValueError:
        found = None
    return Spoken("day", span, day=found, whole=kind != "month_only", like_it=like)


def _of_clock(said: str, half: str | None, marked: bool, span: tuple[int, int]) -> Spoken | None:
    figures = [int(one) for one in re.findall(r"\d+", re.sub(r"\(24\s?hr\)", "", said))]
    hour, minute, second = (*figures, 0, 0)[:3]
    if minute > 59 or second > 59 or half and not 1 <= hour <= 12 or hour > 24:
        return None
    if half:
        hour = hour % 12 + (12 if half.lower().startswith("p") else 0)
    return Spoken("clock", span, seconds=hour * 3600 + minute * 60 + second, whole=len(figures) > 2, marked=marked or bool(half))


def times_in(text: str) -> list[Spoken]:
    """What ``text`` says of time, in the order it stands."""
    found: list[Spoken] = []
    habit = _Habit.of(text)
    for one in _FOUND.finditer(text):
        named = next(name for name in ("zone", "ymd", "dmy", "month_first", "day_first", "month_only", "clock", "length", "weekday") if one[name])
        if named == "zone":
            east = (one["east"] or one["east2"] or one["east3"]).replace(":", "")
            found.append(Spoken("zone", one.span(), seconds=(-1 if east[0] == "-" else 1) * (int(east[1:3]) * 3600 + int(east[3:]) * 60)))
        elif named == "clock":
            clock = _of_clock(one["clock"], one["half"] or one["half2"], bool(one["whole"]), one.span())
            if clock is not None:
                found.append(clock)
        elif named == "length":
            total = [0, 0, 0]
            for many, unit in re.findall(rf"({_COUNT})(?:\s+|-)({'|'.join(_UNITS)})s?\b", one["length"], re.IGNORECASE):
                count = _WORDS.get(many.lower()) or int(many)
                total = [held + count * each for held, each in zip(total, _UNITS[unit.lower()], strict=True)]
            found.append(Spoken("length", one.span(), length=(total[0], total[1], total[2])))
        elif named == "weekday":
            found.append(Spoken("weekday", one.span(), weekday=WEEKDAYS.index(one["weekday"].lower())))
        elif one[named][0].isdigit() or one[named][0].isupper():
            found.append(_dated(named, one[named], one.span(), habit))
    return found
