"""The days a text names by their date: "May 7, 2021", "7th of May 2021", "2021-05-07", "05/07/2021", "Christmas Eve 1937", "the last day of
February 2012", "the second Monday in May 2024".

A day that is kept every year is found by the date WordNet has beside its name, or by its definition where that is a rule ("fourth Thursday in
November in the United States"). A date in figures alone can be two days, and says so. A date that no calendar has is not a date.
"""
from __future__ import annotations

import calendar
import datetime as dt
import functools
import re
from dataclasses import dataclass

__all__ = ["MONTHS", "Named", "WEEKDAYS", "days_in", "ordinal"]

MONTHS = tuple("january february march april may june july august september october november december".split())
WEEKDAYS = tuple("monday tuesday wednesday thursday friday saturday sunday".split())
_ORDINALS = {word: at for at, word in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), 1)}
_MONTH = "|".join([*MONTHS, *(rf"{one[:3]}\b\.?" for one in MONTHS if one != "may"), r"sept\b\.?"])
_WEEKDAY = "|".join(WEEKDAYS)
_NTH = "|".join(_ORDINALS)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_SHORT_WEEKDAY = "|".join([*WEEKDAYS, *(rf"{one[:3]}\b\.?" for one in WEEKDAYS), r"tues\b\.?", r"thurs?\b\.?"])
_LED = rf"(?:(?P<weekday>{_SHORT_WEEKDAY}),?\s+(?:the\s+)?)?"
_WRITTEN = re.compile(
    rf"\b{_LED}(?:(?P<month>{_MONTH})\s+(?:the\s+)?(?P<day>{_DAY})(?:,?\s+(?:of\s+)?(?P<year>\d{{4}})\b)?|(?P<day2>{_DAY})(?:\s+of)?\s+(?P<month2>{_MONTH})(?:,?\s+(?P<year2>\d{{4}})\b)?"
    rf"|(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})\b|(?P<figures>\d{{1,2}}/\d{{1,2}}/\d{{4}})\b)", re.IGNORECASE)
_PLACED = re.compile(
    rf"\b(?:the\s+)?(?P<nth>{_NTH}|last|\d{{1,3}}(?:st|nd|rd|th))\s+(?P<of>day|{_WEEKDAY})\s+(?:of|in)\s+(?:the\s+)?(?:(?:month\s+of\s+)?(?P<month>{_MONTH}|(?:{_NTH})\s+month(?=\s+(?:of|in)\s+\d{{4}}\b))(?:,?\s+(?:of\s+|in\s+)?(?P<year>\d{{4}})\b)?"
    rf"|(?:year\s+)?(?P<whole>\d{{4}})\b)", re.IGNORECASE)
_KEPT = re.compile(r"\b(?:[A-Z][\w.]*(?:['’]s?)?\s+){0,3}(?:[A-Z][\w.]*(?:['’]s?)?)(?:\s+(?:day|eve)\b)?(?:,?\s+(?:of\s+|in\s+)?(?P<year>\d{4})\b)?")
_RULE = re.compile(rf"(?P<nth>{_NTH}|last) (?P<of>{_WEEKDAY}) in (?P<month>{'|'.join(MONTHS)})(?: in (?:the )?(?P<where>[a-z]+(?: [a-z]+)?))?", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Named:
    """A day named in a text and where. ``day`` is None for a day that needs a year, which ``in_year`` gives it, and ``other`` is the day it
    is where the figures are read the other way round."""

    span: tuple[int, int]
    month: int
    number: int
    year: int | None
    weekday: int | None = None
    other: dt.date | None = None
    rule: tuple[int, int, int] | None = None

    @property
    def day(self) -> dt.date | None:
        return None if self.year is None else self.in_year(self.year)

    def in_year(self, year: int) -> dt.date | None:
        if self.rule is not None:
            return _nth(*self.rule, year)
        try:
            found = dt.date(year, self.month, self.number)
        except ValueError:
            return None
        return found if self.weekday is None or found.weekday() == self.weekday else None


def ordinal(word: str) -> int | None:
    """What "third" or "21st" counts to."""
    figures = re.fullmatch(r"(\d{1,3})(?:st|nd|rd|th)", word, re.IGNORECASE)
    return int(figures[1]) if figures else _ORDINALS.get(word.lower())


def _month(said: str) -> int:
    first, _, then = said.lower().partition(" ")
    if then.strip() == "month":
        # "The third month of 1966".
        return _ORDINALS[first]
    return next(at for at, one in enumerate(MONTHS, 1) if one.startswith(said.lower().rstrip(".")[:3]))


def _nth(nth: int, weekday: int, month: int, year: int) -> dt.date | None:
    """The ``nth`` of a weekday in a month, or the last where ``nth`` is -1."""
    last = calendar.monthrange(year, month)[1]
    found = [dt.date(year, month, one) for one in range(1, last + 1) if dt.date(year, month, one).weekday() == weekday]
    return found[nth if nth < 0 else nth - 1] if -1 <= nth <= len(found) else None


@functools.lru_cache(maxsize=512)
def _kept_every_year(name: str, place: str = "") -> tuple[tuple[int, int], tuple[int, int, int] | None] | None:
    """The month and day of a day with a name, or the rule it is found by. None where WordNet has no one date for it. ``place`` is the
    word before the name, for a day that two countries keep on two days: "US Thanksgiving"."""
    from core.language.what_a_word_names import dates_beside, name_one_thing

    dates, told = dates_beside(name)
    found = {(_month(one.split()[0]), int(one.split()[1])) for one in dates if re.fullmatch(rf"(?:{_MONTH}) \d{{1,2}}", one, re.IGNORECASE)}
    if not found and (first := _PLACED.search(told)) is not None and first["month"] and first["of"].lower() == "day":
        found = {(_month(first["month"]), _ORDINALS.get(first["nth"].lower(), 0))}
    if not found and (before := re.match(r"the (?:day|evening|night) before ([A-Z][\w']*(?: [A-Z][\w']*)*)", told)) is not None and (
            next_day := _kept_every_year(before[1])) is not None and next_day[1] is None:
        eve = dt.date(2001, *next_day[0]) - dt.timedelta(days=1)
        found = {(eve.month, eve.day)}
    if len(found) == 1:
        return found.pop(), None
    rules = {(-1 if one["nth"].lower() == "last" else _ORDINALS[one["nth"].lower()], WEEKDAYS.index(one["of"].lower()), _month(one["month"]))
             for one in _RULE.finditer(told) if not place or not one["where"] or name_one_thing(place, one["where"].lower().replace(" ", "_"))}
    return ((0, 0), rules.pop()) if len(rules) == 1 else None


def days_in(text: str) -> list[Named]:
    """The days ``text`` names, in the order they stand. One named within another ("the last day of May 2021") is part of it."""
    found: list[Named] = []

    def free(span: tuple[int, int]) -> bool:
        return all(span[1] <= one.span[0] or one.span[1] <= span[0] for one in found)

    for one in _PLACED.finditer(text):
        nth = -1 if one["nth"].lower() == "last" else ordinal(one["nth"]) or 0
        year = int(one["year"] or one["whole"]) if one["year"] or one["whole"] else None
        month = _month(one["month"]) if one["month"] else 0
        if one["of"].lower() != "day":
            weekday = WEEKDAYS.index(one["of"].lower())
            if month and nth <= 5:
                found.append(Named(one.span(), month, 0, year, rule=(nth, weekday, month)))
            elif year is not None and -1 <= nth <= 52:
                ends = dt.date(year, 12, 31) if nth < 0 else dt.date(year, 1, 1)
                day = ends - dt.timedelta(days=(ends.weekday() - weekday) % 7) if nth < 0 else ends + dt.timedelta(days=(weekday - ends.weekday()) % 7 + 7 * (nth - 1))
                found.append(Named(one.span(), day.month, day.day, year))
        elif month and (nth > 0 or month != 2 or year is not None):
            found.append(Named(one.span(), month, nth if nth > 0 else calendar.monthrange(year or 2001, month)[1], year))
        elif year is not None:
            day = dt.date(year, 12, 31) if nth < 0 else dt.date(year, 1, 1) + dt.timedelta(days=nth - 1)
            found.append(Named(one.span(), day.month, day.day, year))
    for one in _WRITTEN.finditer(text):
        if not free(one.span()):
            continue
        weekday = next(at for at, name in enumerate(WEEKDAYS) if name.startswith(one["weekday"].lower()[:3])) if one["weekday"] else None
        if one["iso"]:
            year, month, number = map(int, one["iso"].split("-"))
            named = Named(one.span(), month, number, year, weekday)
        elif one["figures"]:
            first, second, year = map(int, one["figures"].split("/"))
            named = Named(one.span(), first, second, year, weekday)
            turned = Named(one.span(), second, first, year, weekday).day
            named = Named(one.span(), second, first, year, weekday) if named.day is None else Named(one.span(), first, second, year, weekday, turned if turned != named.day else None)
        else:
            if not (one["month"] or one["month2"])[0].isupper():
                continue  # "I may 3 times"
            number = int(re.sub(r"\D", "", one["day"] or one["day2"]))
            year_said = one["year"] or one["year2"]
            named = Named(one.span(), _month(one["month"] or one["month2"]), number, int(year_said) if year_said else None, weekday)
        if named.day is None and (named.year is not None or weekday is None and named.in_year(2000) is None):
            continue
        found.append(named)
    for one in _KEPT.finditer(text):
        # The longest name first: "New Year's Eve" is not "New Year's".
        words = re.split(r"\s+", one[0] if not one["year"] else text[one.start():one.start("year")].rstrip(" ,"))
        words = words[:-1] if words[-1].lower() in ("of", "in") else words
        for start in range(len(words)):
            name = " ".join(words[start:])
            kept = _kept_every_year(name) or (_kept_every_year(name, words[start - 1]) if start else None)
            begins = one.start() + text[one.start():one.end()].index(words[start])
            if kept is not None and free((begins, one.end())):
                (month, number), rule = kept
                found.append(Named((begins, one.end()), month or (rule or (0, 0, 0))[2], number, int(one["year"]) if one["year"] else None, rule=rule))
                break
    return sorted(found, key=lambda one: one.span)
