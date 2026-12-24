"""The ways a day is named, read from the words of a sentence: "two weeks after the last day of May 2021", "the day before yesterday".

Each is a day to start from and how far to go from it. What a text has said of its days so far is kept beside the reading, since "then" and
"the next day" go from there. ``which_day_it_comes_to`` reads the sentences these stand in.
"""
from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from core.language.days_in_text import Named

Day = Callable[[dt.date], dt.date]
NEAR_DAYS = {"today": 0, "now": 0, "tonight": 0, "tomorrow": 1, "yesterday": -1}
_HOURS = 24
#: How many days or months one of each is.
DAYS_AND_MONTHS = {"day": (1, 0), "week": (7, 0), "fortnight": (14, 0), "month": (0, 1), "year": (0, 12), "decade": (0, 120), "century": (0, 1200)}
THE_DAY = frozenset({"date", "day", "weekday"})


class NotFollowedError(Exception):
    """Something the reading does not follow."""


@dataclass(slots=True)
class OnTheCalendar:
    """What a text says of its days. ``then`` is the day last spoken of, and ``today`` is the day it says it is."""

    named: list[Named]
    today: dt.date | None = None
    then: dt.date | None = None
    clock: dt.date | None = None
    #: Only the day of the week is known: "If today is Monday".
    weekday_only: bool = False
    #: A month had no such day, and its last one was taken.
    shortened: bool = False
    #: What somebody in the text thinks today is, in its own words, by who they are.
    thought: dict[str, list[str]] = field(default_factory=dict)
    #: A sentence about when something else is was passed over, so "then" and "later" could be said of it.
    aside: bool = False
    answers: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    how: str = ""

    def now(self) -> dt.date:
        if self.today is not None:
            return self.today
        if self.clock is None or self.thought:
            raise NotFollowedError("no day is given")
        return self.clock

    def going(self, day: Day, days: int, months: int) -> Day:
        """The day so many months and then so many days from ``day``. Where that month is shorter, its last day is taken."""
        from core.reasoning.mechanisms import add_to_date

        def moved(today: dt.date) -> dt.date:
            begins = day(today)
            if months and self.weekday_only:
                raise NotFollowedError("months are not all as long")
            try:
                there = add_to_date(begins, months=months) if months else begins
                self.shortened |= there.day != begins.day
                return there + dt.timedelta(days=days)
            except (OverflowError, ValueError) as exc:
                raise NotFollowedError("off the calendar") from exc
        return moved


def count_in_words(word: str) -> int | None:
    from core.voice.duplex.spoken_form import two_digit_cardinal

    return int(word) if word.isdigit() and len(word) < 6 else 1 if word in ("a", "an", "one") else two_digit_cardinal(word)


class DayPhrase:
    """Reads a way of naming a day from the words of one sentence. Every reading gives the day as it goes from today, and where it ends."""

    def __init__(self, words: Sequence[str], told: OnTheCalendar) -> None:
        self.words, self.told = words, told

    def low(self, at: int) -> str:
        return self.words[at] if 0 <= at < len(self.words) else ""

    def a_date(self, at: int) -> Day | None:
        if not (word := self.low(at)).startswith("\x00"):
            return None
        named = self.told.named[int(word.strip("\x00"))]
        if named.other is not None:
            raise NotFollowedError("figures that are two days")
        if (day := named.day) is not None:
            return lambda _: day

        def of_that_year(today: dt.date) -> dt.date:
            found = named.in_year(today.year)
            if found is None:
                raise NotFollowedError("not a day of that year")
            return found
        return of_that_year

    def how_far(self, at: int) -> tuple[int, int, int] | None:
        """ "Two weeks and a day": the days, the months and where it ends."""
        days = months = 0
        read = False
        while True:
            much = count_in_words(self.low(at))
            unit = self.low(at + 1).removesuffix("s") if much is not None else ""
            if self.low(at + 1) == "centuries":
                unit = "century"
            if unit == "hour" and much is not None and much % _HOURS == 0:
                unit, much = "day", much // _HOURS
            if much is None or unit not in DAYS_AND_MONTHS:
                return (days, months, at) if read else None
            days, months, at, read = days + much * DAYS_AND_MONTHS[unit][0], months + much * DAYS_AND_MONTHS[unit][1], at + 2, True
            if self.low(at) in ("and", ",") and count_in_words(self.low(at + 1)) is not None:
                at += 1

    def day(self, at: int) -> list[tuple[Day, int]]:
        """Every way of naming a day that begins at ``at``."""
        found: list[tuple[Day, int]] = []
        while self.low(at) in ("on", "exactly", "only", "just", "the") and not (self.low(at) == "the" and self.low(at + 1) in ("day", "next", "following", "previous", "same")):
            at += 1
        if (day := self.a_date(at)) is not None:
            found.append((day, at + 1))
        if (near := NEAR_DAYS.get(self.low(at))) is not None:
            found.append((lambda today: today + dt.timedelta(days=near), at + 1))
        if self.low(at) in ("then", "that") and self.told.then is not None:
            then = self.told.then
            found.append((lambda _: then, at + (2 if self.low(at + 1) in THE_DAY else 1)))
        if self.low(at) == "the" and self.low(at + 1) == "day" and self.low(at + 2) in ("before", "after"):
            found += [(self.told.going(day, 1 if self.low(at + 2) == "after" else -1, 0), stop) for day, stop in self.day(at + 3)]
        if self.low(at) == "the" and self.low(at + 1) in ("next", "following", "previous") and self.low(at + 2) == "day" and self.told.then is not None:
            then, step = self.told.then, -1 if self.low(at + 1) == "previous" else 1
            found.append((lambda _: then + dt.timedelta(days=step), at + 3))
        if self.low(at) in ("this", "the") and self.low(at + 1) in ("day", "date", "same") and (stop := at + (3 if self.low(at + 1) == "same" else 2)):
            step = {"last": -1, "next": 1}.get(self.low(stop), 0)
            if step and self.low(stop + 1) in ("week", "month", "year"):
                days, months = DAYS_AND_MONTHS[self.low(stop + 1)]
                found.append((self.told.going(lambda today: today, step * days, step * months), stop + 2))
        if self.low(at) == "in" and (far := self.how_far(at + 1)) is not None:
            found.append((self.told.going(lambda today: today, far[0], far[1]), far[2]))
        if (far := self.how_far(at)) is not None:
            found += self._from(far)
        # "Today last year", "May 7, 2021 plus ten days"
        return found + [(self.told.going(day, step * DAYS_AND_MONTHS[unit][0], step * DAYS_AND_MONTHS[unit][1]), stop + 2) for day, stop in found
                        if (step := {"last": -1, "next": 1}.get(self.low(stop), 0)) and (unit := self.low(stop + 1)) in ("week", "month", "year")]

    def _from(self, far: tuple[int, int, int]) -> list[tuple[Day, int]]:
        """What "ten days" leads to: "ago", "from now", "later", "before May 1"."""
        days, months, at = far
        found: list[tuple[Day, int]] = []
        while self.low(at) in ("away", "right"):
            at += 1
        word = self.low(at)
        if word == "ago":
            found.append((self.told.going(lambda today: today, -days, -months), at + 1))
            if self.low(at + 1) in ("from", "today", "yesterday", "tomorrow"):
                found += [(self.told.going(day, -days, -months), stop) for day, stop in self.day(at + (2 if self.low(at + 1) == "from" else 1))]
        elif word in ("hence",):
            found.append((self.told.going(lambda today: today, days, months), at + 1))
        elif word in ("later", "earlier", "after", "before", "afterwards", "beforehand") and (self.low(at + 1) in ("", "than", "?", ".", ",") or word in ("later", "earlier")):
            step = 1 if word in ("later", "after", "afterwards") else -1
            if self.low(at + 1) == "than":
                found += [(self.told.going(day, step * days, step * months), stop) for day, stop in self.day(at + 2)]
            elif self.told.then is not None and self.told.today in (None, self.told.then):
                then = self.told.then
                found.append((self.told.going(lambda _: then, step * days, step * months), at + 1))
            elif self.told.then is None and not self.told.aside:
                found.append((self.told.going(lambda today: today, step * days, step * months), at + 1))
        elif word in ("from", "after", "before", "past", "following", "since") or word == "prior" and self.low(at + 1) == "to":
            step = -1 if word in ("before", "prior") else 1
            found += [(self.told.going(day, step * days, step * months), stop) for day, stop in self.day(at + (2 if word == "prior" else 1))]
        return found


def the_one_day(found: Sequence[tuple[Day, int]], stop: int, today: dt.date) -> dt.date:
    """The one day ``found`` comes to among the readings that end at ``stop``."""
    days = {day(today) for day, ends in found if ends == stop}
    if len(days) != 1:
        raise NotFollowedError("no one day")
    return days.pop()
