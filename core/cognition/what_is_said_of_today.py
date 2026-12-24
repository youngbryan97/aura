"""What the sentences of a text say of what day it is, before anything is asked: "Yesterday was April 30, 2021", "It was May 1 a week ago",
"Ann thinks today is May 2, but Bob thinks it is May 3. Bob is right.".

Each is an equation between two days, and today is the day it holds for. What somebody thinks is kept as theirs until the text says who is right.
A sentence about something else can be passed over once today is known, but nothing can then be asked by way of it.
"""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from typing import Any

from core.cognition.ways_a_day_is_named import (
    DAYS_AND_MONTHS,
    NEAR_DAYS,
    Day,
    DayPhrase,
    NotFollowedError,
    OnTheCalendar,
    count_in_words,
    the_one_day,
)
from core.language.days_in_text import MONTHS, WEEKDAYS

__all__ = ["BE", "end_of", "plainly", "take_in"]

BE = frozenset({"is", "was", "were", "be", "are", "'s", "falls", "fell", "fall", "falling"})
_IT = (["it"], ["today"], ["this"], ["now"], ["time"], ["date"])
#: Words before "is" that leave what it is said of as it was.
_ROUND_IT = frozenset({",", "so", "and", "but", "if", "suppose", "date", "time", "the", "'s", "current", "currently", "present", "local", "will", "would", "must", "right"})
#: Words that say a thing is so and add nothing to it.
_SURELY = re.compile(r"(?:,\s*)?\b(?:actually|in fact|really|indeed|in reality|as a matter of fact|already)\b(?:\s*,)?", re.IGNORECASE)
_LIKENED = frozenset({"like", "as"})


def end_of(words: Sequence[str]) -> int:
    stop = len(words)
    while stop and words[stop - 1] in "?.,!;:":
        stop -= 1
    return stop


def plainly(marked: str) -> str:
    """A text without the words that only say it is so, and without the time of day where a date stands beside it."""
    from core.language.times_of_day import times_in

    if "\x00" in marked:
        for one in reversed(times_in(marked)):
            start, stop = one.span
            if (before := re.search(r"\b(?:at|by|about|around)\s+$", marked[:start])) is not None:
                start = before.start()
            marked = marked[:start] + " " * (stop - start) + marked[stop:]
        marked = re.sub(r"(\b(?:is|was|it's)\s+)(?:of|on|,)(\s+\x00)", lambda hit: hit[1] + " " * (len(hit[0]) - len(hit[1]) - len(hit[2])) + hit[2], marked)
    return _SURELY.sub(lambda hit: " " * len(hit[0]), marked)


def take_in(words: Sequence[str], sentence: str, told: OnTheCalendar) -> bool:
    """Take in one sentence. False where it speaks of days in a way that is not followed and that could matter."""
    if _day_beside(words, told):
        return True
    speaks = _speaks_of_days(words)
    if not speaks and not told.thought:
        return _something_happened(words[:end_of(words)], told)
    read = _parsed(sentence)
    if read is None:
        return False
    if told.thought and (who := _said_to_be_right(read)) is not None:
        return who in told.thought and take_in(told.thought.pop(who), "", told)
    if any(one.dep_ == "neg" for one in read):
        # What today is not says nothing new once it is known, unless it says that it is not what it is.
        return told.today is not None and not any(told.named[int(one.strip("\x00"))].day in (None, told.today) for one in words if one.startswith("\x00"))
    clauses = _clauses(words)
    if len(clauses) > 1 and all(_speaks_of_days(one) for one in clauses):
        return all(_clause(one, told) for one in clauses)
    return _clause(words, told)


def _clause(words: Sequence[str], told: OnTheCalendar) -> bool:
    if (held := _is_thought(words)) is not None:
        who, what = held
        told.thought[who] = what
        # The day somebody has in mind is a day that was spoken of.
        dates = [place for place, one in enumerate(what) if one.startswith("\x00")]
        if len(dates) == 1 and (day := told.named[int(what[dates[0]].strip("\x00"))].day) is not None:
            told.then = day
        return True
    before = told.today, told.then
    try:
        if _is_said(words, told):
            return True
    except NotFollowedError:
        if _may_matter(words):
            raise
        told.today, told.then = before
    return _passed_over(words, told)


def _clauses(words: Sequence[str]) -> list[list[str]]:
    found: list[list[str]] = [[]]
    for one in words[:end_of(words)]:
        if one == "but":
            found[-1] = found[-1][:end_of(found[-1])]
            found.append([])
        else:
            found[-1].append(one)
    return [one for one in found if one]


def _parsed(sentence: str) -> Any:
    """The grammar of a sentence with a date where each of its dates stood. None while the grammar is loading, since nothing can be told then."""
    from core.language.english_grammar import parse

    return parse(re.sub(r"\x00\d+\x00\s*", "May 1, 2001 ", sentence).strip() or "It is so.")


def _is_thought(words: Sequence[str]) -> tuple[str, list[str]] | None:
    """ "Ann thinks (that) today is May 2": who, and what they think. What "I" think is said and not only thought."""
    from core.language.what_a_word_names import is_thinking_so

    near = next((at for at, one in enumerate(words) if one in ("today", "it") and words[at + 1:at + 2] and words[at + 1] in BE), None)
    if near is None or near < 2 or words[0] in ("i", "we"):
        return None
    said = [one for one in words[:near] if one not in ("that", ",")]
    if not 2 <= len(said) <= 4 or not any(is_thinking_so(root) for root in _roots(said[-1])):
        return None
    return said[-2], list(words[near:])


def _roots(verb: str) -> tuple[str, ...]:
    """The forms a verb said of somebody can come from: "thinks", "believed", "thought"."""
    from core.language.english_grammar import parse

    read = parse(f"Ann {verb} so.")
    return tuple(one.lemma_.lower() for one in read if one.lower_ == verb) if read is not None else ()


def _said_to_be_right(read: Any) -> str | None:
    """ "Bob is right": who is. What is right and what is wrong are WordNet's opposites."""
    from core.language.what_a_word_names import opposites

    if len([one for one in read if one.is_alpha]) != 3:
        return None
    who = next((one.lower_ for one in read if one.dep_ == "nsubj"), None)
    how = next((one.lower_ for one in read if one.dep_ == "acomp"), "")
    return who if how == "right" or "wrong" in (opposites(how) or ()) or "incorrect" in (opposites(how) or ()) else None


def _may_matter(words: Sequence[str]) -> bool:
    """Whether a sentence speaks of today or gives a date, so that it cannot be passed over."""
    return any(one.startswith("\x00") or NEAR_DAYS.get(one) == 0 or one in MONTHS for one in words) or words[:1] in (["it"], ["this"], ["that"], ["then"])


def _passed_over(words: Sequence[str], told: OnTheCalendar) -> bool:
    """A sentence about when something else is, once today is known: "Her visit will be 3 days later.". Its days have to be read as days, which
    "the calendar is a day fast" does not let them be. What is asked by way of "then" or "later" could be asked of it, so those are
    followed no more."""
    if told.today is None or _may_matter(words):
        return False
    phrase = DayPhrase(words, told)
    read = [(at, stop) for at in range(len(words)) for _, stop in phrase.day(at)]
    if not all(any(at <= place < stop for at, stop in read) for place in _speaks_of_days(words)):
        return False
    told.then, told.aside = None, True
    return True


# ── sentences that say which day it is ─────────────────────────────────


def _is_said(words: Sequence[str], told: OnTheCalendar) -> bool:
    """Take in a sentence that says which day something is. False where it speaks of days in a way that is not read."""
    if ",which" in ",".join(words).replace(",,,", ","):
        # "The deadline is June 1, which is two days from now."
        cut = next(place for place, one in enumerate(words) if one == "which")
        first, spoken_of = [one for one in words[:cut] if one != ","], told.then
        if not _is_said(first, told):
            return False
        return _is_so_far_from(words[cut + 1:end_of(words)], spoken_of, told) or _is_said(["that", "day", *words[cut + 1:]], told)
    stop, phrase = end_of(words), DayPhrase(words, told)
    at = next((place for place, one in enumerate(words[:stop]) if one in BE), None)
    if at is None:
        return _years_to_the_day(words[:stop], told) or _something_happened(words[:stop], told)
    if words[at + 1:stop] and words[stop - 1] in WEEKDAYS and stop - at in (2, 3) and words[at + 1] in ("a", words[stop - 1]) and told.today is None and not told.named:
        # Only the day of the week is told, so any such day will do.
        told.weekday_only = True
        some = dt.date(2001, 1, 1) + dt.timedelta(days=WEEKDAYS.index(words[stop - 1]))
        return _is_today(told, lambda today: the_one_day(phrase.day(0), at, today), lambda _: some)
    if words[at + 1:at + 2] and words[at + 1] in _LIKENED:
        # "May 6, 1992 is like yesterday to her": the day is spoken of, and it is not yesterday.
        found = [day for day, where in phrase.day(0) if where == at and words[0].startswith("\x00")]
        told.then = found[0](told.now()) if len(found) == 1 and told.named[int(words[0].strip("\x00"))].year else None
        return told.then is not None
    left = [one for one in words[:at] if one not in _ROUND_IT]
    if (left in _IT or left == [] and words[:at] and words[at - 1] in ("date", "time")) and _it_is(phrase, at + 1, stop, told):
        return True
    before, after = phrase.day(0), phrase.day(at + 1)
    if any(where == at for _, where in before) and any(where == stop for _, where in after):
        return _is_today(told, lambda today: the_one_day(before, at, today), lambda today: the_one_day(after, stop, today))
    return _years_to_the_day(words[:stop], told) or _something_happened(words[:stop], told)


def _it_is(phrase: DayPhrase, right: int, stop: int, told: OnTheCalendar) -> bool:
    """ "It is May 7", and "it was May 7 a week ago", where the one day is the other."""
    if phrase.low(right) == "be":
        right += 1
    sides = phrase.day(right)
    for day, ends in sides:
        if ends == stop:
            year = _year_from_what_was_said(phrase, right, told)
            return _is_today(told, lambda today: today, year or (lambda today: the_one_day(sides, stop, today)))
        when = phrase.day(ends + (phrase.low(ends) == ","))
        if any(last == stop for _, last in when):
            return _is_today(told, lambda today, when=when: the_one_day(when, stop, today), day)
    return False


def _year_from_what_was_said(phrase: DayPhrase, at: int, told: OnTheCalendar) -> Day | None:
    """A date with no year is in the year that brings it nearest the day last spoken of."""
    if not phrase.low(at).startswith("\x00") or told.then is None or (named := told.named[int(phrase.low(at).strip("\x00"))]).year is not None:
        return None
    then = told.then
    near = [day for year in (then.year - 1, then.year, then.year + 1) if (day := named.in_year(year)) is not None and abs((day - then).days) < 183]
    return (lambda _, day=near[0]: day) if len(near) == 1 else None


def _is_so_far_from(words: Sequence[str], spoken_of: dt.date | None, told: OnTheCalendar) -> bool:
    """ "..., which is one day later", of the day spoken of before this one. It has to come out so."""
    if spoken_of is None or told.today is None or words[:1] not in (["is"], ["was"]) or words[-1] not in ("later", "earlier", "after", "before"):
        return False
    far = DayPhrase(words, told).how_far(1)
    if far is None or far[2] != len(words) - 1:
        return False
    step = 1 if words[-1] in ("later", "after") else -1
    if told.going(lambda _: spoken_of, step * far[0], step * far[1])(told.today) != told.today:
        raise NotFollowedError("it does not come out")
    return True


def _speaks_of_days(words: Sequence[str]) -> list[int]:
    return [at for at, one in enumerate(words) if one.startswith("\x00") or one in NEAR_DAYS or one.removesuffix("s") in DAYS_AND_MONTHS or one in WEEKDAYS
            or one in ("ago", "later", "earlier", "date")]


def _day_beside(words: Sequence[str], told: OnTheCalendar) -> bool:
    """ "Yesterday, May 2, 2020, we went to the lake": a near day with its date beside it, and no other date in the sentence. What the
    sentence goes on to say of that day changes nothing."""
    near = next((at for at, one in enumerate(words) if one in NEAR_DAYS), None)
    if near is None or sum(one.startswith("\x00") for one in words) != 1 or sum(one in NEAR_DAYS for one in words) != 1:
        return False
    at = near + 1 + (words[near + 1:near + 2] == [","])
    if at >= len(words) or not words[at].startswith("\x00") or words[at - 1] != "," and any(one in BE for one in words):
        return False
    if words[at - 1] == "," and words[at + 1:at + 2] and words[at + 1] not in (",", ".", ";", "!"):
        return False
    date = DayPhrase(words, told).a_date(at)
    step = dt.timedelta(days=NEAR_DAYS[words[near]])
    return date is not None and _is_today(told, lambda today: today + step, date)


def _years_to_the_day(words: Sequence[str], told: OnTheCalendar) -> bool:
    """ "Today is their tenth anniversary", of the day last spoken of."""
    from core.language.days_in_text import ordinal
    from core.language.what_a_word_names import names_a_kind_of

    # "5-year" comes here as two words.
    words = [f"{one}-{after}" if after == "year" and count_in_words(one) else one
             for before, one, after in zip(["", *words], words, [*words[1:], ""], strict=False) if one != "year" or not count_in_words(before)]
    speaks = _speaks_of_days(words)
    if told.then is None or told.today is not None or len(speaks) not in (1, 2) or "today" not in words or not names_a_kind_of(words[-1] if words[-1] != "today" else words[-2], "day_of_remembrance"):
        return False
    counted = [(much, one) for one in words if (much := ordinal(one) or _years_long(one))]
    if len(counted) != 1 or len(speaks) == 2 or _is_somebodys(counted[0][1], words):
        return False
    then = told.then
    return _is_today(told, lambda today: today, told.going(lambda _: then, 0, 12 * counted[0][0]))


def _is_somebodys(counted: str, words: Sequence[str]) -> bool:
    """Whether a number counts those a day belongs to, as in "the second couple's anniversary". Also where the grammar is not there to ask."""
    read = _parsed(" ".join(words))
    return read is None or any(one.dep_ == "poss" and any(part.lower_ == counted.partition("-")[0] for part in one.subtree) for one in read)


def _years_long(word: str) -> int | None:
    """ "5-year" and "five-year"."""
    much, _, unit = word.partition("-")
    return count_in_words(much) if unit in ("year", "years") else None


def _is_today(told: OnTheCalendar, one: Day, other: Day) -> bool:
    """Find the day today has to be for ``one`` and ``other`` to be the same day, where one of them does not go by today."""
    tries = [dt.date(2000, 3, 14), dt.date(2003, 7, 9)]

    def fixed(day: Day) -> dt.date | None:
        try:
            found = {day(today) for today in tries}
        except NotFollowedError:
            return None
        return found.pop() if len(found) == 1 else None

    for known, goes in ((fixed(one), other), (fixed(other), one)):
        if known is not None and fixed(goes) is None:
            near = known + (tries[0] - goes(tries[0]))
            found = [day for step in range(-3, 4) if goes(day := near + dt.timedelta(days=step)) == known]
            if len(found) != 1 or told.today not in (None, found[0]):
                raise NotFollowedError("no one today")
            told.today = told.then = found[0]
            return True
    raise NotFollowedError("neither is a day of the calendar")


def _something_happened(words: Sequence[str], told: OnTheCalendar) -> bool:
    """A sentence in which something was on a day: the day is kept as the one spoken of. One in which so many days went by since moves today."""
    phrase = DayPhrase(words, told)
    speaks = _speaks_of_days(words)
    if not speaks:
        return not any(one in MONTHS for one in words)
    far = next(((far, at) for at in range(len(words)) if (far := phrase.how_far(at)) is not None), None)
    if far is not None and told.then is not None and far[1] == 0 and list(words[far[0][2]:]) in (
            ["have", "passed", "since", "then"], ["have", "gone", "by", "since", "then"], ["have", "passed", "since"], ["have", "passed"], ["has", "passed", "since", "then"], ["has", "passed"]):
        return _is_today(told, lambda today: today, told.going(lambda _, then=told.then: then, far[0][0], far[0][1]))
    for at in range(speaks[0] + 1):
        for day, stop in phrase.day(at):
            if all(place < stop for place in speaks) and all(place >= at for place in speaks):
                if (at == 0 or words[at - 1] in ("on", "since")) and stop == len(words) or words[at].startswith("\x00"):
                    told.then = day(told.today or told.clock or dt.date(2001, 1, 1)) if not words[at].startswith("\x00") or told.today or told.named[int(words[at].strip("\x00"))].year else None
                    return told.then is not None
    return False
