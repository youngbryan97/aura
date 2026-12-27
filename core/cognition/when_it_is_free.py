"""When somebody or something is free: "When can we meet?", "Is the room free at 3?", "Between what times could she have gone there?".

Each sentence that names a time of the day either takes some of the day away or says which of it may be had. Being at something from nine to
ten takes that hour. A shop that opens at eight may be had from eight on, and somebody who woke at eight could go nowhere before. What is
left is the answer, worked out to the minute. A sentence with a time in it that is not read to its end leaves the question open, and so does
one that is denied, or one that speaks of a stretch of time in any other way.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.language.days_in_text import WEEKDAYS
from core.language.options_offered import Offered, options_offered
from core.language.times_of_day import DAY, HALF, Clock, clock_words, times_in

__all__ = ["FreeTime", "asked_when_free"]

Stretch = tuple[int, int]


class _NotFollowedError(Exception):
    """Something in the text that bears on the time and was not read."""


#: Three words for a thing that may be had. WordNet gives the opposites of each, which are the words for one that may not.
_MAY_BE_HAD = ("free", "available", "open")
#: Words with which a thing is not said outright, or is said of one or another.
_NOT_OUTRIGHT = frozenset({"if", "unless", "whether", "or", "nor", "neither", "either", "might", "may", "could", "should", "would", "maybe", "perhaps", "probably", "possibly",
                           "sometimes", "usually", "often"})
#: What is done to a meeting so that it is not when it was to be: the verb, and which of its senses.
_UNSETTLES = (("cancel", 0), ("postpone", 0), ("reschedule", 0), ("change", 0), ("move", 1), ("shift", 0), ("shift", 1), ("shift", 2), ("push_back", 0), ("bring_forward", 0),
              ("delay", 0), ("skip", 1), ("miss", 2))
_BE = frozenset({"am", "is", "are", "was", "were", "be", "'m", "'re", "'s"})
_LONG = re.compile(r"\b(?:for\s+)?(?:at\s+least\s+)?(?:(half\s+an|an?|one|two|three|four|five|six|\d+(?:\.5)?)[\s-]+(hour|minute)s?(\s+and\s+a\s+half)?)\b", re.IGNORECASE)
_DAY_WORD = re.compile(rf"\b(?:{'|'.join((*WEEKDAYS, 'today', 'tomorrow', 'yesterday'))})\b", re.IGNORECASE)
_DAY_LEADS = re.compile(rf"\s*(?:on\s+)?{_DAY_WORD.pattern}[,\s]*", re.IGNORECASE)
_COUNTS = {"half an": 0.5, "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@dataclass
class FreeTime:
    """What each question comes to, by where it stands, and the working."""

    answers: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    how: str = ""


@dataclass(frozen=True, slots=True)
class _Said:
    """One stretch of the day somebody or something may be had in (``had``), or may not."""

    people: frozenset[str]
    subject: str
    #: Whether it is told of a place or a thing, whose hours bear on everybody who would go there or use it.
    of_a_place: bool
    had: bool
    stretch: Stretch


def _left(said: Sequence[_Said], window: Stretch) -> list[Stretch]:
    """What is left of ``window``. Whoever has hours said may be had in any of them, and all of them have to be free at once."""
    had: dict[str, list[Stretch]] = {}
    for one in said:
        if one.had:
            had.setdefault(one.subject, []).append(one.stretch)
    left = [window]
    for stretches in had.values():
        left = [(max(a, c), min(b, d)) for a, b in left for c, d in stretches if max(a, c) < min(b, d)]
    for start, stop in (one.stretch for one in said if not one.had):
        left = [piece for a, b in left for piece in ((a, min(b, start)), (max(a, stop), b)) if piece[0] < piece[1]]
    return _joined(left)


def _joined(stretches: Iterable[Stretch]) -> list[Stretch]:
    out: list[Stretch] = []
    for start, stop in sorted(set(stretches)):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], stop))
        else:
            out.append((start, stop))
    return out


def _standing(word: str) -> bool | None:
    """Whether what is ``word`` ("free", "closed") may be had; None where the word says nothing of it."""
    from core.language.what_a_word_names import opposites

    if word in _MAY_BE_HAD:
        return True
    against = opposites(word) or frozenset()
    return False if word in ("busy", "shut") or against & set(_MAY_BE_HAD) else None


def _turn(verb: str) -> str | None:
    """Whether what happens by ``verb`` begins the time something may be had ("open", "wake up") or ends it ("close")."""
    from core.language.what_a_word_names import an_act_of

    if any(an_act_of(verb, most=0, **{name: at}) for name, at in (("open", 0), ("wake_up", 0), ("wake_up", 1))):
        return "begins"
    return "ends" if any(an_act_of(verb, most=0, close=at) for at in (0, 1)) else None


def _is_an_event(noun: str) -> bool:
    from core.language.what_a_word_names import names_a_kind_of

    return any(names_a_kind_of(noun, kind) for kind in ("event", "meal", "gathering"))


def _is_unsettled(word: Any) -> bool:
    """Whether ``word`` is something done to an event that leaves it at another time or at none: "was cancelled", "moved her meeting"."""
    from core.language.what_a_word_names import an_act_of

    if word.pos_ != "VERB" or not any(one.dep_ in ("dobj", "nsubjpass") and _is_an_event(one.lemma_.lower()) for one in word.children):
        return False
    particle = next((one.lower_ for one in word.children if one.dep_ in ("prt", "advmod")), "")
    verbs = {word.lemma_.lower(), f"{word.lemma_.lower()} {particle}".strip()}
    return any(an_act_of(verb, most=0, **{name: at}) for name, at in _UNSETTLES for verb in verbs)


def _is_outright(read: Any) -> bool:
    """Whether a sentence says what it says of a time without a condition, a doubt or a denial, and not as what somebody thinks."""
    from core.language.what_a_word_names import is_thinking_so

    return not any(one.dep_ == "neg" or one.lower_ in _NOT_OUTRIGHT or _is_unsettled(one)
                   or one.dep_ == "ccomp" and is_thinking_so(one.head.lemma_.lower()) for one in read)


def _bears_on_no_time(sentence: str) -> bool:
    """Whether a sentence with no time in it can be left out: it speaks of none, frees nobody, and changes nothing that was to be."""
    from core.language.english_grammar import parse

    read = parse(sentence)
    return read is not None and not _speaks_of_time(sentence) and not any(_standing(one.lower_) is not None or _is_unsettled(one) for one in read)


def _speaks_of_time(sentence: str) -> bool:
    """Whether something else in the sentence is a time: "in the morning", "for an hour", "on Monday"."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import first_sense_is_a

    read = parse(sentence)
    return read is None or any(one.pos_ in ("NOUN", "PROPN", "NUM") and first_sense_is_a(one.lemma_.lower(), "time_period", "time_unit", "clock_time") for one in read)


@dataclass
class _Apart:
    """A sentence with its times taken out: what is left of it, and where in that each time stood."""

    rest: str = ""
    ranges: list[tuple[int, Stretch]] = field(default_factory=list)
    alone: list[tuple[int, str, int]] = field(default_factory=list)

    def and_then(self, piece: str) -> None:
        piece = " ".join(piece.split(" "))
        if not self.rest or self.rest[-1:].isspace():
            piece = piece.lstrip()
        elif piece.lstrip()[:1] in (",", ";", ":"):
            piece = piece.lstrip()
        if piece[:1] in (",", ";", ":"):
            self.rest = self.rest.rstrip()
        self.rest += piece


def _taken_apart(sentence: str, times: Sequence[Clock]) -> _Apart:
    """Pair up the times that are the two ends of a stretch, and find what stands before each of the others."""
    told, at, place = _Apart(), 0, 0
    while place < len(times):
        one = times[place]
        before = sentence[at:one.span[0]]
        if place + 1 < len(times):
            other = times[place + 1]
            join = sentence[one.span[1]:other.span[0]].strip().lower()
            lead = re.search(r"\b(from|between)?\s*$", before, re.IGNORECASE)
            if join in ("to", "until", "till", "through", "-", "–", "—") or join == "and" and lead and (lead[1] or "").lower() == "between":
                if one.minute >= other.minute:
                    raise _NotFollowedError("over midnight")
                told.and_then(before[:lead.start()] if lead else before)
                told.ranges.append((len(told.rest), (one.minute, other.minute)))
                at, place = other.span[1], place + 2
                continue
        lead = re.search(r"\b(at|after|before|until|till|by|from|since)\s*$", before, re.IGNORECASE)
        if lead is None:
            raise _NotFollowedError("a time nothing leads up to")
        told.and_then(before[:lead.start()])
        told.alone.append((len(told.rest), lead[1].lower(), one.minute))
        at, place = one.span[1], place + 1
    told.and_then(sentence[at:])
    told.rest = re.sub(r"[\s,;]*(?:\band\b)?[\s,;]*$", "", told.rest)
    return told


def _named(read: Any) -> frozenset[str]:
    return frozenset({one.lower_ for one in read if one.pos_ == "PROPN"} | {"i" for one in read if one.lower_ in ("i", "my", "me", "myself")})


def _subject(word: Any) -> Any:
    """Whose doing or state ``word`` tells of: its own subject, or that of the verb it is joined to."""
    while True:
        for one in word.children:
            if one.dep_ in ("nsubj", "nsubjpass"):
                return one
        if word.head.i == word.i:
            return None
        word = word.head


def _named_group(subject: Any) -> frozenset[str]:
    """A coordinated subject states whose hours the sentence describes."""
    if subject is None:
        return frozenset()
    members = (subject, *subject.conjuncts)
    if len(members) < 2 or any(member.pos_ != "PROPN" and member.lower_ != "i" for member in members):
        return frozenset()
    if any(child.lower_ in {"or", "nor"} for member in members for child in member.children if child.dep_ == "cc"):
        return frozenset()
    return frozenset(member.lower_ for member in members)


def _told_by(read: Any, at: int) -> Any:
    """The word that tells what the time at ``at`` is of: the last verb or state before it, or the first where none is."""
    telling = [one for one in read if one.pos_ in ("VERB", "AUX") or one.pos_ == "ADJ" and one.dep_ in ("acomp", "conj", "ROOT")]
    if not telling:
        raise _NotFollowedError("nothing is said")
    return next((one for one in reversed(telling) if one.idx < at), telling[0])


def _take_in(sentence: str, times: Sequence[Clock], said: list[_Said]) -> None:
    """Take in a sentence that says what somebody was at, or when something may be had."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import names_a_kind_of

    told = _taken_apart(sentence, times)
    read = parse(told.rest)
    if read is None or not _is_outright(read) or _speaks_of_time(told.rest):
        raise _NotFollowedError("denied, or another time is spoken of")
    for at, lead, stretch in [*((at, "", stretch) for at, stretch in told.ranges), *((at, lead, (minute, minute)) for at, lead, minute in told.alone)]:
        word = _told_by(read, at)
        subject = _subject(word)
        if subject is None:
            raise _NotFollowedError("nobody it is said of")
        # "Is closed" is a state, and "closed at five" is something that happens.
        state = _standing(word.lower_) if word.pos_ == "ADJ" or word.tag_ == "VBN" else None
        if state is None and word.pos_ == "ADJ":
            raise _NotFollowedError("a state that is not known")
        particle = next((one.lower_ for one in word.children if one.dep_ == "prt"), "")
        turn = _turn(f"{word.lemma_.lower()} {particle}".strip()) if state is None else None
        thing = subject.pos_ == "NOUN" and not names_a_kind_of(subject.lemma_.lower(), "person")
        if not lead:
            had = state is True or turn == "begins"
        elif lead in ("at", "by"):
            if turn is None:
                raise _NotFollowedError("free or not at one minute")
            # What opens at nine is not to be had before.
            had, stretch = False, (0, stretch[0]) if turn == "begins" else (stretch[0], DAY)
        else:
            # Whatever somebody is at until one, or from two on, goes on all that time. What only happens after two may take a minute.
            if state is None and not (lead in ("until", "till", "from") and turn is None or word.pos_ == "AUX" or word.tag_ == "VBG"):
                raise _NotFollowedError("a time that is not read")
            had, stretch = bool(state), (stretch[0], DAY) if lead in ("after", "from", "since") else (0, stretch[0])
        of_a_place = (state is not None or turn is not None) and (thing or word.lemma_.lower() in ("open", "close", "shut"))
        named = _named(read)
        if not of_a_place and not named and thing and not _is_an_event(subject.lemma_.lower()):
            raise _NotFollowedError("nobody whose time it takes")
        group = _named_group(subject) if not of_a_place else frozenset()
        if group:
            for member in sorted(group):
                said.append(_Said(frozenset({member}), member, False, had, stretch))
        else:
            said.append(_Said(frozenset() if of_a_place else named, subject.lemma_.lower(), of_a_place, had, stretch))


def _that_bear_on(said: Sequence[_Said], read: Any) -> list[_Said]:
    """What was said of those a question asks of, and of the place it asks of."""
    words = {one.lower_ for one in read}
    roots = [token for token in read if token.dep_ == "ROOT"]
    group = _named_group(_subject(roots[0])) if len(roots) == 1 else frozenset()
    collective = words & {"we", "they", "both", "everyone", "everybody", "all"}
    asked = group or (frozenset() if collective and not any(one.pos_ == "PROPN" for one in read) else _named(read))
    lemmas = words | {one.lemma_.lower() for one in read}
    places = {one.subject for one in said if one.of_a_place}
    if len(places) > 1 and not places & lemmas:
        raise _NotFollowedError("which place is asked of is not said")
    places = places & lemmas or places
    out = [one for one in said if (one.subject in places if one.of_a_place else not asked or not one.people or one.people & asked)]
    if group and not group <= {name for one in out for name in one.people}:
        raise _NotFollowedError("a named participant's schedule is missing")
    if not out or asked and not places and not any(one.people & asked for one in out):
        raise _NotFollowedError("nothing is said of them")
    return out


def _how_long(question: str) -> tuple[int, str]:
    """How many minutes are wanted, and the question without them."""
    found = list(_LONG.finditer(question))
    if not found:
        return 0, question
    if len(found) > 1:
        raise _NotFollowedError("two lengths")
    one, = found
    much = _COUNTS.get(" ".join(one[1].lower().split())) or float(one[1])
    much = (much + (0.5 if one[3] else 0)) * (60 if one[2].lower() == "hour" else 1)
    return round(much), question[:one.start()] + question[one.end():]


_ASKS_WHEN = re.compile(r"^(?:(?:so|and|then|now)[,\s]+)?(?:when|(?:between|during|at|in)\s+(?:what|which)\s+(?:times?|hours|period|part\s+of\s+the\s+day)|what\s+times?)\b", re.IGNORECASE)
_CAN = frozenset({"can", "could", "may", "might"})


def _asked(question: str, times: Sequence[Clock], said: Sequence[_Said], offered: Offered | None, halves: bool) -> tuple[str, str]:
    """What a question comes to, and the working."""
    from core.language.english_grammar import parse

    told = _taken_apart(question, times)
    wanted, plain = _how_long(told.rest)
    plain = " ".join(plain.split())
    read = parse(plain)
    when = _ASKS_WHEN.match(plain)
    if read is None or any(one.dep_ == "neg" or one.tag_ in ("JJS", "RBS", "JJR", "RBR") or one.lower_ in {"first", "last", "else", "except"} | (_NOT_OUTRIGHT - _CAN) for one in read):
        raise _NotFollowedError("something else is asked")
    words = [one.lower_ for one in read]
    if not when and words[:1] and words[0] not in _BE | _CAN or any(_standing(one) is False for one in words) or not set(words) & _CAN and not any(_standing(one) for one in words):
        raise _NotFollowedError("not asked of what may be had")
    if _speaks_of_time(plain[when.end():] if when else plain) or len(told.ranges) + len(told.alone) > 1:
        raise _NotFollowedError("another time is spoken of")
    window = (0, DAY)
    if told.ranges:
        (_, window), = told.ranges
    elif told.alone:
        (_, lead, minute), = told.alone
        window = (minute, DAY) if lead in ("after", "from", "since") else (minute, minute + (wanted or 1)) if lead == "at" else (0, minute)
    bearing = _that_bear_on(said, read)
    left = _left(bearing, window)
    held = "; ".join(dict.fromkeys(_said_as(one.stretch, halves) for one in bearing if not one.had))
    how = f"Not free {held}".rstrip(".") + "." if held else ""
    if not when:
        if window == (0, DAY):
            raise _NotFollowedError("no time is asked of")
        return ("Yes." if left == [window] else "No."), how
    left = [one for one in left if one[1] - one[0] >= max(wanted, 1)]
    if offered is not None:
        return _offered_as(left, offered), how
    if not left:
        return ("At no time" + (f" {_said_as(window, halves)}" if window != (0, DAY) else "")).rstrip(".") + ".", how
    if not halves and any(edge in (0, DAY) for one in left for edge in one):
        raise _NotFollowedError("where the day begins is not said")
    parts = [_said_as(one, halves) for one in left]
    line = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f"{',' if len(parts) > 2 else ''} and {parts[-1]}"
    return line[0].upper() + line[1:].rstrip(".") + ".", how


def _said_as(stretch: Stretch, halves: bool) -> str:
    start, stop = stretch
    if start == 0 and stop < DAY:
        return f"before {clock_words(stop, halves=halves)}"
    if stop == DAY:
        return f"after {clock_words(start, halves=halves)}" if start else "all day"
    return f"from {clock_words(start, halves=halves)} to {clock_words(stop, halves=halves)}"


def _offered_as(left: Sequence[Stretch], offered: Offered) -> str:
    """The one option that is a stretch still left."""
    found = []
    for one in offered.options:
        times = times_in(one.says)
        if len(times) != 2 or not all(time.half_said for time in times):
            raise _NotFollowedError("an option that is no stretch of time")
        if (times[0].minute, times[1].minute) in left:
            found.append(one)
    if len(found) != 1:
        raise _NotFollowedError("not one of the options")
    return f"({found[0].label}) {found[0].says.rstrip(' .')}."


def _on_one_day(times: list[Clock], window: Sequence[Clock]) -> list[Clock]:
    """Bare hours put in order on one day, starting from the first hour of the stretch the question asks of ("between 9 and 5").

    Nothing says which half of the day they are in, and the answer is the same whichever it is, so it is given in bare hours too.
    """
    if len(window) != 2:
        raise _NotFollowedError("which half of the day is not said")
    first = window[0].minute % HALF
    out = []
    for one in times:
        minute = one.minute % HALF
        out.append(Clock(one.span, minute + (HALF if minute < first else 0), False))
    # The far end of a stretch comes after its near end: 9 to 9 is twelve hours, and "9 to 5" ends at five.
    return [Clock(one.span, one.minute + HALF, False) if place and one.minute <= out[place - 1].minute and one.span == window[1].span else one for place, one in enumerate(out)]


def asked_when_free(text: str) -> FreeTime | None:
    """What ``text`` asks of when something is free, or None where that is not what it asks or something in it was not read."""
    if len(text) > 4000 or "?" not in text:
        return None
    offered = options_offered(text)
    body = text if offered is None else text[:offered.span[0]] + " " * (offered.span[1] - offered.span[0]) + text[offered.span[1]:]
    times = times_in(body)
    if len(times) < 2:
        return None
    # A full stop inside a time ends no sentence.
    marked = list(body)
    for one in times:
        for at in range(*one.span):
            if marked[at] == "." and (at + 1 < one.span[1] or re.match(r"\s*[a-z,;?!]", body[at + 1:])):
                marked[at] = "_"
    sentences = [one.span() for one in re.finditer(r"[^.?!\n]+[.?!]*", "".join(marked)) if re.search(r"\w", one[0])]
    questions = [span for span in sentences if "?" in body[slice(*span)]]
    within = lambda span: [one for one in times if span[0] <= one.span[0] < span[1]]  # noqa: E731
    halves = all(one.half_said for one in times)
    try:
        if not halves:
            if any(one.half_said for one in times) or len(questions) != 1:
                return None
            times = _on_one_day(times, within(questions[0]))
        said: list[_Said] = []
        told, asks = FreeTime(), []
        if len({one.lower() for one in _DAY_WORD.findall(body)}) > 1:
            return None
        for span in sentences:
            here = [Clock((one.span[0] - span[0], one.span[1] - span[0]), one.minute, one.half_said) for one in within(span)]
            sentence = body[slice(*span)].rstrip(" .?!")
            if lead := _DAY_LEADS.match(sentence):
                here = [Clock((one.span[0] - lead.end(), one.span[1] - lead.end()), one.minute, one.half_said) for one in here]
                sentence = sentence[lead.end():]
            if span in questions:
                asks.append((span, sentence, here))
            elif here:
                _take_in(sentence, here, said)
            elif not _bears_on_no_time(sentence):
                return None
        # What is free does not change with the order it is told in, and people often ask first.
        for span, sentence, here in asks:
            came, told.how = _asked(sentence, here, said, offered, halves)
            told.answers.append((span, came))
    except _NotFollowedError:
        return None
    return told if told.answers else None
