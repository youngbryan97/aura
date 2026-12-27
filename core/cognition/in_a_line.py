"""Things that stand in one order, as people tell of them: who is taller, which is left of which, who finished second.

Every kind of order comes to the same thing here: each one has a place in a line, and what is told limits which places they can have. A
quality that has more and less is a line too, with the most at its head; her dictionary says which quality "tall" and "short" are ends of.

Every order that keeps to all that was read is gone through, and an answer is given only where it is the same in all of them. So a
sentence that was not read can cost an answer and cannot make one wrong, as long as nobody in the line was missed: how many there are is
held against how many were said to be."""
from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations
from typing import Any

from core.cognition.places_in_a_line import (
    _ENDS,
    Places,
    _Line,
    _measured,
    _number,
    _others,
    _phrase,
    _Tie,
    _ties,
)

__all__ = ["InALine", "asked_of_a_line"]


_MOST = 8
Rule = Callable[[Places, int], bool]


@dataclass(frozen=True, slots=True)
class InALine:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@dataclass(frozen=True, slots=True)
class _Of:
    """Whoever a place is said of: by name, or asked for; whether it is denied; and the noun of a question, "which book"."""

    name: str = ""
    asked: bool = False
    turned: bool = False
    single: bool = False


def _before(words: Sequence[Any], ends: int, line: _Line) -> str | None:
    """The one named by the words that end at ``ends``."""
    begins = ends
    while begins and (words[begins - 1].pos_ in ("ADJ", "NOUN", "PROPN", "DET", "NUM") or words[begins - 1].tag_ == "PRP$" or words[begins - 1].lower_ in ("one", "ones")):
        begins -= 1
        if words[begins].pos_ == "DET" or words[begins].tag_ == "PRP$":
            break
    found = _phrase(words, begins, line) if begins < ends else None
    return found[0] if found is not None and found[1] == ends else None


def _said_of(words: Sequence[Any], at: int, since: int, last: _Of | None, line: _Line) -> _Of | None:
    """Whoever the place said at ``at`` is said of. The words are gone back through to the verb it is said with, and what stands before that
    is whose it is; where a place was said since the verb, "behind Sam and in front of Tess", it is the same one again."""
    verb = next((place for place in range(at - 1, since - 1, -1) if words[place].pos_ in ("VERB", "AUX") and words[place].lower_ not in ("left",)), None)
    turned = any(one.dep_ == "neg" for one in words[(verb if verb is not None else since):at])
    if verb is None:
        return last if last is not None and any(one.dep_ == "cc" or one.text == "," for one in words[since:at]) else None
    ends = verb
    while ends and (words[ends - 1].pos_ in ("AUX", "PART", "ADV", "VERB") or words[ends - 1].dep_ == "neg"):
        ends -= 1
        turned = turned or words[ends].dep_ == "neg"
    if ends and words[ends - 1].tag_ in ("WP", "WDT") and ends > 1 + (words[ends - 2].text == ","):
        ends -= 1 + (words[ends - 2].text == ",")  # "Sue, who is taller than Raj"
    if not ends:
        # "Is Tom older than Raj?"
        found = _phrase(words, verb + 1, line, keep=False)
        return _Of(found[0], turned=turned) if found is not None and found[1] <= at else None
    if words[0].tag_ in ("WP", "WDT", "WP$", "WRB") and ends <= 4 or words[0].tag_ in ("WP", "WDT") and not since:
        return _Of(asked=True, turned=turned, single=any(one.tag_ == "NN" for one in words[1:ends]))
    name = _before(words, ends, line)
    return None if name is None else _Of(name, turned=turned)


def _one_of_two(words: Sequence[Any], line: _Line) -> tuple[str, int, tuple[str, str]] | None:
    """"Who is older, Tom or Raj?": the quality, its way, and the two."""
    at = next((place for place, one in enumerate(words) if one.text == ","), None)
    degree = next((one for one in words[:at or 0] if one.tag_ in ("JJR", "RBR")), None)
    if at is None or degree is None or (first := _phrase(words, at + 1, line, keep=False)) is None or first[1] >= len(words) or words[first[1]].lower_ != "or":
        return None
    second = _phrase(words, first[1] + 1, line, keep=False)
    return None if second is None else (*_measured(degree, line, 1), (first[0], second[0]))


def _from_to(words: Sequence[Any], line: _Line) -> tuple[str, int] | None:
    """The axis and the way of "from oldest to youngest", "from left to right"."""
    ends = []
    for small in ("from", "to"):
        at = next((place for place, one in enumerate(words) if one.lower_ == small and place + 1 < len(words)), None)
        if at is None:
            return None
        run = [one for one in words[at + 1:at + 4] if one.pos_ != "DET"]
        if run[0].tag_ in ("JJS", "RBS") and run[0].lower_ not in ("most", "least"):
            ends.append(_measured(run[0], line, 1))
        elif run[0].lower_ in ("most", "least") and len(run) > 1:
            ends.append(_measured(run[1], line, 1 if run[0].lower_ == "most" else -1))
        elif run[0].lower_ in _ENDS:
            ends.append(_ENDS[run[0].lower_])
        else:
            return None
    ways = _ways_of(line)
    if ways is None or ends[0][1] * ways.get(ends[0][0], 1) != -ends[1][1] * ways.get(ends[1][0], 1):
        return None
    line.axes.add(ends[0][0])
    return ends[0]


def _listed(words: Sequence[Any], line: _Line) -> None:
    """Take in how many there are and who, from a sentence that says no place: "Five birds sit on a branch: a robin, a crow…"."""
    for at, one in enumerate(words[:-1]):
        if (many := _number(one)) > 1 and next((word for word in words[at + 1:at + 4] if word.pos_ not in ("ADJ",)), one).tag_ in ("NNS", "NNPS"):
            line.many.add(many)
    at = 0
    while at < len(words):
        first = _phrase(words, at, line, keep=False)
        if first is not None and first[1] < len(words) and words[first[1]].lower_ in (",", "and"):
            at += 2 * len(_others(words, at, line, of_a_verb=True))
        at += 1


def _asks(sentence: Sequence[Any]) -> bool:
    return sentence[-1].text == "?" or sentence[-1].text in ('"', ")") and any(one.text == "?" for one in sentence[-2:])


def _ways_of(line: _Line) -> dict[str, int] | None:
    """Which way each axis runs along the one line, or None where they are more than one: left to right and also tall to short."""
    from core.language.what_a_word_measures import measured_by, measures

    axes = {axis for axis in line.axes if axis} - line.qualities
    if len(axes) + bool(line.qualities) > 1:
        return None
    ways = dict.fromkeys(axes, 1)
    if line.qualities:
        names = frozenset.intersection(*(frozenset(name for sense, _ in measures(word) for name in sense if len(name) > 2) for word in line.qualities))
        for word in line.qualities:
            if not (end := measured_by(word, names) if names else 0):
                return None
            ways[word] = end
    return ways


def _orders(line: _Line, ways: dict[str, int]) -> list[Places]:
    names = list(line.names)
    many = len(names)
    found = []
    for order in permutations(range(1, many + 1)):
        places = dict(zip(names, order, strict=True))
        if all(tie.holds(name, tie.way * ways.get(tie.axis, 1), places, many) != turned for name, tie, turned in line.told):
            found.append(places)
    return found


def _said(names: Sequence[str], line: _Line) -> str:
    said = [line.names[name] for name in names]
    said = [one[0].lower() + one[1:] if one.lower().startswith(("the ", "my ", "a ")) else one for one in said]
    text = said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"
    return f"{text[0].upper()}{text[1:]}."


def _answer(words: Sequence[Any], line: _Line, asked: Sequence[tuple[_Of, _Tie]]) -> str | None:  # noqa: PLR0911
    """What the question comes to in every order that is left."""
    lows = [one.lower_ for one in words]
    two = _one_of_two(words, line)
    along = _from_to(words, line) if "from" in lows and "to" in lows and not two and ("order" in lows or lows[0] in _PUT) else None
    if (ways := _ways_of(line)) is None or line.many and line.many != {len(line.names)} or not 2 <= len(line.names) <= _MOST:
        return None
    if line.proper and line.proper != set(line.names):
        return None  # a person and a thing do not stand in one line
    orders, many = _orders(line, ways), len(line.names)
    if not orders:
        return None
    if along is not None:
        way = along[1] * ways.get(along[0], 1)
        return _said(sorted(line.names, key=lambda name: -way * orders[0][name]), line) if len(orders) == 1 else None
    if two is not None:
        axis, way, names = two
        first = {min(names, key=lambda name: -way * ways.get(axis, 1) * places[name]) for places in orders if set(names) <= set(places)}
        return _said([first.pop()], line) if len(first) == 1 else None
    if len(asked) != 1 or asked[0][0].turned:
        return None
    of, tie = asked[0]
    way = tie.way * ways.get(tie.axis, 1)
    fits = {frozenset(name for name in places if name not in tie.others and tie.holds(name, way, places, many)) for places in orders}
    if of.name:
        held = {of.name in one for one in fits}
        return ("Yes." if held.pop() else "No.") if len(held) == 1 and of.name in line.names and words[0].pos_ in ("AUX", "VERB") else None
    if lows[:2] == ["how", "many"]:
        counts = {len(one) for one in fits}
        return f"{counts.pop()}." if len(counts) == 1 else None
    if "how" in lows or len(fits) != 1 or not (names := sorted(fits.pop(), key=list(line.names).index)) or len(names) > 1 and of.single:
        return None
    return _said(names, line)


_PUT = frozenset({"list", "rank", "arrange", "sort", "put", "order", "name", "give"})


def _parts(words: Sequence[Any], asks: bool) -> tuple[Sequence[Any], Sequence[Any]]:
    """What a sentence tells and what it asks: "If Tom is older than Sue, who is older?" does both."""
    if not asks:
        return words, []
    if words[0].lower_ not in ("if", "given", "suppose", "since", "when"):
        return [], words
    for at in range(len(words) - 2, 0, -1):
        if words[at].text == "," and (words[at + 1].tag_ in ("WP", "WDT", "WRB") or words[at + 1].pos_ in ("AUX", "VERB")):
            return words[1:at], words[at + 1:]
    return [], words


def _read(words: Sequence[Any], line: _Line, asks: bool) -> list[tuple[_Of, _Tie]] | None:
    """Take in what a run of words tells of places, or give back what it asks of them. None where something in it was not read that could matter."""
    asked: list[tuple[_Of, _Tie]] = []
    ties = list(_ties(words, line))
    if not asks and any(one.tag_ == "MD" or one.lower_ in ("if", "either", "unless", "or") for one in words):
        return None
    since, last = 0, None
    if not asks and any(tie is None for _, tie in ties):
        return None
    for word, tie in ties:
        if tie is None:
            continue
        at = word.i - words[0].i
        of = _said_of(words, at, since, last, line)
        since, last = at + 1, of
        if of is None or of.name in tie.others:
            if asks and "order" in {one.lower_ for one in words}:
                continue
            return None
        line.axes.add(tie.axis)
        if asks:
            asked.append((of, tie))
            continue
        turned = of.turned and tie.says != "as much"
        if of.asked or turned and tie.axis in line.qualities:
            return None  # "not taller" may be as tall
        line.told.append((of.name, tie, turned))
    if not asks and not ties:
        if any(one.tag_ in ("JJR", "RBR", "JJS", "RBS") for one in words):
            return None
        _listed(words, line)
        if words[0].pos_ == "PROPN" and (first := _phrase(words, 0, line, keep=False)) is not None:
            line.spoken_of.add(first[0])
    return asked


@functools.lru_cache(maxsize=8)
def asked_of_a_line(text: str) -> InALine | None:
    """What a question of places in a line comes to, or None where it asks something else or more than one order would do."""
    from core.cognition.who_is_spoken_of import sentences_by_their_marks
    from core.language.english_grammar import parse

    if len(text) > 2_000 or (document := parse(text)) is None:
        return None
    line, asked = _Line(), []
    for one in sentences_by_their_marks(document):
        sentence = [word for word in one if not word.is_space]
        if not any(word.is_alpha for word in sentence):
            continue
        asks = _asks(sentence) or sentence[0].lower_ in _PUT and sentence[0].tag_ == "VB"
        tells, wants = _parts(sentence, asks)
        if tells and _read(tells, line, False) is None or (wanted := _read(wants, line, True) if wants else []) is None:
            return None
        if wants:
            asked.append((sentence, wants, wanted))
    if not line.told or not asked or line.spoken_of - set(line.names):
        return None
    answers = []
    for sentence, wants, wanted in asked:
        if (answer := _answer(wants, line, wanted)) is None:
            return None
        last = sentence[-1]
        answers.append(((sentence[0].idx, last.idx + len(last.text)), answer))
    return InALine(tuple(answers), f"Every order of the {len(line.names)} that keeps to all that was told gives this.")
