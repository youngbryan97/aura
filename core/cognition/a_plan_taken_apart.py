"""The lines of a plan that is asked for, each taken apart into places, lengths of time and hours."""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from core.language.times_of_day import times_in
from core.utils.english_cardinals import read_spoken_integer

#: What a unit of time is in minutes. A day is a unit of its own where days are what is counted.
_MINUTES = {"minute": 1, "min": 1, "hour": 60, "hr": 60}
_DAYS = {"day": 1, "night": 1, "week": 7}
_PARTS = {"half": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6, "tenth": 10}
_PART = r"(?:hal(?:f|ves)|thirds?|quarters?|fourths?|fifths?|sixths?|tenths?)"
_NUMBER = rf"(?:\d+(?:\.\d+)?|half an|(?:[a-z]+\s+)?{_PART}\s+of\s+an?|an?|[a-z]+(?:-[a-z]+)?)"
_LENGTH = re.compile(rf"\b({_NUMBER})[\s-]+(minute|min|hour|hr|day|night|week)s?\b(\s+and\s+a\s+half\b)?", re.IGNORECASE)
_BARE = re.compile(r"(?<![\w.:])\d+(?:\.\d+)?(?![\w:]|\.\d)")
#: A day by its place in a count of them: "day 3", "days 3 to 5".
_NUMBERED = re.compile(r"\bdays?\s+(\d+)(?:\s*(?:to|and|through|until|till|-|–)\s*(?:day\s+)?(\d+))?\b", re.IGNORECASE)
_RUNS_ON = re.compile(r"\s*(?:to|until|till|through|and|-|–|—)\s*", re.IGNORECASE)
_LEADS = re.compile(r"\b(?:from|between|during|on|for)\s*$", re.IGNORECASE)
_LABEL = re.compile(r"\s*[A-Z]{2,}\s*:\s*")


class _NotFollowedError(Exception):
    """Something in the text that bears on the plan and was not read."""


@dataclass(slots=True)
class _Thing:
    """One thing a sentence names: what kind it is, what it comes to, where it stands, and what leads up to it where it is a name."""

    kind: str
    what: Any
    at: tuple[int, int]
    led_by: str = ""


@dataclass(slots=True)
class _Line:
    """A sentence taken apart: the things it names, in order, and its words as her grammar reads them without the times."""

    span: tuple[int, int]
    said: str
    words: str = ""
    things: list[_Thing] = field(default_factory=list)
    heads: bool = False
    read: Any = None

    def of(self, kind: str) -> list[Any]:
        return [one.what for one in self.things if one.kind == kind]


def _with_names(sentence: str, names: dict[str, str]) -> str:
    for name in sorted(names, key=len, reverse=True):
        sentence = re.sub(rf"\b(?:[Tt]he\s+)?{re.escape(name)}(?![\w])", names[name], sentence)
    return sentence


def _count(words: str) -> Fraction | None:
    words = " ".join(words.lower().split())
    if words == "half an":
        return Fraction(1, 2)
    if words in ("a", "an"):
        return Fraction(1)
    if re.fullmatch(r"\d+(?:\.\d+)?", words):
        return Fraction(words)
    if part := re.fullmatch(rf"(?:(\w+)\s+)?({_PART})\s+of\s+an?", words):
        many = _count(part[1]) if part[1] else Fraction(1)
        return None if many is None else many / _PARTS[part[2].removesuffix("s").replace("halve", "half")]
    many = read_spoken_integer(words)
    return None if many is None else Fraction(many)


def _lengths(sentence: str) -> list[_Thing]:
    """The lengths of time in a sentence, in minutes or in days, and where they stand. "An hour and ten minutes" is one of them."""
    found: list[_Thing] = []
    for one in _LENGTH.finditer(sentence):
        many = _count(one[1])
        if many is None:
            if re.search(r"\bof\b", one[1]):
                raise _NotFollowedError("a part of a length that is not read")
            continue
        unit = one[2].lower()
        kind, size = ("minutes", _MINUTES[unit]) if unit in _MINUTES else ("length in days", _DAYS[unit])
        long = (many + (Fraction(1, 2) if one[3] else 0)) * size
        if long.denominator != 1:
            raise _NotFollowedError("a part of a minute or a day")
        if re.search(r"\bof\s+$", sentence[:one.start()]) and not re.search(r"\b(?:minimum|maximum|total|least|most)\s+of\s+$", sentence[:one.start()]):
            raise _NotFollowedError("a part of a length that is not read")
        if found and kind == "minutes" and found[-1].kind == kind and re.fullmatch(r"[\s,]*(?:and\s+)?", sentence[found[-1].at[1]:one.start()]):
            found[-1] = _Thing(kind, found[-1].what + int(long), (found[-1].at[0], one.end()))
            continue
        found.append(_Thing(kind, int(long), one.span()))
    return found


def _hours(sentence: str, taken: list[_Thing]) -> list[_Thing]:
    """The times of the day in a sentence, two that are the ends of one stretch taken together."""
    times = [one for one in times_in(sentence) if not any(low <= one.span[0] < high for low, high in (each.at for each in taken))]
    found, at = [], 0
    while at < len(times):
        one, other = times[at], times[at + 1] if at + 1 < len(times) else None
        if other is not None and _RUNS_ON.fullmatch(sentence[one.span[1]:other.span[0]]):
            if not one.minute < other.minute:
                raise _NotFollowedError("a stretch of time that ends before it begins")
            found.append(_Thing("hours", (one.minute, other.minute), (one.span[0], other.span[1])))
            at += 2
            continue
        if re.search(r"\b(?:after|before|by|until|till|since)\s*$", sentence[:one.span[0]], re.IGNORECASE):
            raise _NotFollowedError("a time with one end")
        found.append(_Thing("time", one.minute, one.span))
        at += 1
    return found


def _taken_apart(span: tuple[int, int], sentence: str, names: dict[str, str]) -> _Line:
    from core.language.english_grammar import parse

    line = _Line(span, sentence, heads=sentence.rstrip().endswith(":"))
    things = [_Thing("days", (int(one[1]), int(one[2] or one[1])), one.span()) for one in _NUMBERED.finditer(sentence)]
    things += _hours(sentence, things)
    clear = _blanked(sentence, things)
    long = _lengths(clear)
    clear = _blanked(clear, long)
    things += long
    things += [_Thing("number", int(float(one[0])), one.span()) for one in _BARE.finditer(clear)]
    things += [_Thing("number", many, one.span()) for one in re.finditer(r"\b[a-z]+(?:-[a-z]+)?\b", clear)
               if one[0] not in ("one", "zero") and (many := read_spoken_integer(one[0])) is not None]
    kept, last = [], 0
    for one in sorted((one for one in things if one.kind != "number"), key=lambda one: one.at):
        piece = sentence[last:one.at[0]]
        # A length goes on being said ("for a minimum of ..."); a time and a day leave with the word that leads up to them.
        is_long = one in long
        kept += [piece, "so long"] if is_long else [_LEADS.sub("", piece)]
        last = one.at[1]
    kept.append(sentence[last:])
    line.words = re.sub(r"\s+([,.;:?!])", r"\1", " ".join(" ".join(kept).split())).strip(" ,")
    known = _with_names(line.words, names)
    line.read = parse(known) if re.search(r"\w", known) else None
    whose = {stands: name for name, stands in names.items()}
    at = 0
    for word in line.read or ():
        if word.text not in whose:
            continue
        found = re.compile(rf"\b{re.escape(whose[word.text])}(?!\w)").search(sentence, at)
        if found is None:
            raise _NotFollowedError("a name that is not found again")
        at = found.end()
        # "Four European cities" names no place.
        if not (word.dep_ == "amod" and word.head.i > word.i and word.head.text not in whose):
            things.append(_Thing("name", word.text, found.span(), _is_led_by(word)))
    line.things = sorted(things, key=lambda one: one.at)
    return line


def _blanked(sentence: str, things: Iterable[_Thing]) -> str:
    gone = [one.at for one in things]
    return "".join(" " if any(low <= place < high for low, high in gone) else mark for place, mark in enumerate(sentence))


def _lines(text: str) -> Iterator[tuple[int, int]]:
    """Where each sentence and each line stands. A stop inside a time or a name ends none."""
    hidden = list(text)
    for one in times_in(text):
        for place in range(*one.span):
            if hidden[place] == ".":
                hidden[place] = "_"
    for one in re.finditer(r"[^\n]+", "".join(hidden)):
        for part in re.finditer(r".+?(?:[.?!;]+(?=\s|$)|$)", one[0]):
            low, high = one.start() + part.start(), one.start() + part.end()
            if label := _LABEL.match(text[low:high]):
                low += label.end()
            # "These towns have trains: Bath and York, York and Leeds." is a heading and what it heads.
            if (colon := re.search(r":\s+(?=(?:from\s+)?[A-Z])", text[low:high])) and re.search(r"[a-z]\s*$", text[low:low + colon.start()]) \
                    and len(re.findall(r"\b(?:and|to)\b", text[low + colon.end():high])) and not re.search(r"\d", text[low + colon.start():high]):
                yield low, low + colon.start() + 1
                low += colon.end()
            if re.search(r"\w", text[low:high]):
                yield low, high


def _is_led_by(word: Any) -> str:
    """The preposition a name is the object of, or "" where it is none's: "from" for both in "from Rome and Oslo"."""
    while word.dep_ in ("conj", "appos", "compound", "nmod"):
        word = word.head
    return word.head.lower_ if word.dep_ == "pobj" and word.head.dep_ == "prep" else ""


def _is_turned(line: _Line) -> bool:
    """Whether what a sentence says is denied, doubted or hangs on something."""
    return any(one.dep_ == "neg" or one.dep_ == "mark" and one.lower_ not in ("that", "to", "while", "as") or one.lower_ in ("no", "except", "unless", "if", "maybe", "perhaps", "without")
               or one.tag_ == "MD" and one.lower_ in ("might", "may", "could") for one in line.read or ())


def _is_of_going(line: _Line) -> bool:
    """Whether a line speaks of a way from one place to another: a journey, or what one goes by."""
    from core.language.what_a_word_names import names_a_kind_of

    return any(one.pos_ in ("NOUN", "PROPN") and any(names_a_kind_of(one.lemma_.lower(), kind) for kind in ("travel", "motion", "way", "distance", "conveyance", "transportation"))
               for one in line.read or ())


def _is_least(line: _Line, thing: _Thing) -> None:
    """A length is said as the least there may be, or outright. One that is said as the most is not read."""
    from core.language.quantity_relations import RELATIONS

    before = line.said[:thing.at[0]].lower().rstrip()
    if any(before.endswith(one) and sign[0] in ("<=", "<", ">") for one, sign in RELATIONS.items()) or re.search(r"\bmaximum(?:\s+of)?$", before):
        raise _NotFollowedError("a length that is not to be passed")
