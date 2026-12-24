"""Where one stands among others, as a phrase says it: "older than Ben", "the second from the left", "last", "less expensive than tea".

Every such phrase gives a word for one end of an order, whether it is the way there or away from it, and either whom one is past on
that way or how many places one is from the end. The words are English's degrees of adjectives and adverbs, looked up by their endings
and opposites (core/language/what_a_word_names.py), and the few that give an order in space and time.

``["stands", who, word, way, rule]`` says so, with ``rule`` one of ``["past", other]``, ``["by", steps, other]`` and ``["nth", number]``.
``on_one_line`` puts the claims of a text in the places core/reasoning/what_is_said.py works with, where all are of one order.
"""
from __future__ import annotations

import functools
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["Line", "a_line_of", "ends_named", "on_one_line", "stands", "those_placed"]

_ORDINALS = {word: at for at, word in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), 1)}
#: Words that stand for the two ends of an order in time, rank or height, and the two of a line seen from the front.
_ENDS = (frozenset({"first", "before", "ahead", "earlier", "early", "above", "over", "top", "front"}),
         frozenset({"last", "after", "behind", "later", "late", "below", "under", "beneath", "bottom", "back", "end"}))
_SIDES = (frozenset({"left"}), frozenset({"right"}))
_BY_ONE = frozenset({"immediately", "directly", "just", "right"})
_PAST = frozenset({"before", "after", "above", "below", "behind", "under", "beneath", "over"})
_FROM = frozenset({"left", "right", "top", "bottom", "front", "back", "end"})


_COUNTS = {word: at for at, word in enumerate("two three four five six seven eight nine ten eleven twelve".split(), 2)}


@dataclass(frozen=True, slots=True)
class Line:
    """Everyone a text puts in one order, each by name with how it is spoken of, and the word for what they are."""

    those: dict[str, str]
    kind: str


def a_line_of(words: Sequence[Any]) -> Line | None:
    """Those told over in "there are three books: a red book, a blue book and a green one", as many as it says there are."""
    low = [one.low for one in words]
    colon = low.index(":") if ":" in low else 0
    number, at = next(((_COUNTS.get(one) or (int(one) if one.isdigit() else 0), at) for at, one in enumerate(low[:colon]) if one in _COUNTS or one.isdigit()), (0, 0))
    kind = next((one.root for one in words[at + 1:colon][::-1] if one.pos == "NOUN"), "")
    if not kind:
        return None
    parts: list[list[Any]] = [[]]
    for one in words[colon + 1:]:
        if one.low in (",", "and"):
            parts.append([])
        elif one.low == "-" or any(map(str.isalnum, one.text)):
            parts[-1].append(one)
    those = {}
    for part in (part for part in parts if part):
        named = part[1:] if part[0].low in ("a", "an", "the") else part
        if (who := _name(named)) is None:
            return None
        those[who] = " ".join([*(["the"] if named is not part else []), *(one.text for one in named)])
    return Line(those, kind) if len(those) == number else None


def _base(word: Any) -> str | None:
    """The one adjective or adverb a comparative or superlative is a degree of."""
    from core.language.what_a_word_names import degree_of

    if word.low in ("more", "most", "less", "least"):
        return None
    bases = degree_of(word.low) or frozenset()
    if word.root in bases:
        return word.root
    return min(bases, key=lambda one: (len(one), one)) if bases else None


def _ordinal(word: str) -> int | None:
    if word in _ORDINALS:
        return _ORDINALS[word]
    return int(word[:-2]) if word[-2:] in ("st", "nd", "rd", "th") and word[:-2].isdigit() else None


def stands(words: Sequence[Any], who: str, kind: str = "") -> list[Any] | None:
    """What ``words`` say of where ``who`` stands; None where they say no such thing, or more than that. ``kind`` is the word for what
    is put in order, and "the oldest book" says no more than "the oldest"."""
    words = [one for one in words if one.low not in ("a", "an", "the", "-", "–") and one.pos != "PUNCT"]
    if not words:
        return None
    low = [one.low for one in words]
    if "than" in low:
        return _than(words, low.index("than"), who)
    if (found := _past(words, low, who)) is not None:
        return found
    if low[0] == "in" and low[-1] in ("place", "position"):
        words, low = words[1:-1], low[1:-1]
    kept = [one for one in words if not kind or one.root != kind]
    return _nth(kept, [one.low for one in kept], who)


def _than(words: Sequence[Any], at: int, who: str) -> list[Any] | None:
    """"Older than Ben", "more expensive than tea"."""
    how, other = words[:at], _name(words[at + 1:])
    if other is None or not how:
        return None
    if how[0].low in ("more", "less") and len(how) == 2 and how[1].pos in ("ADJ", "ADV", "VERB"):
        return ["stands", who, how[1].low, 1 if how[0].low == "more" else -1, ["past", other]]
    if len(how) == 1 and (base := _base(how[0])) is not None:
        return ["stands", who, base, 1, ["past", other]]
    return None


def _past(words: Sequence[Any], low: Sequence[str], who: str) -> list[Any] | None:
    """"To the left of Ben", "ahead of Ben", "before Ben"."""
    near = low[0] in _BY_ONE and len(low) > 2 and low[1] != "of"
    at = int(near)
    if low[at] in ("to", "on"):
        at += 1
    way = low[at] if at < len(low) else ""
    if way in ("left", "right", "ahead") and low[at + 1:at + 2] == ["of"]:
        rest = words[at + 2:]
    elif way == "in" and low[at + 1:at + 3] == ["front", "of"]:
        way, rest = "ahead", words[at + 3:]
    elif way in _PAST:
        rest = words[at + 1:]
    else:
        return None
    other = _name(rest)
    return None if other is None else ["stands", who, way, 1, ["by", 1, other] if near else ["past", other]]


def _nth(words: Sequence[Any], low: Sequence[str], who: str) -> list[Any] | None:
    """"Oldest", "second oldest", "least expensive", "leftmost", "third from the left", "second to last", "last"."""
    if not words:
        return None
    number, at = (_ordinal(low[0]), 1) if len(low) > 1 and _ordinal(low[0]) else (1, 0)
    rest = low[at:]
    if low[:3] == ["next", "to", "last"] and len(low) == 3 or number > 1 and rest == ["to", "last"]:
        return ["stands", who, "last", 1, ["nth", max(2, number)]]
    if len(rest) == 2 and rest[0] == "from" and rest[1] in _FROM and at:
        return ["stands", who, rest[1], 1, ["nth", number]]
    if len(rest) == 2 and rest[0] in ("most", "least") and words[at + 1].pos in ("ADJ", "ADV", "VERB"):
        return ["stands", who, rest[1], 1 if rest[0] == "most" else -1, ["nth", number]]
    if rest in (["left", "most"], ["right", "most"], ["leftmost"], ["rightmost"], ["topmost"], ["bottommost"]):
        return ["stands", who, rest[0].removesuffix("most") or rest[0], 1, ["nth", number]]
    if len(rest) != 1:
        return None
    if rest[0] == "last":
        return ["stands", who, "last", 1, ["nth", number]]
    if not at and (alone := _ordinal(rest[0])) is not None:
        return ["stands", who, "first", 1, ["nth", alone]]
    # A grammar takes "youngest" in "third-youngest" for this and that. Its ending and WordNet say what it is.
    if rest[0].endswith("st") and (base := _base(words[at])) is not None:
        return ["stands", who, base, 1, ["nth", number]]
    return None


def _name(words: Sequence[Any]) -> str | None:
    """Who is named, where nothing else is said."""
    if not words or any(one.pos not in ("PROPN", "NOUN", "ADJ", "NUM", "X") and one.text.islower() for one in words):
        return None
    return " ".join(one.low.lower() for one in words)


# ── all of them in one order ─────────────────────────────────────────────────


@functools.lru_cache(maxsize=1024)
def _turn(word: str, other: str) -> int | None:
    """1 where both words are of one end of an order, -1 where they are of its two ends, None where nothing says they are of one order."""
    from core.language.what_a_word_names import opposites

    if word == other:
        return 1
    for one, two in (_ENDS, _SIDES):
        if {word, other} <= one | two:
            return 1 if (word in one) == (other in one) else -1
    return -1 if other in (opposites(word) or ()) or word in (opposites(other) or ()) else None


def _placed(claim: Any) -> Iterator[Any]:
    if claim[0] == "stands":
        yield claim
        return
    parts = claim[1] if claim[0] == "count" else claim[1:]
    for part in parts:
        if isinstance(part, (list, tuple)) and part:
            yield from _placed(part)


def those_placed(claims: Collection[Any]) -> list[str]:
    """Each one that a claim gives a place among others."""
    return list(dict.fromkeys(who for claim in claims for one in _placed(claim) for who in (one[1], *(one[4][-1:] if one[4][0] != "nth" else ()))))


def ends_named(claims: Collection[Any]) -> list[tuple[str, int]]:
    """The word each claim gives for an end of an order, and whether it is that end or the other."""
    return [(one[2], one[3]) for claim in claims for one in _placed(claim)]


def on_one_line(claims: Sequence[Any], places: int, of: tuple[str, int]) -> list[Any] | None:
    """``claims`` with where each one stands put as a place, 0 for the end that ``of`` names; None where one is not of that order."""
    said = [one for claim in claims for one in _placed(claim)]
    turns = {one[2]: _turn(of[0], one[2]) for one in said}
    if None in turns.values() or any(one[4][0] == "nth" and one[4][1] > places for one in said):
        return None

    def put(claim: Any) -> Any:
        if claim[0] != "stands":
            if claim[0] == "count":
                return ["count", [put(one) for one in claim[1]], *claim[2:]]
            return [claim[0], *(put(one) if isinstance(one, (list, tuple)) else one for one in claim[1:])]
        _, who, word, way, rule = claim
        toward = (turns[word] or 1) * way * of[1]
        if rule[0] == "nth":
            return ["place", [who], ["at", [rule[1] - 1 if toward > 0 else places - rule[1]]]]
        return ["place", [who, rule[-1]], ["some way", -toward] if rule[0] == "past" else ["by", -toward * rule[1]]]

    return [put(claim) for claim in claims]
