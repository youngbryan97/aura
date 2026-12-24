"""What may be so of somebody, read from the words that say it: "is not a friend of Ana", "likes cats and hates dogs", "neither tall
nor late".

It is the half of a sentence that follows whom it is about (core/cognition/what_a_clause_claims.py reads the whole). It is taken apart at
its "and", "or" and "not", and what is left between them is kept as it was said. Where the words can be taken two ways, each is given.
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.cognition.where_one_stands import Line, stands, those_placed
from core.language.words_of_a_sentence import (
    ARTICLES,
    BESIDE,
    CARRIES_A_CLAIM,
    DENIES,
    EVERY,
    JOINS,
    MAY,
    NOT,
    WHO,
    Word,
    bare,
    does,
)
from core.reasoning.said_of_all import ANYBODY, both, either
from core.reasoning.what_is_said import TRUTHFUL

__all__ = ["DID", "WAS", "Of", "SaidOfSomebody", "each_way"]

#: What may be so of somebody, as a statement about ``ANYBODY``. None is what is so of everybody.
Of = Any

#: As many ways as one sentence is read before it is given up as unclear.
_WAYS = 8

#: What was so and what was done are kept under these words, apart from what is so.
WAS, DID = "was:", "did:"


def each_way(readings: Iterator[Any] | Sequence[Any]) -> list[Any]:
    """Each different reading once, and no more of them than are worth following."""
    kept: list[Any] = []
    for one in readings:
        if one not in kept:
            kept.append(one)
        if len(kept) >= _WAYS:
            break
    return kept


@dataclass(slots=True)
class SaidOfSomebody:
    """``said_so`` are the things said of somebody, as they are kept, and ``line`` is everyone the text puts in one order, where it
    does."""

    said_so: dict[str, tuple[Word, ...]] = field(default_factory=dict)
    line: Line | None = None

    def _who_is(self, words: Sequence[Word]) -> list[Of]:
        """What follows "everyone": nothing, "who is ...", or "in the room"."""
        if not words:
            return [None]
        if words[0].low in WHO:
            return self._goes_and(words[1:])
        return self._thing(words)

    def _what_is(self, words: Sequence[Word]) -> list[Of]:
        """What follows "whoever": the verb straight away."""
        return self._goes_and(words)

    def _goes_and(self, words: Sequence[Word]) -> list[Of]:
        """"is a friend of Ana and who is no friend of Ben"."""
        words = tuple(one for at, one in enumerate(words) if one.low not in WHO or not at or words[at - 1].low not in JOINS)
        return self.goes(words)

    def _sort(self, words: Sequence[Word]) -> list[Of]:
        """What makes one of a sort: "friend of Ana", "friend of Ana who is a cousin of Ben", "friend of Ana and every friend of Ben"."""
        words = bare(words)
        found = list(self.is_so(words))
        for at, one in enumerate(words[:-2]):
            if at and one.low in ("and", "or", "nor") and words[at + 1].low in EVERY | {"no"}:
                found += [either(first, second) for first in self._sort(words[:at]) for second in self._sort(words[at + 2:])]
        for at, one in enumerate(words):
            if at and one.low in WHO:
                found += [both(sort, more) for sort in self.is_so(words[:at]) for more in self._goes_and(words[at + 1:])]
        return each_way(found)

    def _each_sort(self, words: Sequence[Word]) -> list[Of]:
        for at, one in enumerate(words[:-2]):
            if at and one.low in JOINS and words[at + 1].low == "no":
                return each_way(either(first, second) for first in self._sort(words[:at]) for second in self._each_sort(words[at + 2:]))
        return self._sort(words)

    def goes(self, words: Sequence[Word]) -> list[Of]:
        """What a verb and what follows it say of somebody: "is not a friend of Ana", "likes cats and hates dogs"."""
        words = bare(words)
        if not words:
            return []
        found = list(self._one_verb(words))
        for at, one in enumerate(words):
            if 0 < at < len(words) - 1 and one.low in ("and", "but", "yet", "or") and words[at + 1].pos in ("AUX", "VERB"):
                make = either if one.low == "or" else both
                found += [make(first, second) for first in self.goes(words[:at]) for second in self.goes(words[at + 1:])]
        return each_way(found)

    def _one_verb(self, words: Sequence[Word]) -> list[Of]:
        verb, rest = words[0], list(words[1:])
        if verb.low in MAY:
            return []
        # What was so may be so no longer, and is kept as another thing than what is.
        then = functools.partial(_past, WAS if verb.root == "be" else DID) if verb.tag == "VBD" else (lambda one: one)
        turned = False
        while rest and (rest[0].low in DENIES - {"no"} or rest[0].low in BESIDE):
            turned ^= rest.pop(0).low in DENIES
        if verb.root == "be":
            return [then(one) for one in self.is_so([NOT, *rest] if turned else rest)]
        elif verb.root == "do" and rest and rest[0].pos in ("VERB", "AUX"):
            found = self.is_so(rest[1:]) if rest[0].root == "be" else self._where(rest[1:]) or self._as_said(rest)
        elif verb.pos in ("VERB", "AUX") or verb.tag.startswith("V"):
            if rest and rest[0].low == "no":
                turned ^= True
                rest = rest[1:]
            found = self._where(rest) or self._as_said([verb, *rest])
        else:
            return []
        return [then(["not", one] if turned else one) for one in found]

    def is_so(self, words: Sequence[Word]) -> list[Of]:
        """What may be so of somebody, taken apart at its "and", "or" and "not"."""
        words = bare(words)
        low = [one.low for one in words]
        if not words:
            return []
        if low[0] == "not":
            whole = [["not", one] for one in self.is_so(words[1:])]
            joined = next((at for at, one in enumerate(low) if at > 1 and one in ("or", "and", "but")), None)
            if joined is None:
                return whole
            # "Not a friend of Ana or not one of Ben" denies each by itself. "Not a friend of Ana or of Ben" can be meant both ways.
            return each_way([*self._apart(words), *(whole if not set(low[joined:]) & DENIES else ())])
        if low[0] == "no":
            return [["not", one] for one in self._thing(words[1:])]
        if low[0] == "neither":
            return [["not", one] for one in self._among(words[1:], {"nor", ","}, either)] if "nor" in low else []
        if low[0] == "none" and low[1:2] == ["of"] and (at := next((at for at, one in enumerate(low) if one == ":"), 0)):
            return [["not", one] for one in self.is_so(words[at + 1:])]
        if low[-3:] == [",", "or", "both"] or low[-2:] == ["or", "both"]:
            return self.is_so(words[:-2])
        if ":" in low and [one for one in low[:low.index(":")] if one not in ("at", "of", "the", "following")] in (["least", "one", "these"], ["one", "these"], ["least", "one"]):
            return self._among(words[low.index(":") + 1:], {"or", "and", ","}, either)
        if low[0] == "either" and "or" in low:
            return self._among(words[1:], {"or", ","}, either)
        if low[0] == "both" and "and" in low:
            return self._among(words[1:], {"and", ","}, both)
        return self._apart(words)

    def _among(self, words: Sequence[Word], joint: set[str], make: Callable[..., Of]) -> list[Of]:
        parts: list[list[Word]] = [[]]
        for one in words:
            if one.low in joint:
                parts.append([])
            else:
                parts[-1].append(one)
        ways: list[list[Of]] = [[]]
        for part in (part for part in parts if part):
            ways = [[*before, one] for before in ways for one in self.is_so(part)][:_WAYS]
        return each_way(make(*way) for way in ways if len(way) > 1)

    def _apart(self, words: Sequence[Word]) -> list[Of]:
        """Each way to take ``words`` as one thing, or as two joined, or as a list of them."""
        found = list(self._thing(words))
        if (listed := self._list(words)) is not None:
            return each_way([*found, *listed])
        for at, one in enumerate(words):
            if 0 < at < len(words) - 1 and one.low in ("and", "or", "but", "yet", "while"):
                make = either if one.low == "or" else both
                after = words[at + 1:]
                if all(word.pos == "PROPN" for word in after) and (of := max((place for place in range(at) if words[place].pos == "ADP"), default=0)):
                    # "A friend of Ben or Cal" is a friend of Ben or a friend of Cal.
                    after = (*words[max((place + 1 for place in range(of) if words[place].low in DENIES), default=0):of + 1], *after)
                second = self.is_so(after)
                found += [make(first, other) for first in (self.is_so(words[:at]) if second else ()) for other in second]
        return each_way(found)

    def _list(self, words: Sequence[Word]) -> list[Of] | None:
        """"A friend of Ana, a cousin of Ben, and an aunt of Cal"; None where ``words`` are no list."""
        low = [one.low for one in words]
        joins = {one for one in low if one in ("and", "or")}
        if "," not in low or len(joins) != 1 or low[-1] in (",", *joins) or low.index(",") > max(at for at, one in enumerate(low) if one in joins):
            return None
        return self._among(words, {",", *joins}, either if "or" in joins else both)

    def _thing(self, words: Sequence[Word]) -> list[Of]:
        """One thing said of somebody: where they stand among others, or whatever else it is, kept as it was said. Nothing where a word
        in it carries a claim."""
        return self._where(words) or self._as_said(words)

    def _where(self, words: Sequence[Word]) -> list[Of]:
        """Where somebody stands in the one order there is. "Under pressure" is no place in it."""
        stood = stands(bare(words), ANYBODY, self.line.kind) if self.line is not None else None
        return [stood] if stood is not None and self.line is not None and set(those_placed([stood])) <= {ANYBODY, *self.line.those} else []

    def _as_said(self, words: Sequence[Word]) -> list[Of]:
        words = tuple(one for one in bare(words) if one.low not in ARTICLES and one.low not in ("always", "also"))
        if not words or any(one.low in CARRIES_A_CLAIM or one.low in MAY or one.tag in ("JJR", "RBR", "JJS", "RBS") and one.text.islower()
                            for one in words):
            return []
        if any(does(one) for one in words[1:]):
            return []
        # A name alone says who somebody is, and that is another sort of claim.
        if not any(one.pos in ("NOUN", "ADJ", "VERB", "ADP", "ADV", "NUM") for one in words):
            return []
        if (honest := self._honest(words)) is not None:
            return [["so", ANYBODY, TRUTHFUL, honest]]
        kept = " ".join(one.root for one in words)
        self.said_so.setdefault(kept, words)
        return [["so", ANYBODY, kept, True]]

    @staticmethod
    def _honest(words: Sequence[Word]) -> bool | None:
        """Whether this is to tell the truth, or to lie."""
        roots = [one.root for one in words]
        if roots in (["tell", "truth"], ["be", "tell", "truth"], ["truthful"], ["honest"], ["truth", "teller"], ["truth", "-", "teller"]):
            return True
        return False if roots in (["lie"], ["liar"], ["tell", "lie"], ["untruthful"], ["dishonest"]) else None


def _past(how: str, claim: Of) -> Of:
    """``claim`` with everything it says put in the past, under ``how``."""
    if claim[0] == "so":
        return ["so", claim[1], f"{how} {claim[2]}", claim[3]]
    if claim[0] == "count":
        return ["count", [_past(how, one) for one in claim[1]], *claim[2:]]
    return [claim[0], *(_past(how, one) if isinstance(one, list) else one for one in claim[1:])]
