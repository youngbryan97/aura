"""What a sentence claims, whatever it is about, read by the words English joins and counts claims with.

"Whoever is a nephew of Ana and no friend of Ben is a cousin of Cal" says something of everybody. What an uncle or a friend is does
not matter to that: the words that carry it are a small closed set (every, no, some, only, if, unless, and, or, neither), beside the
verb. So a sentence is taken apart at those, and what is left between them is kept as it was said, one thing that may be so of
somebody. Nothing here knows any subject, and nothing is asked of a model.

A sentence is read whole or not at all. Where its words can be taken two ways ("A and B or C"), each way is given, and whoever asked
may answer only where they agree (core/cognition/what_plain_statements_come_to.py).
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any

from core.cognition.what_is_said_of_somebody import DID, WAS, Of, SaidOfSomebody, each_way
from core.language.words_of_a_sentence import (
    ARTICLES,
    BESIDE,
    CARRIES_A_CLAIM,
    DENIES,
    EVERY,
    EVERYBODY,
    JOINS,
    NOBODY,
    SOMEBODY,
    WHO,
    Word,
    bare,
    can_be_done,
    does,
    without_asides,
)
from core.reasoning.said_of_all import both, either, implied

__all__ = ["DID", "WAS", "Clauses"]

Claim = list[Any]


@functools.lru_cache(maxsize=1024)
def _opposite_of(word: str, other: str) -> bool:
    from core.language.what_a_word_names import opposites

    return other in (opposites(word) or ())


class Clauses(SaidOfSomebody):
    """The sentences of one text, each read for what it claims."""

    __slots__ = ()

    # ── a whole claim ──────────────────────────────────────────────────

    def claims(self, words: Sequence[Word]) -> list[Claim]:
        """Every way ``words`` can be taken as a claim, all of them read to the last word."""
        words = bare(without_asides(words))
        while words and words[0].low in ("and", "but", "that", "then", "so"):
            words = bare(words[1:])
        if len(words) < 2:
            return []
        for way in (self._whether_so, self._if, self._needed, self._only, self._there_is):
            if (found := way(words)) is not None:
                return found
        found = self._said_of(words)
        return found or self._joined(words)

    def _joined(self, words: Sequence[Word]) -> list[Claim]:
        """"Ana is tall and Ben is short": two claims in one sentence."""
        found = []
        for at, one in enumerate(words):
            if one.low in ("and", "but", "or", ";") and 1 < at < len(words) - 2:
                make = either if one.low == "or" else both
                found += [make(first, second) for first in self.claims(words[:at]) for second in self.claims(words[at + 1:])]
        return each_way(found)

    def _whether_so(self, words: Sequence[Word]) -> list[Claim] | None:
        """"It is not the case that ...", "it is false that ..."."""
        if words[0].low not in ("it", "that") or len(words) < 5 or words[1].root != "be":
            return None
        at = next((at for at, one in enumerate(words[:8]) if at > 1 and one.low == "that"), None)
        if at is None:
            return None
        says = [one for one in words[2:at] if one.low not in ARTICLES and one.low not in BESIDE]
        denied = sum(one.low in DENIES for one in says)
        meant = [one.low for one in says if one.low not in DENIES]
        if len(meant) != 1 or not (meant[0] in ("case", "true") or (false := _opposite_of("true", meant[0]))):
            return []
        denied += meant[0] not in ("case", "true") and false
        return [["not", claim] if denied % 2 else claim for claim in self.claims(words[at + 1:])]

    def _if(self, words: Sequence[Word]) -> list[Claim] | None:
        low = [one.low for one in words]
        if low[0] in ("if", "unless"):
            cuts = [at for at, one in enumerate(low) if one == "then"] or [at for at, one in enumerate(low) if one == ","]
            pairs = [(words[1:at], words[at + 1:]) for at in cuts]
            turned = low[0] == "unless"
        elif (at := next((at for at, one in enumerate(low) if one in ("if", "unless") and at > 1), None)) is not None:
            if low[at - 3:at] == ["if", "and", "only"] or low[at - 1] == "only":
                # "P only if Q" says that P does not hold without Q.
                head = words[:at - 1]
                pairs, turned = [(head, words[at + 1:])], False
            else:
                pairs, turned = [(words[at + 1:], words[:at])], low[at] == "unless"
        else:
            return None
        found = []
        for one, other in pairs:
            one, other = bare(one), bare(other)
            if one and other and one[0].low in SOMEBODY | {"anyone", "anybody", "anything"} and (goes := _of_the_same(other)):
                # "If somebody is late, they are fined" is said of everybody who is late.
                found += [["every", ["not", of] if turned else of, then] for of in self.goes(one[1:]) for then in self.goes(goes)]
            else:
                found += [implied(["not", given] if turned else given, then) for given in self.claims(one) for then in self.claims(other)]
        return each_way(found)

    def _needed(self, words: Sequence[Word]) -> list[Claim] | None:
        """"Being an uncle of Ana is necessary for not being a friend of Ben", and "sufficient", and "implies"."""
        def being(some: Sequence[Word]) -> list[Of] | None:
            some = bare(some)
            low = [one.low for one in some]
            turned = low[:1] == ["not"]
            low = low[turned:]
            at = 1 if low[:1] == ["being"] else 2 if low[:2] == ["to", "be"] else 0
            return [["not", one] if turned else one for one in self.is_so(some[at + turned:])] if at else None

        if being(words[:3]) is None:
            return None
        found = []
        for at, one in enumerate(words):
            if at < 2 or one.pos not in ("AUX", "VERB"):
                continue
            rest = [word for word in words[at + 1:] if word.low not in BESIDE]
            if one.root == "be" and rest and (stop := next((place for place, word in enumerate(rest[:5]) if word.low == "for"), None)):
                needed = {word.low for word in rest[:stop]}
                then, other = being(rest[stop + 1:]), being(words[:at])
                kinds = [kind for kind, said in (("necessary", {"necessary", "required", "needed"}), ("sufficient", {"sufficient", "enough"})) if needed & said]
                if then is None or other is None or not kinds or needed - {"necessary", "required", "needed", "sufficient", "enough", "and", "both"}:
                    continue
                found += [both(*((["every", second, first] if kind == "necessary" else ["every", first, second]) for kind in kinds))
                          for first in other for second in then]
            elif one.root in ("imply", "mean", "entail") and (then := being(rest)) is not None and (other := being(words[:at])) is not None:
                found += [["every", first, second] for first in other for second in then]
        return each_way(found)

    def _only(self, words: Sequence[Word]) -> list[Claim] | None:
        if words[0].low != "only":
            return None
        return each_way(["every", then, of] for of, then in self._subject_and_rest(words[1:], lambda some: self._sort(some)) if of is not None)

    def _there_is(self, words: Sequence[Word]) -> list[Claim] | None:
        """"There is somebody who is ...", "there is no friend of Ana who ..."."""
        if words[0].low != "there" or words[1].root not in ("be", "exist"):
            return None
        rest = list(words[2:])
        if not rest:
            return []
        none = rest[0].low in ("no", "nobody", "nothing", "not", "n't")
        if rest[0].low in ("not", "n't", "no", "a", "an", "some", "at"):
            rest = rest[3 if [one.low for one in rest[:3]] == ["at", "least", "one"] else 1:]
        if rest and rest[0].low in (SOMEBODY | NOBODY | {"one", "anyone", "anybody", "anything"}):
            rest = rest[1:]
            sorts = self._who_is(rest)
        else:
            sorts = self._sort(rest)
        return [["not", ["some", None, sort]] if none else ["some", None, sort] for sort in sorts if sort is not None]

    # ── of whom it is said ─────────────────────────────────────────────

    def _subject_and_rest(self, words: Sequence[Word], reads: Callable[[Sequence[Word]], list[Of]]) -> Iterator[tuple[Of, Of]]:
        """Each way ``words`` part into whom something is said of, read by ``reads``, and what is said, which begins with a verb."""
        found = False
        for parted in self._parted(words, reads):
            found = True
            yield parted
        if found:
            return
        # In "everybody who does not like tea drinks coffee" the grammar has taken "drinks" for a noun.
        for at, one in enumerate(words):
            if at and one.tag == "NNS" and one.text.islower() and can_be_done(one.root):
                yield from self._parted((*words[:at], replace(one, pos="VERB", tag="VBZ"), *words[at + 1:]), reads)

    def _parted(self, words: Sequence[Word], reads: Callable[[Sequence[Word]], list[Of]]) -> Iterator[tuple[Of, Of]]:
        for at, one in enumerate(words):
            if not one.text.islower():
                continue
            if one.pos in ("AUX", "VERB") and one.tag not in ("VBG", "VBN", "VB") or one.root in ("be", "do") and one.low not in ("being", "been", "be"):
                rest = self.goes(words[at:])
                for of in reads(words[:at]) if rest else ():
                    for then in rest:
                        yield of, then

    def _said_of(self, words: Sequence[Word]) -> list[Claim]:
        first, low = words[0].low, [one.low for one in words]
        turned = first == "not" and len(words) > 2 and low[1] in EVERY | EVERYBODY
        if turned:
            words, low, first = words[1:], low[1:], low[1]
        kind, rest, reads = "every", words[1:], self._sort
        if low[:3] == ["at", "least", "one"]:
            kind, rest = "some", words[3:]
        elif low[:2] == ["no", "one"]:
            kind, rest, reads = "no", words[2:], self._who_is
        elif first in EVERYBODY | NOBODY | SOMEBODY:
            kind = "every" if first in EVERYBODY else "no" if first in NOBODY else "some"
            reads = self._what_is if first in ("whoever", "whatever", "whichever") else self._who_is
        elif first in ("some", "no"):
            kind = first
            if kind == "no" and any(low[at:at + 2] in (["and", "no"], ["or", "no"], ["nor", "no"]) for at in range(1, len(low))):
                # "No friend of Ana and no friend of Ben" are two sorts, and what follows is denied of each.
                reads = self._each_sort
        elif first not in EVERY:
            return self._of_one(words)
        if rest and rest[0].low == "of":
            rest, reads = rest[1:], self._sort
        made = {"every": lambda of, then: ["every", of, then], "some": lambda of, then: ["some", of, then],
                "no": lambda of, then: ["every", of, ["not", then]]}[kind]
        found = [made(of, then) for of, then in self._subject_and_rest(rest, reads)]
        if first in SOMEBODY and len(low) > 1 and low[1] in WHO:
            # "Somebody who is late pays" is said of one, or of whoever is late.
            found += [["every", one[1], one[2]] for one in found]
        return each_way(["not", one] if turned else one for one in found)

    def _of_one(self, words: Sequence[Word]) -> list[Claim]:
        """What is said of one that is named, or of several named together."""
        found = []
        if not any(at and (one.pos in ("AUX", "VERB") or one.root == "be") for at, one in enumerate(words)):
            # "Clay lies": the grammar has taken the only verb for a noun.
            words = [replace(one, pos="VERB", tag="VBZ") if at and one.tag == "NNS" and one.text.islower() and can_be_done(one.root) else one
                     for at, one in enumerate(words)]
        for at, one in enumerate(words):
            if not at or one.pos not in ("AUX", "VERB") and one.root != "be" or (named := self._named(words[:at - (at > 1 and words[at - 1].low == "always")])) is None:
                continue  # what "always" holds is so
            names, make = named
            if one.root == "be" and (sort := self._a_kind(words[:at])) is not None:
                # "Cats are animals" is said of every cat. "Cats are quiet" is said of cats by and large, and is left.
                return each_way(["every", sort, then] for then in self.goes(words[at:])) if self._a_kind(words[at + 1:]) is not None else []
            if one.root in ("say", "claim", "state", "tell") and len(names) == 1:
                stated = [["says", names[0], claim] for claim in self.claims(words[at + 1:])]
                found += stated
                if stated:
                    continue
            found += [make(*(_of(then, name) for name in names)) for then in self.goes(words[at:])]
        return each_way(found)

    def _a_kind(self, words: Sequence[Word]) -> Of | None:
        """The kind a bare plural names: "cats", "red cars"."""
        words = bare(words)
        if not words or words[-1].tag != "NNS" or any(one.pos not in ("NOUN", "ADJ") or one.low in CARRIES_A_CLAIM for one in words):
            return None
        return next(iter(self._thing(words)), None)

    def _named(self, words: Sequence[Word]) -> tuple[list[str], Callable[..., Claim]] | None:
        """Who is named before the verb: "Ana", "the red valve", "Ana, Ben and Cal", "neither Ana nor Ben"."""
        low = [one.low for one in words]
        if any(one in CARRIES_A_CLAIM - JOINS - {",", "either", "neither", "both", "the"} for one in low) or not words or any(
                one is words[-1] and one.low in ARTICLES or does(one) or one.low in ("he", "she", "they", "him", "her", "them") for one in words):
            return None
        make, joint = both, {"and"}
        if low[0] == "neither":
            words, joint, make = words[1:], {"nor"}, lambda *each: both(*(["not", one] for one in each))
        elif low[0] == "either" or "or" in low:
            words, joint, make = words[low[0] == "either":], {"or"}, either
        elif low[0] == "both":
            words = words[1:]
        parts: list[list[Word]] = [[]]
        for one in words:
            if one.low in joint or one.low == ",":
                parts.append([])
            elif one.low in JOINS:
                return None
            else:
                parts[-1].append(one)
        if len(parts) > 1 and not joint & set(low):
            return None
        names = [" ".join(one.low.lower() for one in part if one.low not in ARTICLES) for part in parts if part]
        if not all(names) or not any(one.pos in ("PROPN", "NOUN", "PRON", "NUM", "ADJ", "X") for one in words):
            return None
        return names, make if len(names) > 1 or low[0] == "neither" else (lambda one: one)


def _of_the_same(words: Sequence[Word]) -> Sequence[Word]:
    """What is said, from its verb, of whoever was just spoken of: "they", "it", "that person"."""
    if words[0].low in ("they", "he", "she", "it"):
        return words[1:]
    return words[2:] if words[0].low in ("that", "this") and len(words) > 2 and words[1].root in ("thing", "person", "one", "man", "woman") else ()


def _of(then: Of, name: str) -> Claim:
    from core.reasoning.said_of_all import put_of

    return put_of(then, name)
