"""What follows from facts and from rules that may give way to one another: a policy and its exceptions, a game and its house rules.

A rule applies where each of its conditions has been shown. Two that apply and say opposite things of one matter are settled by
which was put before the other, and where neither was, nothing is shown of it. That something was not shown is not that it is
false: a condition "does not ..." needs it shown that it does not.

A condition nobody could settle ("works in healthcare", said of a dentist) is taken both ways. What comes out the same whichever way it
is taken does not hang on it, and anything else is left open.
"""
from __future__ import annotations

import itertools
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass

__all__ = ["Rule", "TooManyOpenError", "shown", "shown_whichever_way"]

Literal = tuple[Hashable, bool]
#: Past this many conditions nobody could settle, the ways of taking them are not gone through.
MOST_OPEN = 10


class TooManyOpenError(ValueError):
    """More conditions are unsettled than can be taken both ways, or the rules go round in a circle."""


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    conditions: tuple[Literal, ...]
    then: Literal


def shown(asked: Hashable, facts: Mapping[Hashable, bool], rules: Sequence[Rule], before: Collection[tuple[str, str]]) -> tuple[bool | None, frozenset[Hashable]]:
    """Whether ``asked`` is shown to be so, or not to be, or neither (None), and every matter that was looked at on the way."""
    first = _reaches(before)
    by_head: dict[Hashable, list[Rule]] = {}
    for rule in rules:
        by_head.setdefault(rule.then[0], []).append(rule)
    known: dict[Hashable, bool | None] = {}
    under_way: set[Hashable] = set()

    def of(matter: Hashable) -> bool | None:
        if matter in facts:
            known[matter] = facts[matter]
        if matter in known:
            return known[matter]
        if matter in under_way:
            raise TooManyOpenError("the rules go round in a circle")
        under_way.add(matter)
        sides: dict[bool, list[str]] = {True: [], False: []}
        for rule in by_head.get(matter, ()):
            if all([of(held) is so for held, so in rule.conditions]):
                sides[rule.then[1]].append(rule.name)
        under_way.discard(matter)
        known[matter] = next((side for side in (True, False) if sides[side] and all(
            any((mine, other) in first for mine in sides[side]) for other in sides[not side])), None)
        return known[matter]

    return of(asked), frozenset(known)


def shown_whichever_way(asked: Hashable, facts: Mapping[Hashable, bool], rules: Sequence[Rule], before: Collection[tuple[str, str]],
                        open_: Collection[Hashable]) -> tuple[bool | None, int]:
    """What is shown of ``asked`` however the ``open_`` conditions turn out, and how many of them it was looked at under."""
    unsettled = [one for one in open_ if one in shown(asked, facts, rules, before)[1]]
    # One that is looked at only once another holds comes to light when that one is taken to hold.
    while True:
        if len(unsettled) > MOST_OPEN:
            raise TooManyOpenError(f"{len(unsettled)} conditions are open")
        came, seen = set(), set(unsettled)
        for way in itertools.product((True, False), repeat=len(unsettled)):
            # Not shown is all that "no" comes to: the condition is not met.
            taken = {**facts, **{one: True for one, so in zip(unsettled, way, strict=True) if so}}
            verdict, looked = shown(asked, taken, rules, before)
            came.add(verdict)
            seen.update(one for one in open_ if one in looked)
        if seen == set(unsettled):
            break
        unsettled = sorted(seen, key=str)
    if len(came) != 1:
        raise TooManyOpenError("it hangs on a condition nobody settled")
    return came.pop(), len(unsettled)


def _reaches(before: Collection[tuple[str, str]]) -> frozenset[tuple[str, str]]:
    """``before`` carried through: what is put before a rule is put before whatever that one is put before."""
    whole = set(before)
    while more := {(a, d) for a, b in whole for c, d in whole if b == c} - whole:
        whole |= more
    return frozenset(whole)
