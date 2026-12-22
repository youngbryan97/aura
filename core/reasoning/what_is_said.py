"""Statements about some individuals as a constraint problem: what has to be so where all of them hold.

A statement is one of these, as plain data, so that it can be put to a process of its own and read back in a receipt:

- ``["so", who, what, true]``: something is so of one of them, or is not.
- ``["one", who, other, true]``: two descriptions are of one individual, or are not.
- ``["place", [who, ...], rule]``: a rule on where some of them stand in the order, the places counted from 0.
- ``["count", [statement, ...], least, most]``: from ``least`` to ``most`` of these hold.
- ``["says", who, statement]``: one of them claims it, which is so just where whoever claims it is truthful.
- ``["not", statement]``.

A rule of place is ``["beside"]``, ``["by", steps]`` (the first is that many places on from the second; fewer than none is before
it), ``["some way", 1 or -1]`` (after it or before it), ``["between", "next to both" | "in that order" | "either way"]``, or
``["at", [place, ...]]``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = ["NOT_SETTLED", "TRUTHFUL", "Statements", "is_a_statement", "what_follows"]

NOT_SETTLED = "not settled by what is given"
#: What is so of whoever claims only what is so.
TRUTHFUL = "truthful"
_BETWEEN: dict[str, Callable[[int, int, int], bool]] = {
    "next to both": lambda a, b, c: abs(a - b) == 1 == abs(a - c) and b != c,
    "in that order": lambda a, b, c: b < a < c,
    "either way": lambda a, b, c: min(b, c) < a < max(b, c),
}


def is_a_statement(one: Any) -> bool:
    """Whether ``one`` is in the form above."""
    if not isinstance(one, (list, tuple)) or not one:
        return False
    kind, *rest = one
    if kind in ("so", "one"):
        return len(rest) == 3 and all(isinstance(word, str) and word for word in rest[:2]) and isinstance(rest[2], bool)
    if kind == "not":
        return len(rest) == 1 and is_a_statement(rest[0])
    if kind == "says":
        return len(rest) == 2 and isinstance(rest[0], str) and is_a_statement(rest[1])
    if kind == "count":
        return (len(rest) == 3 and isinstance(rest[0], (list, tuple)) and bool(rest[0]) and all(map(is_a_statement, rest[0]))
                and all(type(bound) is int for bound in rest[1:]))
    if kind != "place" or len(rest) != 2 or not all(isinstance(who, str) for who in rest[0]) or not rest[1]:
        return False
    rule, *how = rest[1]
    return (len(rest[0]), rule, len(how)) in {(2, "beside", 0), (2, "by", 1), (2, "some way", 1), (3, "between", 1), (1, "at", 1)} and (
        rule != "between" or how[0] in _BETWEEN)


class Statements:
    """The statements worked as one problem. ``places`` is how many places there are, 0 where nothing stands in an order."""

    def __init__(self, claims: Sequence[Any], *, places: int = 0, ring: bool = False, apart: Sequence[Sequence[str]] = (),
                 within_s: float = 10.0) -> None:
        self.places, self.ring, self.within_s = places or max(map(len, apart), default=0), ring, within_s
        self.same: dict[str, str] = {}
        for claim in claims:
            if claim[0] == "one" and claim[3] and (one := self.who(claim[1])) != (other := self.who(claim[2])):
                self.same[one] = other
        #: What is so of one just where something is so of another, or just where it is not: of what, and whether it is turned.
        self.tied: dict[str, tuple[str, bool]] = {}
        self.at_odds = False
        self.domains: dict[str, tuple[int, ...]] = {}
        # Every tie first: a rule names its facts by what they are tied to.
        rest = [claim for claim in claims if not (claim[0] == "one" and claim[3] or self._tie(claim))]
        self.rules = [self._rule(claim) for claim in rest]
        self.apart = apart
        # Whoever is in a list stands somewhere though nothing else is said of them, and the rest of the list stand elsewhere.
        for one in (one for listed in apart for one in listed):
            self.stands(one)

    def who(self, name: str) -> str:
        while name in self.same:
            name = self.same[name]
        return name

    def stands(self, who: str) -> str:
        return self._variable(f"where {self.who(who)}", self.places)

    def _variable(self, name: str, values: int) -> str:
        self.domains.setdefault(name, tuple(range(values)))
        return name

    def _root(self, fact: str) -> tuple[str, bool]:
        turned = False
        while fact in self.tied:
            fact, more = self.tied[fact]
            turned ^= more
        return fact, turned

    def _tie(self, claim: Sequence[Any]) -> bool:
        """Whether ``claim`` only ties one fact to another, which leaves one of them to find: "Bo says Cal lies"."""
        if claim[0] != "says" or claim[2][0] != "so":
            return False
        _, who, what, wanted = claim[2]
        one, turned = self._root(f"{self.who(claim[1])}: {TRUTHFUL}")
        other, also = self._root(f"{self.who(who)}: {what}")
        turned ^= also ^ (not wanted)
        if one != other:
            self.tied[one] = other, turned
        elif turned:
            self.at_odds = True
        return True

    def _fact(self, who: str, what: str) -> tuple[str, bool]:
        fact, turned = self._root(f"{self.who(who)}: {what}")
        return self._variable(fact, 2), turned

    def _rule(self, claim: Sequence[Any]) -> tuple[tuple[str, ...], Callable[..., bool]]:
        kind = claim[0]
        if kind == "so":
            _, who, what, wanted = claim
            fact, turned = self._fact(who, what)
            return (fact,), lambda value: bool(value) ^ turned == wanted
        if kind == "one":
            _, first, second, wanted = claim
            return (self.stands(first), self.stands(second)), lambda a, b: (a == b) == wanted
        if kind == "place":
            return tuple(self.stands(who) for who in claim[1]), self._of_place(claim[2])
        if kind == "not":
            scope, holds = self._rule(claim[1])
            return scope, lambda *values: not holds(*values)
        if kind == "says":
            scope, holds = self._rule(claim[2])
            fact, turned = self._fact(claim[1], TRUTHFUL)
            return (fact, *scope), lambda honest, *values: bool(honest) ^ turned == holds(*values)
        parts = [self._rule(one) for one in claim[1]]
        least, most = claim[2:]

        def counted(*values: int) -> bool:
            held = at = 0
            for names, holds in parts:
                held += bool(holds(*values[at:at + len(names)]))
                at += len(names)
            return least <= held <= most

        return tuple(name for names, _ in parts for name in names), counted

    def _of_place(self, rule: Sequence[Any]) -> Callable[..., bool]:
        kind, of = rule[0], self.places
        if kind == "beside":
            return lambda a, b: abs(a - b) == 1 or self.ring and abs(a - b) == of - 1
        if kind == "by":
            steps = rule[1]
            return (lambda a, b: (a - b) % of == steps % of) if self.ring else (lambda a, b: a - b == steps)
        if kind == "some way":
            return lambda a, b: (a - b) * rule[1] > 0
        return _BETWEEN[rule[1]] if kind == "between" else lambda a: a in rule[1]

    def a_way(self, *also: Any) -> dict[str, int] | None:
        """One way for every statement, and ``also``, to hold; None where there is none. TimeoutError where it was not found out."""
        from core.reasoning.mechanisms import solve_constraints

        if self.at_odds:
            return None
        rules = [*self.rules, *(self._rule(one) for one in also)]
        groups = []
        for listed in self.apart:
            who = {self.who(one) for one in listed}
            if len(who) < len(listed):
                return None
            groups.append(sorted(f"where {one}" for one in who))
        found = solve_constraints(dict(self.domains), rules, all_different=groups, limit=1, seconds=self.within_s)
        return found[0] if found else None

    def whether(self, claim: Any) -> str | None:
        """Whether ``claim`` has to be so: "yes", "no" or ``NOT_SETTLED``. None where the statements cannot all hold."""
        holds, fails = self.a_way(claim), self.a_way(["not", claim])
        if holds is None and fails is None:
            return None
        return "yes" if fails is None else "no" if holds is None else NOT_SETTLED

    def where(self, who: str) -> str | None:
        """The place ``who`` has to stand at, counted from 1, or ``NOT_SETTLED``. None where the statements cannot all hold."""
        name = self.stands(who)
        first = self.a_way()
        if first is None:
            return None
        elsewhere = [place for place in range(self.places) if place != first[name]]
        return str(first[name] + 1) if self.a_way(["place", [who], ["at", elsewhere]]) is None else NOT_SETTLED


def what_follows(given: Mapping[str, Any]) -> list[list[str] | None]:
    """The answers to each question ``given`` asks: for each of its parts whether its statement has to hold, or where whoever it
    names has to stand. None for a question that is left open: the statements cannot all hold, or one part of it is not settled
    by those that were read and others were not."""
    statements = Statements(given["claims"], places=given["places"], ring=given["ring"], apart=given["apart"],
                            within_s=float(given.get("within_s", 10.0)))
    came_to: list[list[str] | None] = []
    for question in given["asked"]:
        found = [statements.where(part["who"]) if part["who"] else statements.whether(part["statement"]) for part in question["parts"]]
        left_open = None in found or NOT_SETTLED in found and not given["all_read"]
        came_to.append(None if left_open else [str(one) for one in found])
    return came_to
