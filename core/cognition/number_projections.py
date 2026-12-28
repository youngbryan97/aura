"""Resolve shared arguments of operations before reducing their values."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from inspect import signature
from itertools import combinations, pairwise
from typing import Any

from core.cognition.words_of_numbers import State, Word, moved_to, operation_named
from core.reasoning.numbers_described import OPERATIONS, polynomial_division
from core.reasoning.numbers_that_fit import Things


def introduce(state: State, members: tuple[Any, ...], domain: Things, *, head: str = "") -> State | None:
    """Instantiate a description once per coordinate and its group relations once.

    A membership test and its symbolic premise must move together. Reusing
    the placeholder for either one makes it refer to a different variable.
    """
    import sympy as sp

    if (not members or domain.many not in (None, len(members)) or len(set(members)) != len(members)
            or any(not getattr(member, "is_Symbol", False) for member in members)):
        return None
    if domain.distinct and len(members) > 64:
        return None
    things = dict(state.things)
    rows = dict.fromkeys(state.relations)
    for member in members:
        if member in things:
            # A new description cannot supersede a previous restriction.
            return None
        local = {domain.letter: member}
        said = tuple(row.xreplace(local) for row in domain.said)
        things[member] = replace(
            domain, letter=member, many=None, in_a_row=False, distinct=False, said=said,
            tests=tuple(moved_to(test, domain.letter, member) for test in domain.tests),
        )
        for row in said:
            if row.free_symbols != {member}:
                rows[row] = None
    if domain.in_a_row:
        for left, right in pairwise(members):
            rows[sp.Eq(right, left + domain.stride, evaluate=False)] = None
    if domain.distinct and not domain.in_a_row:
        for left, right in combinations(members, 2):
            rows[sp.Ne(left, right, evaluate=False)] = None
    name = head or ("integer" if domain.whole else "number")
    return replace(state, things=things, relations=tuple(rows), spoken=(*state.spoken, (name, members)))


def operation_domain(state: State, name: str, operands: Sequence[Any]) -> State:
    """Record the partial operations before algebra simplifies them."""
    if state.dimension_pairs is not None and name in ("sum", "difference", "mean", "median", "mode", "range"):
        for left, right in pairwise(operands):
            state = state.equal_dimensions(left, right)
    if name == "reciprocal":
        return state.requiring_nonzero(*operands)
    if name in ("ratio", "quotient") and len(operands) == 2:
        if name == "quotient" and polynomial_division(*operands):
            return state
        return state.requiring_nonzero(operands[1])
    return state


def unary(name: str) -> bool:
    """Only unary functions distribute over a plural head.

    An argument failing a domain check is never evidence for a different arity.
    """
    arity = signature(OPERATIONS[name])
    try:
        arity.bind(None)
    except TypeError:
        return False
    try:
        arity.bind(None, None)
    except TypeError:
        return True
    return False


def group_referent(state: State, values: Sequence[Any]) -> State:
    """A list of named quantities or exact constants introduces a plural antecedent.

    Never create a group by extracting the free symbols of an expression.
    That would lose both argument boundaries and the order of mention.
    """
    if len(values) < 2 or not all(getattr(value, "is_Symbol", False) or
                                  getattr(value, "is_Rational", False) for value in values):
        return state
    if state.spoken and state.spoken[-1][1] == tuple(values):
        return state
    return replace(state, spoken=(*state.spoken, ("number", tuple(values))))


def coordinated_heads(words: Sequence[Word], start: int, *, possessed: bool = False) -> Iterator[tuple[tuple[str, ...], int]]:
    """Read the maximal coordination with one right-hand complement.

    Parse a sequence of complete operation names. The final conjunction
    distinguishes a list from an incidental comma or a second clause.
    """
    names: list[str] = []
    joined = False
    for i in range(start, min(len(words), start + 32)):
        word = words[i]
        if word.low == "the" and i == start and names and words[i-1].tag != "DT":
            start += 1
            continue
        boundary = word.tag in ("VB", "VBP", "VBZ", "MD", "VBD") and joined and i > start if possessed else word.low == "of"
        if not boundary and word.low not in (",", "and"):
            if word.tag not in ("JJ", "JJS", "JJR", "NN", "NNP", "NNS", "VB", "VBP", "VBZ"):
                return
            continue
        if word.low == "and" and i == start and names and words[i-1].low == ",":
            joined, start = True, i + 1
            continue
        if i == start or joined != boundary:
            return
        name = operation_named("_".join([*(part.low for part in words[start:i-1]), words[i-1].lemma]))
        if not name:
            return
        names.append(name)
        if boundary:
            yield tuple(names), i if possessed else i + 1
            return
        joined, start = word.low == "and", i + 1
