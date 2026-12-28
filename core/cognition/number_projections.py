"""Resolve shared arguments of operations before reducing their values."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from inspect import signature
from typing import Any

from core.cognition.words_of_numbers import State, Word, operation_named
from core.reasoning.numbers_described import OPERATIONS, polynomial_division


def operation_domain(state: State, name: str, operands: Sequence[Any]) -> State:
    """Record the partial operations before algebra simplifies them."""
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
    """A list of named quantities introduces a plural antecedent.

    Never create a group by extracting the free symbols of an expression.
    That would lose both argument boundaries and the order of mention.
    """
    if len(values) < 2 or not all(getattr(value, "is_Symbol", False) for value in values):
        return state
    if len(set(values)) != len(values) or (state.spoken and state.spoken[-1][1] == tuple(values)):
        return state
    return replace(state, spoken=(*state.spoken, ("number", tuple(values))))


def coordinated_heads(words: Sequence[Word], start: int) -> Iterator[tuple[tuple[str, ...], int]]:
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
        if word.low not in (",", "and", "of"):
            if word.tag not in ("JJ", "JJS", "JJR", "NN", "NNP", "NNS", "VB", "VBP", "VBZ"):
                return
            continue
        if word.low == "and" and i == start and names and words[i-1].low == ",":
            joined, start = True, i + 1
            continue
        if i == start or (joined and word.low != "of") or (word.low == "of" and not joined):
            return
        name = operation_named("_".join([*(part.low for part in words[start:i-1]), words[i-1].lemma]))
        if not name:
            return
        names.append(name)
        if word.low == "of":
            yield tuple(names), i + 1
            return
        joined, start = word.low == "and", i + 1
