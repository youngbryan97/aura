"""Compose the arithmetic around numeric phrases using operator precedence.

The phrase reader supplies operands, including complete quantities and
written formulae. Here the same precedence applies regardless of how a
quantity was written. Postfix powers bind before products, products before
sums, and a comparative introduces the whole reference expression.
"""
from __future__ import annotations

from collections.abc import Iterator
from operator import add, mul, sub, truediv
from typing import TYPE_CHECKING, Any

from core.cognition.words_of_numbers import State, Way, is_value
from core.reasoning.numbers_that_fit import NoOneValueError
from core.reasoning.tex_and_its_words import _pow

if TYPE_CHECKING:
    from core.cognition.figures_and_sums import Figures

_COMPARISON, _SUM, _PRODUCT, _POWER, _POSTFIX = 1, 10, 20, 30, 40
_PREFIX = _PRODUCT + 1
_BINARY = {"plus": add, "minus": sub, "times": mul, "product": mul, "divide": truediv}
_COMPARATIVE = {"more": add, "greater": add, "less": sub, "fewer": sub}


def _operator(reader: Figures, at: int) -> tuple[str, int, int]:
    word = reader.word(at)
    low = word.low
    if low in ("plus", "minus"):
        return low, _SUM, at + 1
    if low == "times":
        return low, _PRODUCT, at + 1
    if low in ("divided", "multiplied") and reader.said(at + 1, "by"):
        return ("divide" if low == "divided" else "product"), _PRODUCT, at + 2
    if low in ("squared", "cubed"):
        return low, _POSTFIX, at + 1
    if low in ("percent", "%") or word.tag == "MATH" and word.tex.strip() in ("%", "\\%"):
        if reader.said(at + 1, "of"):
            return "percent of", _PRODUCT, at + 2
        return "percent", _POSTFIX, at + 1
    if reader.said(at, "raised", "to"):
        ends = at + 5 if reader.said(at + 2, "the", "power", "of") else at + 2
        return "power", _POWER, ends
    if low in _COMPARATIVE and reader.said(at + 1, "than"):
        return low, _COMPARISON, at + 2
    return "", -1, at


def follows_value(reader: Figures, at: int) -> bool:
    return _operator(reader, at)[1] >= _SUM


def _apply(kind: str, left: Any, right: Any, state: State) -> tuple[Any, State]:
    if kind == "divide":
        state = state.requiring_nonzero(right)
    if kind in ("plus", "minus") or kind in _COMPARATIVE:
        state = state.equal_dimensions(left, right)
    if kind in ("power", "percent of") and state.dimension_pairs is not None:
        import sympy as sp

        state = state.equal_dimensions(right if kind == "power" else left, sp.S.One)
    if kind in _BINARY:
        return _BINARY[kind](left, right), state
    if kind in _COMPARATIVE:
        return _COMPARATIVE[kind](right, left), state
    if kind == "percent of":
        return left * right / 100, state
    if getattr(left, "is_Matrix", False):
        return left ** right, state
    if right.is_nonpositive:
        state = state.requiring_nonzero(left)
    return _pow(left, right), state


def extend(reader: Figures, left: Any, at: int, state: State, *,
           minimum: int = 0, prefixes: bool = True) -> Iterator[Way]:
    """Continue a term. Inside an operand, consume all operators it owns."""
    kind, strength, start = _operator(reader, at) if is_value(left) else ("", -1, at)
    if strength < minimum:
        yield left, at, state
        return
    if prefixes:
        yield left, at, state
    if strength == _POSTFIX:
        if kind == "percent" and state.dimension_pairs is not None:
            import sympy as sp

            state = state.equal_dimensions(left, sp.S.One)
        value = left / 100 if kind == "percent" else left ** (2 if kind == "squared" else 3)
        yield from extend(reader, value, start, state, minimum=minimum, prefixes=prefixes)
        return
    # Power associates to the right. Products, sums and comparisons
    # associate to the left.
    limit = strength + int(kind != "power")
    for right, end, now in operand(reader, start, state, limit):
        try:
            value, after = _apply(kind, left, right, now)
        except (NoOneValueError, TypeError, ValueError, ZeroDivisionError):
            continue
        yield from extend(reader, value, end, after, minimum=minimum, prefixes=prefixes)


def operand(reader: Figures, at: int, state: State, minimum: int = _PREFIX) -> Iterator[Way]:
    for value, then, now in reader.one_number(at, state):
        if then > at:
            yield from extend(reader, value, then, now, minimum=minimum, prefixes=False)
