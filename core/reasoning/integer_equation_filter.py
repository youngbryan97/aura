"""Exact rejection of integer candidates before symbolic replay."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

_Evaluation = Callable[[tuple[int, ...]], int]


def _compile(term: Any, slots: dict[Any, int]) -> _Evaluation | None:
    """Translate a small integer ring expression without expansion or generated code."""
    import sympy as sp

    if term in slots:
        return lambda point: point[slots[term]]
    if isinstance(term, sp.Integer):
        value = int(term)
        return lambda point: value
    if isinstance(term, (sp.Add, sp.Mul)):
        children = [_compile(child, slots) for child in term.args]
        if None not in children:
            combine = sum if isinstance(term, sp.Add) else math.prod
            return lambda point: combine(f(point) for f in children)
    elif isinstance(term, sp.Pow) and isinstance(term.exp, sp.Integer) and 1 <= term.exp <= 32:
        if (base := _compile(term.base, slots)) is not None:
            power = int(term.exp)
            return lambda point: base(point) ** power
    return None


def integer_equation_filter(axes: Sequence[Any], equations: Sequence[Any]) -> Callable[[tuple[int, ...]], bool] | None:
    """Necessary equalities only. A survivor still needs every original predicate."""
    import sympy as sp

    from core.reasoning.numbers_that_fit import NoOneValueError, _bounded_substitution

    slots = {axis: i for i, axis in enumerate(axes)}
    checks = []
    for row in equations:
        if not isinstance(row, sp.Eq) or not row.free_symbols <= slots.keys():
            continue
        try:
            _bounded_substitution(row)
        except NoOneValueError:
            continue
        left, right = _compile(row.lhs, slots), _compile(row.rhs, slots)
        if left is not None and right is not None:
            checks.append((left, right))
    if not checks:
        return None
    return lambda point: all(a(point) == b(point) for a, b in checks)
