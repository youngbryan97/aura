"""Count zero crossings of a rational function with simple, one-sign residues."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def count_across_poles(letter: Any, equation: Any, required_nonzero: Sequence[Any]) -> int | None:
    """Partition the real line at the poles and use strict monotonicity.

    After normalizing the residues positive, every pole has left limit
    negative infinity and right limit positive infinity. A nonpositive
    linear slope makes the function strictly decreasing between poles.
    The sign of the linear term or constant gives both limits at infinity.
    """
    import sympy as sp

    if not isinstance(equation, sp.Eq) or len(required_nonzero) > 128:
        return None
    terms = (*sp.Add.make_args(equation.lhs), *sp.Add.make_args(-equation.rhs))
    if len(terms) > 132:
        return None

    def affine(expression: Any) -> tuple[Any, Any] | None:
        offset, variable = expression.as_independent(letter, as_Add=True)
        scale, rest = variable.as_coeff_Mul()
        if offset.is_Rational and scale.is_Rational and (variable == 0 or rest == letter):
            if all(max(int(value.p).bit_length(), int(value.q).bit_length()) <= 256 for value in (offset, scale)):
                return (sp.S.Zero if variable == 0 else scale), offset
        return None

    slope = constant = sp.S.Zero
    residues: dict[Any, Any] = {}
    for term in terms:
        if (linear := affine(term)) is not None:
            slope += linear[0]
            constant += linear[1]
            continue
        weight, reciprocal = term.as_coeff_Mul()
        if not weight.is_Rational or not reciprocal.is_Pow or reciprocal.exp != -1:
            return None
        linear = affine(reciprocal.base)
        if linear is None or linear[0] == 0:
            return None
        scale, offset = linear
        pole = -offset / scale
        residues[pole] = residues.get(pole, sp.S.Zero) + weight / scale

    if not residues:
        return None
    if all(weight < 0 for weight in residues.values()):
        residues = {pole: -weight for pole, weight in residues.items()}
        slope, constant = -slope, -constant
    if slope > 0 or any(weight <= 0 for weight in residues.values()):
        return None
    for divisor in required_nonzero:
        linear = affine(divisor)
        if linear is None:
            return None
        scale, offset = linear
        if (scale == 0 and offset == 0) or (scale != 0 and -offset / scale not in residues):
            return None

    left_crosses = slope < 0 or constant > 0
    right_crosses = slope < 0 or constant < 0
    return len(residues) - 1 + int(bool(left_crosses)) + int(bool(right_crosses))
