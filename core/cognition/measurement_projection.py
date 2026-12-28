"""Transfer the exact row witness from word quantities to measured equations."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

import sympy as sp

from core.cognition.operations_on_measurements import _dimension
from core.cognition.sentences_about_amounts import _NotReadError
from core.cognition.stated_quantities import deduce_linear_value
from core.engineering.units import Dimension


def _rational(value: sp.Expr) -> Fraction:
    if not isinstance(value, sp.Rational) or max(int(value.p).bit_length(), int(value.q).bit_length()) > 256:
        raise _NotReadError("coefficient outside exact bounds")
    return Fraction(int(value.p), int(value.q))


def _affine(
    expression: sp.Expr, letters: tuple[sp.Symbol, ...], values: Mapping[sp.Symbol, sp.Rational],
) -> tuple[list[Fraction], Fraction]:
    """Extract the coordinates only after unit-bearing constants have been bound."""
    from sympy.solvers.solveset import NonlinearError

    try:
        matrix, right = sp.linear_eq_to_matrix([expression.xreplace(values)], letters)
    except NonlinearError as why:
        raise _NotReadError("nonlinear residual") from why
    return [_rational(item) for item in matrix], -_rational(right[0])


def _inferred(relations: Sequence[sp.Equality], dimensions: Mapping[sp.Symbol, Dimension]) -> dict[sp.Symbol, Dimension]:
    """Infer types by equating the units of every additive term in a row.

    Known multiplicative factors can give each letter a different dimension
    in the same equation. The scale requested by the question never supplies
    a missing fact.
    """
    labels = dict(dimensions)
    for _ in range(len(relations) + 1):
        before = len(labels)
        for row in relations:
            contributions = [term for side in (row.lhs, row.rhs) for term in sp.Add.make_args(side)]
            types = {_dimension(term, labels) for term in contributions if term.free_symbols <= labels.keys()}
            if len(types) > 1:
                raise _NotReadError("inhomogeneous premise")
            if not types:
                continue
            dimension = types.pop()
            for term in contributions:
                absent = term.free_symbols - labels.keys()
                if len(absent) != 1:
                    continue
                symbol, = absent
                power = term.as_powers_dict().get(symbol)
                if power not in (1, -1):
                    continue
                coefficient = term / symbol ** power
                if symbol not in coefficient.free_symbols:
                    labels[symbol] = (dimension / _dimension(coefficient, labels)) ** int(power)
        if len(labels) == before:
            break
    return labels


def measured_projection(
    rows: Sequence[sp.Equality], wanted: sp.Expr,
    values: dict[sp.Symbol, sp.Rational], dimensions: dict[sp.Symbol, Dimension],
) -> tuple[sp.Expr, dict[sp.Symbol, Dimension], dict[sp.Symbol, sp.Rational]]:
    """A fixed output can be proved even when some individual magnitudes vary.

    The same row space proves consistency and supplies a particular point.
    Preserve that point separately for replay against every original premise.
    """
    from core.reasoning.artifact_synthesis import _solve_linear_system

    labels = _inferred(rows, dimensions)
    unknowns = set().union(*(row.free_symbols for row in rows)) - values.keys()
    letters = tuple(sorted(unknowns, key=str))
    if not letters or not unknowns <= labels.keys():
        raise _NotReadError("unbound dimensions")
    matrix: list[list[Fraction]] = []
    right = []
    for row in rows:
        coefficients, constant = _affine(row.lhs - row.rhs, letters, values)
        matrix.append(coefficients)
        right.append(-constant)
    target, offset = _affine(wanted, letters, values)
    value, _, settled = deduce_linear_value(matrix, right, target, offset)
    if not settled:
        raise _NotReadError("the measurements leave the requested projection open")
    point = _solve_linear_system(matrix, right, len(letters))
    if point is None:
        raise _NotReadError("no joint assignment")
    witness = {**values, **{key: sp.Rational(num) for key, num in zip(letters, point, strict=True)}}
    if wanted.xreplace(witness) != sp.Rational(value):
        raise _NotReadError("the witness disagrees with the projection")
    return sp.Rational(value), labels, witness
