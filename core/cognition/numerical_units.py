"""Check and replay dimensioned systems of rational equations.

The equation supplies the relationship. A letter acquires its dimension
from the other quantities in its equation. The requested unit has no vote
in deciding that dimension or which letter should be solved for.
"""
from __future__ import annotations

import sympy as sp

from core.cognition.operations_on_measurements import _dimension
from core.cognition.sentences_about_amounts import _NotReadError
from core.cognition.words_of_numbers import State
from core.engineering.units import Dimension, rational_unit_scale
from core.reasoning.mathematics_in_tex import read_with_occurrences


def _check_operands(formulas: tuple[str, ...], dimensions: dict[sp.Symbol, Dimension],
                    values: dict[sp.Symbol, sp.Rational]) -> None:
    """Replay source operations with distinct operands, before using simplifications."""
    for formula in formulas:
        parsed, names = read_with_occurrences(formula)
        labels = {alias: dimensions[owner] for alias, owner in names.items()}
        bindings = {alias: values[owner] for alias, owner in names.items()}
        if any(divisor.xreplace(bindings).is_zero is not False for divisor in parsed.denominators):
            raise _NotReadError("a divisor vanished before simplification")
        for expression in parsed.statements:
            if isinstance(expression, sp.Eq):
                if _dimension(expression.lhs, labels) != _dimension(expression.rhs, labels):
                    raise _NotReadError("source equation has inconsistent dimensions")
            elif isinstance(expression, sp.Expr):
                _dimension(expression, labels)
            else:
                raise _NotReadError("unsupported source relation")


def _isolated(row: sp.Equality, unknown: sp.Symbol, values: dict[sp.Symbol, sp.Rational],
              dimensions: dict[sp.Symbol, Dimension]) -> tuple[sp.Rational, Dimension]:
    """Collect each degree of a single unknown and derive its SI exponents.

    In A*x + B = 0 the dimension of x is [B]/[A]. A quotient in a
    premise may put x in the denominator. The original equation and its
    divisors must still hold at the resulting point.
    """
    terms = []
    for side, sign in ((row.lhs, 1), (row.rhs, -1)):
        for term in sp.Add.make_args(side):
            power = term.as_powers_dict().get(unknown, sp.S.Zero)
            if power not in (-1, 0, 1):
                raise _NotReadError("nonlinear or ambiguous measurement")
            part = sign * term / unknown**power
            if unknown in part.free_symbols:
                raise _NotReadError("unresolved factor")
            terms.append((int(power), part, _dimension(part, dimensions)))
    exponents = sorted({power for power, _, _ in terms})
    if len(exponents) != 2 or exponents[1] != exponents[0] + 1:
        raise _NotReadError("expected two adjacent degrees")
    coefficients = []
    types = []
    for degree in exponents:
        same = {dimension for power, _, dimension in terms if power == degree}
        if len(same) != 1:
            raise _NotReadError("incompatible terms")
        types.append(same.pop())
        coefficients.append(sum(part.xreplace(values) for power, part, _ in terms if power == degree))
    if coefficients[1] == 0:
        raise _NotReadError("the linear coefficient vanished")
    result = -coefficients[0] / coefficients[1]
    if not isinstance(result, sp.Rational):
        raise _NotReadError("no exact rational value")
    return result, types[0] / types[1]


def checked_quantity(state: State, measured: dict[sp.Symbol, tuple[sp.Rational, Dimension]], target: str,
                     formulas: tuple[str, ...]) -> sp.Rational:
    """An elimination trace proves uniqueness. Direct replay establishes feasibility."""
    if (not state.asked or state.asked[0] != "value" or state.earlier or state.form or state.tests or state.things
            or state.units or state.figures or state.functions or state.row or state.division or len(state.relations) > 14):
        raise _NotReadError("unsupported measurement question")
    wanted = state.asked[1]
    if not isinstance(wanted, sp.Expr) or not wanted.free_symbols or not all(isinstance(row, sp.Equality) for row in state.relations):
        raise _NotReadError("expected a scalar projection of equations")
    symbols = set(wanted.free_symbols)
    obligations = state.dimension_pairs or ()
    if len(obligations) > 32 or any(not isinstance(e, sp.Expr) or e.count_ops() > 32
                                   for pair in obligations for e in pair):
        raise _NotReadError("source operations exceed proof bounds")
    operands = [left.free_symbols | right.free_symbols for left, right in obligations]
    symbols.update(*operands)
    remaining = list(state.relations)
    for row in remaining:
        if row.count_ops() > 26:
            raise _NotReadError("equation exceeds proof bounds")
        symbols.update(row.free_symbols)
    if len(symbols) > 18 or not measured.keys() <= symbols or wanted.count_ops() > 32:
        raise _NotReadError("measurements outside the system")
    # A disconnected equation may be an unread part of the request.
    connected = set(wanted.free_symbols)
    groups = [*(row.free_symbols for row in remaining), *operands]
    for _ in groups:
        for group in groups:
            if connected & group:
                connected.update(group)
    if connected != symbols:
        raise _NotReadError("disconnected measurement")
    values = {key: number for key, (number, _) in measured.items()}
    dimensions = {key: unit for key, (_, unit) in measured.items()}
    projected = None
    while symbols - values.keys():
        for row in remaining:
            missing = row.free_symbols - values.keys()
            if len(missing) == 1:
                letter, = missing
                value, dimension = _isolated(row, letter, values, dimensions)
                if max(int(value.p).bit_length(), int(value.q).bit_length()) > 256:
                    raise _NotReadError("magnitude exceeds bit budget")
                values[letter], dimensions[letter] = value, dimension
                remaining.remove(row)
                break
        else:
            from core.cognition.measurement_projection import measured_projection

            if state.required_nonzero:
                raise _NotReadError("the residual system also requires a domain proof")
            projected, dimensions, values = measured_projection(remaining, wanted, values, dimensions)
    _check_operands(formulas, dimensions, values)
    if any(_dimension(left, dimensions) != _dimension(right, dimensions) for left, right in obligations):
        raise _NotReadError("source operations have incompatible dimensions")
    for row in state.relations:
        if _dimension(row.lhs, dimensions) != _dimension(row.rhs, dimensions) or row.lhs.xreplace(values) != row.rhs.xreplace(values):
            raise _NotReadError("premise replay failed")
    if any(divisor.xreplace(values).is_zero is not False for divisor in state.required_nonzero):
        raise _NotReadError("possibly zero divisor")
    scale, requested = rational_unit_scale(target)
    if _dimension(wanted, dimensions) != requested:
        raise _NotReadError("result has a different physical dimension")
    answer = (projected if projected is not None else wanted.xreplace(values)) / scale
    if not isinstance(answer, sp.Rational) or sp.Rational(answer * scale) != wanted.xreplace(values):
        raise _NotReadError("uncertified conversion")
    return answer
