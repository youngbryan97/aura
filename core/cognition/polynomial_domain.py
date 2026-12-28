"""Carry typed expressions from the ordinary math grammar onto Floor.

No program is constructed from an object's printed representation.
Only the field operations accepted below can reach the compiler.
"""
from __future__ import annotations

from typing import Any

from core.cognition.stated_polynomials import _Chart, _Term
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.reasoning.defined_quotient import prove_quotient_value, quotient_system
from core.reasoning.numbers_that_fit import Told
from core.reasoning.polynomial_consequence import prove_polynomial_value
from core.reasoning.quadratic_witness import Scalar, Surd


class PolynomialFrame:
    def __init__(self, *, max_power: int = 8) -> None:
        if not 1 <= max_power <= 64:
            raise ValueError("power outside compiler range")
        self.max_power = max_power
        self.chart = _Chart()
        self.symbols: dict[Any, str] = {}

    def term(self, node: Any) -> _Term:
        import sympy as sp

        self.chart.charge()
        if isinstance(node, sp.Symbol):
            label = self.symbols.setdefault(node, str(len(self.symbols)))
            return _Term(self.chart.name(label))
        if isinstance(node, sp.Rational) and max(int(node.p).bit_length(), int(node.q).bit_length()) <= 256:
            return _Term(str(node.p), int(node.q))
        if isinstance(node, sp.Pow) and isinstance(node.exp, sp.Integer) and 1 <= node.exp <= self.max_power:
            base = self.term(node.base)
            if (base.divisor.bit_length() - 1) * int(node.exp) >= 256:
                raise ValueError("powered coefficient too large")
            result = base.power(int(node.exp))
            if result.divisor.bit_length() > 256:
                raise ValueError("powered coefficient too large")
            return result
        if isinstance(node, (sp.Add, sp.Mul)):
            result = self.term(node.args[0])
            for child in node.args[1:]:
                result = result.combine("+" if isinstance(node, sp.Add) else "*", self.term(child))
                if result.divisor.bit_length() > 256:
                    raise ValueError("coefficient too large")
            return result
        raise ValueError("not an admitted polynomial")

    def normalize(self, term: _Term) -> tuple[dict[tuple[int, ...], int], int]:
        return self.chart.normalize(frozenset((term,)))


def _allowed(frame: PolynomialFrame, point: tuple[Scalar, ...], scope: Told) -> bool:
    """Try the certificate point first, then seek one in the restricted domain."""
    import sympy as sp

    from core.reasoning.number_witness import admits, affine_point

    def exact(value: Scalar) -> Any:
        if isinstance(value, Surd):
            return sp.Rational(value.base) + sp.Rational(value.scale) * sp.sqrt(value.radicand)
        return sp.Rational(value)

    values = {symbol: exact(value) for symbol, value in zip(frame.symbols, point, strict=True)}
    return admits(scope, values) or affine_point(scope) is not None


def proved_value_of_expression(expression: Any, relations: tuple[Any, ...], *, scope: Told | None = None) -> Any | None:
    """Prove constancy on the equations and existence on the full domain.

    Dropping restrictions only expands the set on which the identity must
    hold. A solution of those equations alone cannot show that the original
    problem has any admissible assignment.
    """
    import sympy as sp

    if scope is not None:
        if tuple(scope.relations) != relations or scope.functions:
            return None
        relations = tuple(row for row in relations if isinstance(row, sp.Eq))
    if not 1 <= len(relations) <= 15 or not all(isinstance(row, sp.Eq) for row in relations):
        return None
    if not isinstance(expression, sp.Expr) or not expression.free_symbols or expression.count_ops() > 64:
        return None
    frame = PolynomialFrame()
    try:
        equations = [frame.term(row.lhs).combine("-", frame.term(row.rhs)) for row in relations]
        numerator, denominator = expression.as_numer_denom()
        top_term = frame.term(numerator)
        bottom_term = frame.term(denominator)
        premises = tuple(frame.normalize(term)[0] for term in equations)
        top, top_scale = frame.normalize(top_term)
        bottom, bottom_scale = frame.normalize(bottom_term)
        width = len(frame.symbols)
        constant = (0,) * width
        if bottom.keys() == {constant}:
            proof = prove_polynomial_value(premises, top, width)
            if proof is None or (scope is not None and not _allowed(frame, proof.point, scope)):
                return None
            return sp.Rational(proof.value * bottom_scale / (top_scale * bottom[constant]))
        upper = {powers: value * bottom_scale for powers, value in top.items()}
        lower = {powers: value * top_scale for powers, value in bottom.items()}
        ratio = prove_quotient_value(premises, upper, lower, width)
        if ratio is None or (scope is not None and not _allowed(frame, ratio.result.point[:-1], scope)):
            return None
        return sp.Rational(ratio.result.value)
    except (ValueError, ArithmeticError, FloorResourceLimit, OutOfFuel, Stuck, RecursionError):
        return None


def defined_on_every_solution(divisors: tuple[Any, ...], relations: tuple[Any, ...]) -> bool:
    """D*t = 0 forces t = 0 only when D cannot vanish."""
    import sympy as sp

    if not 1 <= len(relations) <= 15 or not 1 <= len(divisors) <= 8:
        return False
    frame = PolynomialFrame()
    try:
        if not all(isinstance(row, sp.Eq) for row in relations):
            return False
        equations = [frame.term(row.lhs).combine("-", frame.term(row.rhs)) for row in relations]
        obligations = [frame.term(d) for d in divisors]
        base = tuple(frame.normalize(term)[0] for term in equations)
        width = len(frame.symbols)
        for term in obligations:
            divisor, _ = frame.normalize(term)
            lifted, kernel, _, t = quotient_system(base, {}, divisor, width)
            proof = prove_polynomial_value((*lifted, kernel), t, width + 1)
            if not proof or proof.value != 0:
                return False
    except (ValueError, ArithmeticError, FloorResourceLimit, OutOfFuel, Stuck, RecursionError):
        return False
    return True
