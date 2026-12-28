"""The sum or the product of something over every root of a polynomial, from its coefficients and without the roots.

Asked for the sum of the squares of the roots of x³ + 2x + 5 = 0, she put each root she had solved for back in, could not see that two of
them came to nothing, dropped them, and gave the square of the third as exact. A sum over all the roots is a symmetric function of them, so
the coefficients settle it, and so do they the product, by the resultant.
"""
from __future__ import annotations

from typing import Any

__all__ = ["over_every_root"]

#: The highest degree worked on. The work grows with its square, and nothing is gone through.
HIGHEST = 64


def _comes_to(what: Any, roots: Any, letter: Any) -> Any:
    """The product of the polynomial ``what`` over ``roots``."""
    import sympy as sp

    return sp.resultant(roots.as_expr(), what, letter) / roots.LC() ** sp.degree(what, letter)


def over_every_root(name: str, term: Any, equation: Any, letter: Any) -> Any | None:
    """The "sum", "mean" or "product" of ``term`` with every root of ``equation`` put for ``letter``. None where the equation is no
    polynomial in it with rational coefficients, where a root comes twice, since it may be meant once or twice, or where the term is
    not a rational function or has no value at a root."""
    import sympy as sp

    gap = sp.expand(equation.lhs - equation.rhs)
    if gap.free_symbols != {letter} or not gap.is_polynomial(letter) or term.free_symbols - {letter} or not term.is_rational_function(letter):
        return None
    roots = sp.Poly(gap, letter)
    if not 1 <= roots.degree() <= HIGHEST or not all(one.is_Rational for one in roots.all_coeffs()) or not roots.is_sqf:
        return None
    above, below = sp.fraction(sp.together(term))
    if not all(one.is_Rational for part in (above, below) for one in sp.Poly(part, letter).all_coeffs()):
        return None
    if max(sp.degree(part, letter) if part.has(letter) else 0 for part in (above, below)) > HIGHEST or not (under := _comes_to(below, roots, letter)):
        return None
    if name == "product":
        return sp.simplify(_comes_to(above, roots, letter) / under)
    if name not in ("sum", "mean"):
        return None
    # The remainder of the term by the polynomial has the same values at the roots, and it is one with no division left in it.
    whole = sp.Poly(above, letter) * sp.Poly(sp.invert(below, roots.as_expr(), letter), letter) if below.has(letter) else sp.Poly(above / below, letter)
    powers, monic, degree = [sp.Integer(roots.degree())], roots.monic().all_coeffs(), roots.degree()
    left = whole.rem(roots)
    for power in range(1, max(left.degree(), 0) + 1):  # Newton's identities; the remainder's degree is below the polynomial's
        powers.append(-power * monic[power] - sum((monic[k] * powers[power - k] for k in range(1, power)), sp.Integer(0)))
    total = sum((value * powers[power] for (power,), value in left.terms()), sp.Integer(0))
    return sp.simplify(total / degree if name == "mean" else total)
