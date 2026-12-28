"""Prove equality and inverse relationships without dropping an entry."""
from fractions import Fraction

import pytest
import sympy as sp

from core.reasoning.mathematics_in_tex import NotReadError, read_tex
from core.reasoning.matrix_conditions import matrix_condition


def test_inverse_keeps_both_products_and_rejects_bad_dimensions():
    u = sp.Symbol("u")
    first = sp.Matrix([[1, u], [0, 3]])
    second = sp.Matrix([[1, -2], [0, sp.Rational(1, 3)]])
    rows = matrix_condition("inverse", first, second)
    assert rows and all(row.subs(u, 6).doit() is sp.true for row in rows)
    assert any(row.subs(u, 2) is sp.false for row in rows)
    assert matrix_condition("inverse", sp.zeros(2, 3), sp.zeros(3, 2)) is None
    assert matrix_condition("equal", 6, second) is None


def test_comparators_and_shape_errors_do_not_become_equalities():
    with pytest.raises(NotReadError):
        read_tex(r"\begin{pmatrix} 1 \end{pmatrix} \ne \begin{pmatrix} 2 \end{pmatrix}")
    with pytest.raises(NotReadError):
        read_tex(r"\begin{pmatrix} 1 \end{pmatrix} \begin{pmatrix} 2 \\ 3 \end{pmatrix}")


def test_equality_grounds_an_exact_rational_transformation():
    p, q = sp.symbols("p q")
    left = sp.Matrix([[p+q, 2*p-q], [0, 3]])
    right = sp.Matrix([[7, 5], [0, 3]])
    rows = matrix_condition("equal", left, right)
    assert rows and all(row.subs({p: Fraction(4), q: Fraction(3)}).doit() is sp.true for row in rows)
