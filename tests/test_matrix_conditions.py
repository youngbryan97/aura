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


def _grid(rows):
    return r"\begin{pmatrix}" + r" \\ ".join(" & ".join(row) for row in rows) + r"\end{pmatrix}"


@pytest.mark.parametrize(("rows", "order", "expected"), [
    ((("0", "1"), ("1", "0")), "301", [[0, 1], [1, 0]]),
    ((("1", "3"), ("0", "1")), "5000", [[1, 15000], [0, 1]]),
    ((("3", "1"), ("-4", "-1")), "90", [[181, 90], [-360, -179]]),
    (((r"\sqrt{2}", r"-\sqrt{2}"), (r"\sqrt{2}", r"\sqrt{2}")), "8", [[256, 0], [0, 256]]),
    ((("2", "1"), ("1", "1")), "-3", [[5, -8], [-8, 13]]),
    ((("2", "5"), ("7", "11")), "0", [[1, 0], [0, 1]]),
])
def test_an_exponent_is_not_too_large_by_itself(rows, order, expected):
    (power,) = read_tex(_grid(rows) + "^{" + order + "}").statements
    assert power == sp.Matrix(expected)


@pytest.mark.parametrize(("rows", "order"), [
    ((("2", "1"), ("1", "1")), "9000"),
    ((("x", "y"), ("y", "x+1")), "40"),
    ((("1", "2"), ("2", "4")), "-1"),
    ((("2", "1"), ("1", "1")), r"\frac{1}{2}"),
    ((("2", "1"), ("1", "1")), "n"),
])
def test_a_power_that_grows_past_bounds_or_has_no_closed_form_is_left(rows, order):
    with pytest.raises(NotReadError):
        read_tex(_grid(rows) + "^{" + order + "}")


def test_an_unknown_power_agrees_with_every_power_said_in_figures():
    from core.reasoning.matrix_conditions import matrix_power

    n, b = sp.symbols("n b")
    for matrix in (sp.Matrix([[1, 3, b], [0, 1, 5], [0, 0, 1]]), sp.Matrix([[2, 6], [0, 2]]), sp.diag(3, 5)):
        any_power = matrix_power(matrix, n)
        for order in (-2, 0, 1, 2, 7):
            assert (any_power.subs(n, order) - matrix_power(matrix, sp.Integer(order))).applyfunc(sp.simplify).is_zero_matrix
