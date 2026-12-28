"""The witness for existence must meet restrictions omitted from an identity."""
from fractions import Fraction

import pytest
import sympy as sp

from core.cognition.polynomial_domain import proved_value_of_expression
from core.reasoning.number_witness import admits, affine_point
from core.reasoning.numbers_that_fit import Things, Told


def _sum(total, *, whole=True):
    a, b = sp.symbols("a b")
    return Told([sp.Eq(a + b, total)], {x: Things(x, whole=whole, low=1) for x in (a, b)})


@pytest.mark.parametrize("total", [2, 3, 12, 53, 10000])
def test_existential_search_and_universal_proof_are_separate(total):
    a, b = sp.symbols("a b")
    told = _sum(total)
    point = affine_point(told)
    assert point is not None and admits(told, point)
    assert all(x.is_Integer and x > 0 for x in point.values())
    assert proved_value_of_expression(a**2 + 2*a*b + b**2, tuple(told.relations), scope=told) == total**2
    assert proved_value_of_expression(a, tuple(told.relations), scope=told) is None


@pytest.mark.parametrize("total", [1, 0, -3, sp.Rational(11, 2)])
def test_identity_on_a_larger_field_cannot_establish_feasibility(total):
    a, b = sp.symbols("a b")
    told = _sum(total)
    assert affine_point(told) is None
    assert proved_value_of_expression(a+b, tuple(told.relations)) == total
    assert proved_value_of_expression(a+b, tuple(told.relations), scope=told) is None


def test_real_extension_and_quotient_require_the_right_domain():
    a, b = sp.symbols("a b")
    rows = (sp.Eq(a+b, 4), sp.Eq(a*b, 2))
    for whole in (False, True):
        told = Told(list(rows), {x: Things(x, whole=whole, low=0) for x in (a, b)})
        assert proved_value_of_expression(a**2+b**2, rows, scope=told) == (None if whole else 12)
        assert proved_value_of_expression((a+b)/(a*b), rows, scope=told) == (None if whole else 2)


def test_replay_source_conditions_even_if_the_search_returns_a_false_point(monkeypatch):
    from core.reasoning import linear_arithmetic

    a, b = sp.symbols("a b")
    told = _sum(8)
    told.relations.extend([a < 3, b < 5])
    monkeypatch.setattr(linear_arithmetic, "rational_witness", lambda rows: {"0": Fraction(2), "1": Fraction(6)})
    assert affine_point(told) is None
    assert proved_value_of_expression(a+b, tuple(told.relations), scope=told) is None
    assert proved_value_of_expression(a+b, (sp.Eq(a+b, 4),), scope=told) is None


def test_finite_membership_multiplicity_and_missing_coordinates():
    a, b = sp.symbols("a b")
    told = Told([sp.Eq(a+b, 10)], {a: Things(a, listed=(sp.Integer(3), sp.Integer(4))), b: Things(b, every=2)})
    assert admits(told, {a: sp.Integer(4), b: sp.Integer(6)})
    assert not admits(told, {a: sp.Integer(2), b: sp.Integer(8)})
    assert not admits(told, {a: sp.Integer(3), b: sp.Integer(7)})
    assert not admits(told, {a: sp.Integer(4)})


def test_nonlinear_identity_needs_a_point_in_the_stated_domain():
    a, b = sp.symbols("a b")
    rows = (sp.Eq(a+b, 12), sp.Eq(a*b, 32), sp.Ne(a, b))
    told = Told(list(rows), {a: Things(a), b: Things(b)})
    assert proved_value_of_expression(a**3 + b**3, rows, scope=told) == 576
    impossible = Told([*rows, sp.Lt(a, 3)], told.things)
    assert proved_value_of_expression(a**3 + b**3, tuple(impossible.relations), scope=impossible) is None


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("premise, expected", [
    ("Let $a,b$ be positive integers with sum 13.", "169"),
    ("Let $a,b$ be positive integers with sum 1.", None),
    ("Let $a,b$ be negative integers with sum 13.", None),
    ("Let $a,b$ be positive real numbers with sum 1.", "1"),
])
def test_scoped_identity_reaches_the_ordinary_number_reader(premise, expected):
    from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

    text = premise + " Find $a^2+2ab+b^2$."
    read = asked_in_numbers(words_of(text), text)
    assert read
    result = come_to(read)
    assert (result and result[0]) == expected
