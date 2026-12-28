"""Check precedence, logical scope and retention of all operands in TeX conditions."""
import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.reasoning.mathematics_in_tex import NotReadError, read_tex


@pytest.mark.parametrize("text, predicate", [
    (r"(x<1\lor x>5)\land x<8", lambda x: (x < 1 or x > 5) and x < 8),
    (r"\neg(x<1\lor x>5)", lambda x: not (x < 1 or x > 5)),
    (r"((0<x<5)\land(x\ne2))\lor x=9", lambda x: (0 < x < 5 and x != 2) or x == 9),
    (r"((x<2))\lor(x=9\land(x\ne5))", lambda x: x < 2 or x == 9),
    (r"(x>1,x<4)\lor\lnot(x<6)", lambda x: 1 < x < 4 or not x < 6),
])
def test_conditions_agree_with_an_independent_point_check(text, predicate):
    written = read_tex(text)
    x = sp.Symbol("x")
    for point in range(-5, 16):
        assert all(bool(expr.subs(x, point)) for expr in written.statements) == predicate(point)


@pytest.mark.parametrize("text", [
    r"(x<1\lor x>5", r"(x<1\lor)", r"x<1\land", r"\land x>2", r"x<1\lor\land x>2",
    r"(x>2\lor4)", r"1+(x>4)", r"x=(y>3)", r"\neg(3+4)", r"x<1\land,",
])
def test_incomplete_and_non_scalar_conditions_decline(text):
    with pytest.raises(NotReadError):
        read_tex(text)


@pytest.mark.usefixtures("grammars_loaded")
def test_grouped_bounds_reach_the_turn_evaluator():
    packet = read_mathematics(r"Solve $(x<0\lor x>3)\land x<5$.")
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == r"(-\infty,0) \cup (3,5)"
