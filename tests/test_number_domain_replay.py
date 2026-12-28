"""Membership applies the same restrictions during binding, enumeration and proof replay."""
import pytest
import sympy as sp

from core.cognition.words_of_numbers import Condition, member_of, with_this
from core.reasoning.number_witness import admits
from core.reasoning.numbers_described import all_of
from core.reasoning.numbers_that_fit import Things, Told, _holds, finite_assignments


def test_literal_membership_keeps_bounds_and_stride():
    x, y = sp.symbols("x y")
    domain = Things(x, listed=tuple(map(sp.Integer, (-2, 0, 1, 2, 3, 4, 6))), low=1, high=4, every=2)
    assert all_of(domain) == [2, 4]
    keys, accepts = member_of(y, domain).tests[0]
    assert keys == {y}
    assert [i for i in range(-3, 8) if accepts({y: sp.Integer(i)})] == [2, 4]


def test_joint_divisibility_is_checked_with_the_same_dividend():
    x, y = sp.symbols("x y")
    choices = tuple(map(sp.Integer, range(1, 10)))
    domain = Things(x, listed=choices, goes_into=y + 1, every=2)
    system = Told([], {x: domain, y: Things(y, listed=choices)})
    result = {(int(point[x]), int(point[y])) for point in finite_assignments(system, (x,))}
    expected = {(a, b) for a in range(2, 10, 2) for b in range(1, 10) if (b+1) % a == 0}
    assert result == expected
    assert _holds(system, {x: sp.Integer(2)}) is None
    assert _holds(system, {x: sp.Integer(4), y: sp.Integer(5)}) is False
    assert admits(system, {x: sp.Integer(4), y: sp.Integer(7)})
    assert not admits(system, {x: sp.Integer(3), y: sp.Integer(5)})
    z = sp.Symbol("z")
    keys, predicate = member_of(z, domain).tests[0]
    assert keys == {y, z}
    assert predicate({z: sp.Integer(4), y: sp.Integer(7)})
    assert not predicate({z: sp.Integer(4), y: sp.Integer(5)})


@pytest.mark.parametrize("reverse", [False, True])
def test_coordinated_constraints_have_intersection_bounds(reverse):
    x = sp.Symbol("x")
    limits = (x >= 5, x >= -4, x <= 8, x <= 20)
    result = with_this(Things(x), Condition(limits[::-1] if reverse else limits))
    assert (result.low, result.high) == (5, 8)
    assert all_of(result) == [5, 6, 7, 8]
