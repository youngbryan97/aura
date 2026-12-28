"""Enumerate exact solutions over all complete affine branches."""
from itertools import permutations

import pytest
import sympy as sp

from core.reasoning.numbers_that_fit import NoOneValueError, Things, Told, solutions


def test_shared_equalities_intersect_every_permutation():
    x, y, z = sp.symbols("x y z")
    coordinates = x, y, z
    allowed = tuple(permutations((1, 3, 7)))
    choices = sp.Or(*(sp.And(*(sp.Eq(k, n) for k, n in zip(coordinates, p, strict=True))) for p in allowed))
    expected = {p for p in allowed if p[0] != 1 and p[1] >= 3}
    readings = (choices, sp.Ne(x, 1), sp.Ge(y, 3))
    domains = {k: Things(k, low=0) for k in coordinates}
    assert {tuple(point[k] for k in coordinates) for point in solutions(Told(list(readings), domains), coordinates)} == expected


def test_unresolved_branch_with_infinite_points_cannot_be_dropped():
    x, y = sp.symbols("x y")
    choices = sp.Or(sp.And(sp.Eq(x, 1), sp.Eq(y, 2)), sp.Eq(x+y, 9))
    with pytest.raises(NoOneValueError):
        solutions(Told([choices]), (x, y))


def test_domain_predicates_and_inconsistent_branch():
    x, y = sp.symbols("x y")
    choices = sp.Or(sp.Eq(x, 4), sp.Eq(x, 7), sp.And(sp.Eq(y, 3), sp.Eq(x, 11)))
    equations = [choices, sp.Eq(x+y, 9)]
    told = Told(equations, {x: Things(x, every=2), y: Things(y)})
    assert solutions(told, (x, y)) == [{x: 4, y: 5}]
    assert solutions(told, (x,)) == [{x: 4, y: 5}]


def test_branch_expansion_is_bounded():
    x, y = sp.symbols("x y")
    choices = tuple(sp.Or(sp.Eq(x, n), sp.Eq(y, n)) for n in range(10))
    with pytest.raises(NoOneValueError):
        solutions(Told(list(choices)), (x, y))
