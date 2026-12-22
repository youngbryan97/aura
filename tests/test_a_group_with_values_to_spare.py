"""Members of a group take different values, and where there are more values than members some values go to nobody."""
from __future__ import annotations

from itertools import permutations

import pytest

from core.reasoning.mechanisms import solve_constraints


@pytest.mark.parametrize(("members", "values"), [(2, 3), (2, 5), (3, 5), (3, 3), (4, 5)])
def test_every_arrangement_is_found_whether_or_not_there_are_values_to_spare(members, values):
    names = [f"n{at}" for at in range(members)]
    left_of = [((names[0], names[1]), lambda a, b: a + 1 == b)]
    found = solve_constraints({name: range(values) for name in names}, left_of, all_different=[names], limit=10_000)
    wanted = {one for one in permutations(range(values), members) if one[0] + 1 == one[1]}
    assert {tuple(one[name] for name in names) for one in found} == wanted


def test_a_wide_rule_is_used_as_soon_as_two_of_its_places_are_open():
    names = [f"n{at}" for at in range(14)]
    odd = [(tuple(names[at:at + 3]), lambda a, b, c: (a + b + c) % 2 == 1) for at in range(12)]
    first = [((names[0],), lambda a: a == 1), ((names[1],), lambda a: a == 0)]
    found = solve_constraints({name: (0, 1) for name in names}, [*odd, *first], limit=5, seconds=2.0)
    assert len(found) == 1 and all((found[0][names[at]] + found[0][names[at + 1]] + found[0][names[at + 2]]) % 2 for at in range(12))
