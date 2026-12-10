import math
import random

import pytest

from core.agency.a_way_through import AWayThrough
from core.cognition.incremental_routes import IncrementalRoutes


def test_changed_directed_transitions_repair_the_same_goal():
    costs = {
        "idle": {"prepared": 1, "reviewed": 5},
        "prepared": {"reviewed": 1, "finished": 8},
        "reviewed": {"finished": 1},
        "finished": {},
    }
    route = IncrementalRoutes(
        "finished",
        lambda node: costs[node].items(),
        lambda node: (source for source, edges in costs.items() if node in edges),
    )
    assert route.path("idle") == ["prepared", "reviewed", "finished"]
    settled = route.expansions
    assert route.path("prepared") == ["reviewed", "finished"]
    assert route.expansions == settled
    del costs["prepared"]["reviewed"]
    route.changed(["prepared"])
    assert route.path("idle") == ["reviewed", "finished"]
    del costs["reviewed"]["finished"]
    route.changed(["reviewed"])
    assert route.path("idle") == ["prepared", "finished"]
    del costs["prepared"]["finished"]
    route.changed(["prepared"])
    assert route.path("idle") == []
    costs["reviewed"]["finished"] = 1
    route.changed(["reviewed"])
    assert route.path("idle") == ["reviewed", "finished"]


def test_grid_repair_agrees_with_fresh_search_after_obstacle_addition_and_removal():
    rng = random.Random(293)
    planner = AWayThrough(cell=1)
    goal = (17, 13)
    for _ in range(180):
        start = (rng.randrange(18), rng.randrange(14))
        changed = {(rng.randrange(18), rng.randrange(14)) for _ in range(5)} - {goal}
        planner.walls ^= changed
        path = planner._shortest(start, goal, 18, 14)
        expected = planner._distances(start, 18, 14).get(goal, math.inf)
        if not path:
            assert start == goal or expected == math.inf
            continue
        assert path[-1] == goal
        pairs = zip([start, *path[:-1]], path, strict=True)
        cost = sum(dict(planner._neighbors(a, 18, 14))[b] for a, b in pairs)
        assert cost == pytest.approx(expected)


def test_discovered_wall_can_repair_less_of_the_grid_than_a_cold_search():
    warm = AWayThrough(cell=1)
    goal = (89, 19)
    assert warm._shortest((0, 19), goal, 90, 40)
    before = warm._route.expansions
    warm.walls.add((20, 19))
    continuing = warm._shortest((15, 19), goal, 90, 40)
    cold = AWayThrough(cell=1, walls=warm.walls.copy())
    fresh = cold._shortest((15, 19), goal, 90, 40)
    assert continuing[-1] == fresh[-1] == goal
    assert warm._route.expansions - before < cold._route.expansions


def test_one_failed_crossing_does_not_close_an_adjacent_passage():
    planner = AWayThrough(cell=16)
    planner.stopped(86, 212, (0, 120), (16, 16))
    assert planner.walls == {(5, 14)}
    assert planner._shortest((5, 13), (4, 15), 30, 20) == [(4, 13), (4, 14), (4, 15)]
