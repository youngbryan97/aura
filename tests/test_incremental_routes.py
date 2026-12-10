import math
import random

import pytest

from core.agency.a_way_through import AWayThrough
from core.utils.incremental_routes import IncrementalRoutes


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


def test_a_bounded_repair_never_returns_an_old_path_while_unfinished():
    from core.environment.belief_graph import EnvironmentBeliefGraph
    from core.environment.parsed_state import GridBounds
    from core.environment.planning import GridPathPlanner

    graph = EnvironmentBeliefGraph()
    graph.grid_bounds["main"] = GridBounds(0, 0, 8, 3)
    planner = GridPathPlanner()
    request = {"context_id": "main", "start": (0, 1), "goal": (7, 1)}
    initial = planner.plan(graph, **request)
    assert (4, 1) in initial
    graph.upsert_spatial("main", 4, 1, kind="wall", walkable=False)
    assert planner.plan(graph, **request, max_expansions=1) == []
    repaired = planner.plan(graph, **request)
    assert repaired[0] == initial[0] and repaired[-1] == initial[-1] and (4, 1) not in repaired
    assert planner.plan(graph, **{**request, "goal": (8, 1)}) == []


def test_open_move_generation_uses_current_pose_and_rejects_blocked_corners():
    from core.environment.belief_graph import EnvironmentBeliefGraph
    from core.environment.ontology import ObjectState
    from core.environment.parsed_state import GridBounds, ParsedState
    from core.environment.policy.candidate_generator import CandidateGenerator

    context = "one"
    graph = EnvironmentBeliefGraph()
    graph.upsert_spatial(context, 1, 1, kind="player", walkable=True, sequence_id=10)
    graph.upsert_spatial(context, 0, 1, kind="wall", walkable=False)
    graph.upsert_spatial(context, 1, 0, kind="wall", walkable=False)
    state = ParsedState(
        "grid", context_id=context, self_state={"local_coordinates": (0, 0)},
        grid_bounds=GridBounds(0, 0, 2, 2), sequence_id=11, objects=[
            ObjectState(object_id="exit", kind="transition", label="exit", context_id=context,
                        position=(1, 1), affordances=["navigate"]),
        ],
    )
    graph.update_from_parsed_state(state)
    candidates = CandidateGenerator().generate(state, graph)
    assert all(candidate.name != "move" and candidate.name != "use_stairs" for candidate in candidates)


def test_updates_to_old_terrain_do_not_move_the_agent_in_live_or_reloaded_beliefs(tmp_path):
    from core.environment.belief_graph import EnvironmentBeliefGraph
    from core.environment.parsed_state import GridBounds

    graph = EnvironmentBeliefGraph()
    graph.grid_bounds["room"] = GridBounds(-2, -3, 5, 7)
    graph.upsert_spatial("room", 0, 0, kind="player", properties={"self": True}, sequence_id=1)
    graph.upsert_spatial("room", 1, 0, kind="player", sequence_id=2)
    graph.upsert_spatial("room", 0, 0, kind="floor", sequence_id=3)
    graph.upsert_spatial("room", 4, 4, kind="player", sequence_id=1)
    assert graph.current_position("room") == (1, 0)

    path = tmp_path / "belief.json"
    graph.save(path)
    restored = EnvironmentBeliefGraph()
    restored.load(path)
    assert restored.current_position("room") == (1, 0)
    assert restored.grid_bounds["room"] == graph.grid_bounds["room"]
    assert restored.stable_hash() == graph.stable_hash()
