from itertools import product

import pytest

from core.cognition.floor_problem import (
    FloorProblemRequest,
    floor_receipt_matches,
    solve_floor_problem,
)
from core.cognition.integer_possibilities import IntegerAffineCoordinate, IntegerPossibilities
from core.cognition.integer_symmetry import count_integer_orbits


@pytest.mark.parametrize("width", [2, 3, 4, 5])
def test_quarter_turn_matches_enumeration_and_respects_retained_observations(width):
    points = set(product(range(width), repeat=2))
    worlds = IntegerPossibilities({"x": range(width), "y": range(width)})
    corner = (0, 0)
    for _ in range(4):
        worlds.exclude_products([({"x": (corner[0],), "y": (corner[1],)}, "known unoccupied corner")])
        points.discard(corner)
        corner = (width - 1 - corner[1], corner[0])
    motion = {"x": IntegerAffineCoordinate("y", -1, width - 1), "y": IntegerAffineCoordinate("x", 1, 0)}
    count = count_integer_orbits(worlds, motion, max_work=50_000, max_powers=8)
    expected = set()
    for x, y in points:
        expected.add(min(((x, y), (width - 1 - y, x), (width - 1 - x, width - 1 - y), (y, width - 1 - x))))
    assert count.status == "proved" and count.population == len(points) and count.count == len(expected)
    assert len(count.fixed_counts) == 4


def test_a_measured_exclusion_can_break_the_geometric_symmetry():
    worlds = IntegerPossibilities({"x": range(5), "y": range(5)})
    worlds.exclude_products([({"x": (0,), "y": (0,)}, "wall only in this corner")])
    result = count_integer_orbits(
        worlds, {"x": IntegerAffineCoordinate("y", -1, 4), "y": IntegerAffineCoordinate("x", 1, 0)},
        max_work=50_000, max_powers=8,
    )
    assert result.status == "refuted" and result.count is None and result.population == 24


def test_integer_product_rotation_is_numeric_proof_in_the_floor_receipt():
    edge = 10**32
    width = edge + 1
    request = FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "symmetry",
            "state_space": {axis: {"start": 0, "stop": width, "step": 1} for axis in ("x", "y")},
            "generator": {
                "x": {"source": "y", "scale": -1, "offset": edge},
                "y": {"source": "x", "scale": 1, "offset": 0},
            },
        },
    })
    receipt = solve_floor_problem(request)
    assert floor_receipt_matches(receipt, request)
    assert receipt["status"] == "proved" and receipt["population"] == str(width**2)
    assert receipt["orbits"] == str((width**2 + 3) // 4)
    assert receipt["fixed_counts"] == (str(width**2), "1", "1", "1")
    assert receipt["work"] < 1_000


def test_symmetry_proof_can_leave_group_order_unresolved():
    choices = range(1_000_000)
    worlds = IntegerPossibilities({"x": choices, "y": choices, "z": choices})
    motion = dict(zip("xyz", (IntegerAffineCoordinate(axis, 1, 0) for axis in "yzx"), strict=True))
    result = count_integer_orbits(worlds, motion, max_work=1_000, max_powers=2)
    assert result.status == "unresolved" and result.count is None
    solved = count_integer_orbits(worlds, motion, max_work=1_000, max_powers=3)
    assert solved.fixed_counts == (10**18, 10**6, 10**6)


@pytest.mark.asyncio
async def test_symmetry_receipt_reaches_the_regular_foreground_proof_path():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    message = FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "symmetry",
            "state_space": {"x": [0, 1, 2], "y": [0, 1, 2]},
            "generator": {
                "x": {"source": "y", "scale": -1, "offset": 2},
                "y": {"source": "x", "scale": 1, "offset": 0},
            },
        },
    }).model_dump_json(by_alias=True)
    with recording_turn("symmetry", phases_available=()) as turn:
        text, status = await read_explicit_floor_problem(message)
    assert status == "floor_proved"
    assert "9 retained positions into 3 equivalence classes" in text
    [outcome] = turn.as_dict()["floor_problem_outcomes"]
    assert outcome["kind"] == "symmetry" and outcome["complete"] is True
    assert outcome["status"] == "proved" and outcome["work"] > 0
    assert len(outcome["receipt_sha256"]) == 64 and not turn.model_generation


@pytest.mark.parametrize("preserve", [True, False])
def test_the_same_world_rotation_has_to_also_preserve_the_payoff(preserve):
    from core.cognition.the_floor_she_stands_on import N, PLUS, TIMES, V, build, written_down

    x, y = V("x"), V("y")
    payoff = PLUS(TIMES(x, x), TIMES(y, y)) if preserve else PLUS(x, N(1))
    request = FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "symmetry",
            "state_space": {axis: {"start": -(10**16), "stop": 10**16 + 1} for axis in ("x", "y")},
            "generator": {
                "x": {"source": "y", "scale": -1, "offset": 0},
                "y": {"source": "x", "scale": 1, "offset": 0},
            },
            "payoff": written_down(build(payoff, ("x", "y"))),
        },
    })
    receipt = solve_floor_problem(request)
    assert receipt["scope"] == "retained_state_and_payoff"
    assert receipt["status"] == ("proved" if preserve else "refuted")
    assert (receipt["orbits"] is not None) is preserve
    if not preserve:
        point = receipt["counterexample"]
        assert point["x"] != -point["y"]


def _cube_request(edge):
    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "symmetry",
            "state_space": {axis: {"start": -edge, "stop": edge + 1} for axis in "xyz"},
            "generator": {
                "x": {"source": "y", "scale": -1, "offset": 0},
                "y": {"source": "x", "scale": 1, "offset": 0},
            },
            "additional_generators": [{
                "y": {"source": "z", "scale": -1, "offset": 0},
                "z": {"source": "y", "scale": 1, "offset": 0},
            }],
        },
    }


async def test_full_cube_rotation_group_counts_classes_on_huge_integer_ranges():
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    edge = 10**32
    width = 2 * edge + 1
    request = FloorProblemRequest.model_validate(_cube_request(edge))
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved", receipt
    assert receipt["group_order"] == 24
    assert receipt["population"] == str(width**3)
    assert receipt["fixed_counts"] == (str(width**3), *((str(width),) * 23))
    assert receipt["orbits"] == str((width**3 + 23 * width) // 24)
    assert receipt["work"] < 3_000 and floor_receipt_matches(receipt, request)
    answer, status = await read_explicit_floor_problem(request.model_dump_json(by_alias=True))
    assert status == "floor_proved" and "24 distinct transformations" in answer


@pytest.mark.parametrize("constraint", ["support", "payoff", "space"])
def test_an_additional_generator_cannot_bypass_any_symmetry_obligation(constraint):
    from core.cognition.the_floor_she_stands_on import TIMES, V, build, written_down

    raw = _cube_request(3)
    problem = raw["problem"]
    if constraint == "support":
        problem["refutations"] = [{"where": {"z": [-3]}, "because": "a boundary occurred on this side"}]
    elif constraint == "payoff":
        problem["payoff"] = written_down(build(TIMES(V("z"), V("z")), tuple("xyz")))
    else:
        raw["space"] = 23
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == ("unresolved" if constraint == "space" else "refuted"), receipt
    assert receipt["orbits"] is None
    if constraint == "payoff":
        point = receipt["counterexample"]
        assert point["y"] ** 2 != point["z"] ** 2


def _exchange_requests(size, choices):
    names = tuple(f"slot_{index:02d}" for index in range(size))
    exchanges = [
        {first: {"source": second, "scale": 1, "offset": 0}, second: {"source": first, "scale": 1, "offset": 0}}
        for first, second in zip(names, names[1:])
    ]
    return {
        "schema": "aura.floor_problem.v1", "space": 32,
        "problem": {
            "kind": "symmetry", "state_space": {name: choices for name in names},
            "generator": exchanges[0], "additional_generators": exchanges[1:],
        },
    }


def test_sixteen_exchangeable_axes_need_no_factorial_group_enumeration():
    from math import comb, factorial

    width = 10**32
    raw = _exchange_requests(16, {"start": -width, "stop": width, "step": 2})
    raw["space"] = 1
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved", receipt
    assert receipt["orbits"] == str(comb(width + 15, 16))
    assert receipt["population"] == str(width**16)
    assert receipt["group_order"] == factorial(16)
    assert receipt["counting_method"] == "product_multisets" and receipt["fixed_counts"] is None
    assert receipt["counting_terms"] == 1
    assert receipt["work"] < 4_000 and floor_receipt_matches(receipt, request)


def test_correlated_support_uses_weighted_cycle_types_and_keeps_unknowns_open():
    from math import comb, factorial

    raw = _exchange_requests(8, {"start": 0, "stop": 5})
    names = raw["problem"]["state_space"]
    raw["problem"]["refutations"] = [
        {"where": {name: [value] for name in names}, "because": "all axes taking this value is inadmissible"}
        for value in (0, 1)
    ]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    brute = {tuple(sorted(point)) for point in product(range(5), repeat=8)
             if point not in {(0,) * 8, (1,) * 8}}
    assert receipt["status"] == "proved", receipt
    assert receipt["orbits"] == str(len(brute)) == str(comb(5 + 7, 8) - 2)
    assert receipt["population"] == str(5**8 - 2) and receipt["group_order"] == factorial(8)
    assert receipt["counting_method"] == "weighted_cycle_types" and receipt["counting_terms"] == 22

    raw["space"] = 21
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "unresolved" and receipt["orbits"] is None


async def test_chat_discovers_only_exchanges_that_preserve_current_support_and_payoff():
    from core.cognition.the_floor_she_stands_on import PLUS, V, build, written_down
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    width = 10**24
    raw = {
        "schema": "aura.floor_problem.v1", "problem": {
            "kind": "symmetry", "discover_exchanges": True,
            "state_space": {axis: {"start": 0, "stop": width} for axis in "xyz"},
            "payoff": written_down(build(PLUS(V("x"), V("y")), tuple("xyz"))),
        },
    }
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved", receipt
    assert receipt["discovery"] == {"status": "proved", "scope": "coordinate_transpositions",
                                    "generators": [("x", "y")], "refuted_exchanges": 2, "unresolved_exchanges": 0}
    assert receipt["orbits"] == str((width**3 + width**2) // 2)
    answer, status = await read_explicit_floor_problem(request.model_dump_json(by_alias=True))
    assert status == "floor_proved" and "2 distinct transformations" in answer

    raw["problem"]["refutations"] = [{"where": {"x": [0]}, "because": "this side was measured"}]
    asymmetric = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert asymmetric["status"] == "proved" and asymmetric["group_order"] == 1
    assert asymmetric["discovery"]["refuted_exchanges"] == 3


def test_scoped_discovery_keeps_unaffordable_exchanges_open():
    from core.cognition.floor_problem import floor_proof_outcome

    raw = {"schema": "aura.floor_problem.v1", "fuel": 40, "problem": {
        "kind": "symmetry", "discover_exchanges": True,
        "state_space": {axis: [0, 1] for axis in "xyz"},
    }}
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved" and receipt["orbits"] == "8", receipt
    assert receipt["discovery"]["unresolved_exchanges"] == 3
    assert not floor_proof_outcome(request, receipt).complete


def test_payoff_symmetry_receipt_binds_the_order_of_positional_operands():
    from core.cognition.the_floor_she_stands_on import PLUS, V, build, written_down

    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "symmetry", "state_space": {axis: [0, 1] for axis in "xyz"},
        "generator": {"x": {"source": "y", "scale": 1, "offset": 0},
                      "y": {"source": "x", "scale": 1, "offset": 0}},
        "payoff": written_down(build(PLUS(V("x"), V("y")), tuple("xyz"))),
    }}
    request = FloorProblemRequest.model_validate(raw)
    first = solve_floor_problem(request)
    assert first["status"] == "proved" and floor_receipt_matches(first, request)
    spaces = raw["problem"]["state_space"]
    raw["problem"]["state_space"] = {axis: spaces[axis] for axis in "xzy"}
    request = FloorProblemRequest.model_validate(raw)
    assert not floor_receipt_matches(first, request)
    assert solve_floor_problem(request)["status"] == "refuted"
