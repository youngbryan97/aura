import pytest

from core.cognition.floor_problem import (
    FloorProblemRequest,
    floor_receipt_matches,
    solve_floor_problem,
)
from core.cognition.the_floor_she_stands_on import PLUS, TIMES, N, V, build, written_down


def _request(limit, *, shifted_limit=None):
    a, b = V("a"), V("b")
    x, y = V("x"), V("y")
    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "transport",
            "state_space": {"b": {"start": 0, "stop": limit}, "a": {"start": 0, "stop": limit}},
            "coordinates": {"y": {"coefficients": {"b": 1}, "offset": -1},
                            "x": {"coefficients": {"a": 1}, "offset": 1}},
            "source": written_down(build(TIMES(a, b), ("a", "b"))),
            "target": written_down(build(TIMES(x, y), ("x", "y"))),
            "target_space": {"x": {"start": 1, "stop": shifted_limit or limit + 1},
                             "y": {"start": -1, "stop": limit - 1}},
        },
    }


@pytest.mark.asyncio
async def test_one_relative_formula_covers_huge_independently_shifted_coordinates():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    limit = 10**32
    request = FloorProblemRequest.model_validate(_request(limit))
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved", receipt
    assert receipt["population"] == str(limit**2)
    assert receipt["correction"] == "-1"
    assert receipt["correction_terms"] == [
        {"coefficient": "-1", "powers": {"a": 1}}, {"coefficient": "1", "powers": {"b": 1}},
    ]
    assert receipt["work"] < 2_000 and floor_receipt_matches(receipt, request)
    with recording_turn("transport", phases_available=()) as turn:
        text, status = await read_explicit_floor_problem(request.model_dump_json(by_alias=True))
    assert status == "floor_proved" and "polynomial correction" in text
    assert turn.as_dict()["floor_problem_outcomes"][-1]["kind"] == "transport" and not turn.model_generation


@pytest.mark.asyncio
async def test_floor_derives_a_coordinate_map_from_independent_anchors_then_checks_the_whole_region():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    limit = 10**35
    raw = _request(limit)
    problem = raw["problem"]
    del problem["coordinates"]
    problem["anchors"] = [
        {"source": {"a": 0, "b": 0}, "target": {"x": 4, "y": 1}},
        {"source": {"a": 1, "b": 0}, "target": {"x": 4, "y": 0}},
        {"source": {"a": 0, "b": 1}, "target": {"x": 5, "y": 1}},
        {"source": {"a": 17, "b": 56}, "target": {"x": 60, "y": -16}},
    ]
    problem["target_space"] = {"x": {"start": 4, "stop": limit + 4}, "y": {"start": 2 - limit, "stop": 2}}
    problem["source_scale"] = -1
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert receipt["status"] == "proved" and floor_receipt_matches(receipt, request), receipt
    assert receipt["population"] == str(limit**2)
    assert receipt["calibration"]["coordinates"] == {
        "x": {"coefficients": {"b": 1}, "offset": 4}, "y": {"coefficients": {"a": -1}, "offset": 1},
    }
    assert receipt["correction"] == "4"
    assert {(tuple(term["powers"]), term["coefficient"]) for term in receipt["correction_terms"]} == {
        (("a",), "-4"), (("b",), "1"),
    }
    with recording_turn("calibrated-transport", phases_available=()) as turn:
        text, status = await read_explicit_floor_problem(request.model_dump_json(by_alias=True))
    assert status == "floor_proved" and "unique affine map through the 4 supplied pairs" in text
    assert not turn.model_generation

    problem["anchors"][-1]["target"]["x"] += 1
    inconsistent = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert inconsistent["status"] == "unresolved" and "disagree" in inconsistent["reason"]
    problem["anchors"] = problem["anchors"][:2]
    incomplete = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert incomplete["status"] == "unresolved" and "do not span" in incomplete["reason"]
    assert incomplete["calibration_rank"] == 2 and incomplete["required_rank"] == 3
    probe = incomplete["next_observation"]
    assert probe["kind"] == "calibrate_coordinates" and probe["needed_target_axes"] == ("x", "y")
    assert probe["source"]["b"] != 0


def test_calibration_asks_for_an_informative_retained_position_then_uses_the_pair():
    raw = _request(5)
    problem = raw["problem"]
    del problem["coordinates"]
    problem["anchors"] = [
        {"source": {"a": a, "b": 0}, "target": {"x": a + 1, "y": -1}} for a in (0, 1)
    ]
    # All informative corners are excluded. The remaining source positions
    # include an interior row, so no corner sample could resolve the gap.
    problem["refutations"] = [{"where": {"b": [1, 3, 4]}, "because": "blocked rows"}]
    gap = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert gap["status"] == "unresolved", gap
    point = gap["next_observation"]["source"]
    assert point["b"] == 2
    problem["anchors"].append({"source": point, "target": {"x": point["a"] + 1, "y": 1}})
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved" and result["population"] == "10"

    problem["anchors"].pop()
    problem["refutations"][0]["where"]["b"].append(2)
    no_probe = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert no_probe["status"] == "unresolved" and "next_observation" not in no_probe


def test_target_obstacles_and_supplied_corrections_get_concrete_refutations():
    limit = 10**20
    request = FloorProblemRequest.model_validate(_request(limit, shifted_limit=limit))
    blocked = solve_floor_problem(request)
    assert blocked["status"] == "refuted", blocked
    assert blocked["counterexample"]["a"] == limit - 1

    raw = _request(limit)
    raw["problem"]["correction"] = written_down(build(N(0), ("a", "b")))
    invalid = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert invalid["status"] == "refuted", invalid
    point = invalid["counterexample"]
    assert point["b"] - point["a"] - 1 != 0


def test_swap_and_translation_of_a_sum_cancel_over_an_unenumerated_state_space():
    raw = _request(10**32)
    raw["problem"]["coordinates"]["x"]["coefficients"] = {"b": 1}
    raw["problem"]["coordinates"]["y"]["coefficients"] = {"a": 1}
    raw["problem"]["source"] = written_down(build(PLUS(V("a"), V("b")), ("a", "b")))
    raw["problem"]["target"] = written_down(build(PLUS(V("x"), V("y")), ("x", "y")))
    proved = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert proved["status"] == "proved" and proved["correction"] == "0"
    raw["fuel"] = 1
    open_proof = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert open_proof["status"] == "unresolved" and open_proof["work"] <= 1


@pytest.mark.asyncio
async def test_a_coupled_target_boundary_keeps_exactly_the_legal_shift_family():
    import json

    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    limit = 10**35
    raw = _request(limit)
    problem = raw["problem"]
    problem["coordinates"] = {"x": {"coefficients": {"a": 1, "b": 1}, "offset": 1}}
    problem["target_space"] = {"x": {"start": 0, "stop": limit + 1}}
    problem["refutations"] = [{"where": {"a": [0], "b": [0, 2]}, "because": "two known obstacles"}]
    a, b, x = V("a"), V("b"), V("x")
    problem["source"] = written_down(build(PLUS(TIMES(a, a), TIMES(b, b)), ("a", "b")))
    problem["target"] = written_down(build(TIMES(x, x), ("x",)))
    strict = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert strict["status"] == "refuted", strict

    problem["admit_within_target"] = True
    raw["space"] = 8
    with recording_turn("affine-strip", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["population"] == str(limit * (limit + 1) // 2 - 2)
    assert receipt["source_population"] == str(limit**2 - 2)
    assert receipt["excluded_by_target"] == str(limit * (limit - 1) // 2)
    assert receipt["correction"] == "1"
    assert {tuple(sorted(term["powers"].items())): term["coefficient"] for term in receipt["correction_terms"]} == {
        (("a", 1),): "2", (("b", 1),): "2", (("a", 1), ("b", 1)): "2",
    }
    assert receipt["work"] < 2_000 and not turn.model_generation

    problem["target_space"]["x"] = {"start": -8, "stop": 0}
    empty = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert empty["status"] == "refuted" and empty["population"] == "0"


def test_affine_interval_counts_compose_with_exact_exclusions_and_strided_axes():
    from itertools import product

    from core.cognition.integer_affine_count import count_affine_intervals
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions

    sources = {
        "x": IntegerProgressions((range(-6, -2, 2), range(1, 8, 3))),
        "y": range(-3, 7, 3),
        "z": [1, 3, 7],
    }
    worlds = IntegerPossibilities(sources)
    cut = worlds.exclude_product_within((("x", range(1, 8, 3)), ("z", frozenset((1, 7)))),
                                        "excluded correspondence", max_work=1000)
    assert not cut.reason
    retained = [(x, y, z) for x, y, z in product(*sources.values()) if not (x > 0 and z != 3)]
    for dx, dy, low in product(range(-3, 4), range(-4, 5), (-19, -9, -1, 0, 3, 7, 11)):
        high = low + 10
        expression = AffineExpression((("x", dx), ("y", dy)), 5)
        count = count_affine_intervals(((expression, low, high),), worlds, work=AffineWork(500, 100))
        assert count == sum(low <= dx * x + dy * y + 5 <= high for x, y, _ in retained)


def test_affine_region_counts_nonparallel_boundaries_and_their_crossings():
    from itertools import product
    from random import Random

    from core.cognition.integer_affine_count import count_affine_region
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities

    rng = Random(72)
    axes = {"a": range(-5, 7, 2), "b": range(-8, 7, 3)}
    worlds = IntegerPossibilities(axes)
    for _ in range(270):
        halfspaces = [(rng.randint(-8, 8), rng.randint(-8, 8), rng.randint(-28, 28)) for _ in range(5)]
        constraints = [(AffineExpression((("a", a), ("b", b)), 0), limit) for a, b, limit in halfspaces]
        actual = count_affine_region(constraints, worlds, work=AffineWork(1000, 100))
        expected = sum(all(a * x + b * y <= c for a, b, c in halfspaces) for x, y in product(*axes.values()))
        assert actual == expected, halfspaces


def test_uniform_shift_intervals_count_large_bounded_compositions_in_owner_chat_domain():
    from math import comb

    size = 10**34
    dimensions = 12
    names = tuple(f"x{i:02}" for i in range(dimensions))
    before = N(0)
    for name in names:
        before = PLUS(before, V(name))
    raw = {
        "schema": "aura.floor_problem.v1", "fuel": 20_000, "space": 8, "problem": {
            "kind": "transport",
            "state_space": {name: {"start": 0, "stop": size} for name in names},
            "coordinates": {"total": {"coefficients": dict.fromkeys(names, 1), "offset": 5}},
            "target_space": {"total": {"start": size + 5, "stop": 3 * size + 5}},
            "source": written_down(build(before, names)),
            "target": written_down(build(V("total"), ("total",))),
            "admit_within_target": True,
        },
    }
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved", receipt
    expected = sum((-1)**i * comb(dimensions, i) * comb((3 - i) * size - 1 + dimensions, dimensions)
                   for i in range(3)) - comb(size - 1 + dimensions, dimensions)
    assert receipt["population"] == str(expected) and receipt["source_population"] == str(size**dimensions)
    assert receipt["correction"] == "5"
    assert receipt["work"] < 5_000


def test_a_uniform_integer_sum_can_align_different_strides_and_reflect_individual_axes():
    from itertools import product

    from core.cognition.integer_affine_count import count_affine_region
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities

    axes = {"a": range(-5, 7, 2), "b": range(-6, 4), "c": range(4, 12, 2), "d": range(0, 5)}
    support = IntegerPossibilities(axes)
    expression = AffineExpression((("a", -1), ("b", 2), ("c", 1), ("d", -2)), 3)
    opposite = AffineExpression(tuple((name, -weight) for name, weight in expression.terms), -expression.offset)
    points = [3 - a + 2*b + c - 2*d for a, b, c, d in product(*axes.values())]
    for lo, hi in ((-15, 40), (9, 13), (14, 15), (15, 40), (16, 16), (30, 60), (-50, -2)):
        counted = count_affine_region(((expression, hi), (opposite, -lo)), support, work=AffineWork(1000, 100))
        assert counted == sum(lo <= value <= hi for value in points)


def test_multiple_target_boundaries_count_independent_axes_before_combining_exclusions():
    size = 10**29
    a, b, c, d = map(V, "abcd")
    total = PLUS(PLUS(a, b), PLUS(c, d))
    raw = {"schema": "aura.floor_problem.v1", "fuel": 15_000, "space": 8, "problem": {
        "kind": "transport",
        "state_space": {axis: {"start": 0, "stop": size} for axis in "abcd"},
        "coordinates": {"left": {"coefficients": {"a": 1, "b": 1}},
                        "right": {"coefficients": {"c": 1, "d": 1}}},
        "target_space": {"left": {"start": 0, "stop": size}, "right": {"start": 0, "stop": size}},
        "refutations": [{"where": {"a": [0], "c": [0]}, "because": "a shared observation excludes both origins"}],
        "source": written_down(build(total, tuple("abcd"))),
        "target": written_down(build(PLUS(V("left"), V("right")), ("left", "right"))),
        "admit_within_target": True,
    }}
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved", receipt
    assert receipt["source_population"] == str(size**4 - size**2)
    assert receipt["population"] == str((size * (size + 1) // 2)**2 - size**2)
    assert receipt["correction"] == "0"
    assert receipt["work"] < 3_000


@pytest.mark.asyncio
async def test_weighted_lattice_count_reuses_a_region_formula_in_chat():
    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_floor_analysis import read_explicit_floor_problem

    n = 10**34
    weights = {"x": 1, "y": 2, "z": 3}
    names = tuple(weights)
    source = PLUS(PLUS(V("x"), TIMES(N(2), V("y"))), TIMES(N(3), V("z")))
    raw = {
        "schema": "aura.floor_problem.v1", "fuel": 200_000, "space": 2,
        "problem": {
            "kind": "transport",
            "state_space": {name: {"start": 0, "stop": 6 * n + 1} for name in names},
            "coordinates": {"total": {"coefficients": weights, "offset": 5}},
            "target_space": {"total": {"start": 3 * n + 5, "stop": 6 * n + 6}},
            "source": written_down(build(source, names)),
            "target": written_down(build(V("total"), ("total",))),
            "admit_within_target": True,
        },
    }
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)

    def up_to(multiplier):
        # Sum the allowed (x,y) for even and odd z independently.
        k = multiplier
        return 3 * k * (k + 1) * (2 * k + 1) + 3 * k * (k + 1) // 2 + k + 1

    b = n // 2
    at_lower = 3 * b * (b + 1) + 1
    assert result["status"] == "proved", result
    assert result["population"] == str(up_to(n) - up_to(b) + at_lower)
    assert result["correction"] == "5"
    assert result["work"] < 50_000 and floor_receipt_matches(result, request)
    with recording_turn("weighted-region", phases_available=()) as turn:
        _, status = await read_explicit_floor_problem(request.model_dump_json(by_alias=True))
    assert status == "floor_proved" and not turn.model_generation


def test_weighted_count_matches_enumeration_under_signs_strides_and_exclusions():
    from itertools import product
    from random import Random

    from core.cognition.integer_affine_count import count_affine_intervals
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities

    rng = Random(5417)
    axes = {"x": range(-2, 5, 2), "y": range(-5, 2), "z": range(1, 10, 3)}
    support = IntegerPossibilities(axes)
    support.exclude_products([({"x": [0, 2], "z": [1, 7]}, "previous observation")])
    for _ in range(60):
        weights = tuple(rng.choice((-3, -2, -1, 1, 2, 3)) for _ in axes)
        offset = rng.randrange(-4, 5)
        form = AffineExpression(tuple(zip(axes, weights, strict=True)), offset)
        low = rng.randrange(-14, 11)
        high = low + rng.randrange(0, 20)
        expected = sum(
            low <= sum(weight * value for weight, value in zip(weights, point, strict=True)) + offset <= high
            for point in product(*axes.values())
            if point[0] not in (0, 2) or point[2] not in (1, 7)
        )
        actual = count_affine_intervals(((form, low, high),), support, work=AffineWork(80_000, 1024))
        assert actual == expected, (weights, offset, low, high)


def test_coupled_constraints_and_large_normalized_weights_respect_budget():
    from core.cognition.integer_affine_count import count_affine_region
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities

    worlds = IntegerPossibilities({axis: range(100) for axis in "xyz"})
    first = AffineExpression((("x", 1), ("y", 1)), 0)
    second = AffineExpression((("y", 2), ("z", 3)), 0)
    assert count_affine_region(((first, 80), (second, 120)), worlds, work=AffineWork(1000, 48)) is None

    large_weight = AffineExpression((("x", 1), ("y", 10**24), ("z", 3)), 0)
    work = AffineWork(500, 256)
    assert count_affine_region(((large_weight, 25 * 10**24),), worlds, work=work) is None
    assert work.spent <= 500
