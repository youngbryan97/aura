import json

import pytest

from core.cognition.floor_problem import (
    FloorProblemRequest,
    floor_receipt_matches,
    solve_floor_problem,
)
from core.verify.turn_receipt import recording_turn
from interface.routes.chat_preflight import _read_native_chat_answer


def _number(value):
    return {"head": "a number", "value": value}


def _given(index):
    return {"head": "the one it was given", "value": index}


def _operation(head, *parts):
    return {"head": head, "parts": list(parts)}


def _request():
    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "observation",
            "state_space": {"phase": [0, 1, 2], "padding": {"start": 0, "stop": 10**32}, "mode": [0, 1, 2]},
            "refutations": [
                {"where": {"phase": [0], "mode": [1, 2]}, "because": "observed constraints"},
                {"where": {"phase": [1], "mode": [0, 2]}, "because": "observed constraints"},
                {"where": {"phase": [2], "mode": [0, 1]}, "because": "observed constraints"},
            ],
            # Alphabetical scope is mode, padding, phase.
            "hypothesis": _given(0),
            "probes": {
                "categorical": {"measure": _given(2), "cost_in_bits": 0.1},
                "threshold": {"measure": _operation("below", _given(2), _number(1)), "cost_in_bits": 0.01},
                "constant": {"measure": _number(10), "cost_in_bits": 0.0},
            },
        },
    }


async def test_native_chat_chooses_among_categorical_predictions_of_retained_worlds():
    raw = _request()
    with recording_turn("observation", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)

    assert reply is not None and reply.status == "floor_proved"
    assert "I would measure categorical" in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    huge = str(10**32)
    assert receipt["population"] == str(3 * 10**32)
    assert receipt["joint_counts"]["categorical"] == {"0": {"0": huge}, "1": {"1": huge}, "2": {"2": huge}}
    assert receipt["joint_counts"]["threshold"] == {"0": {"1": huge, "2": huge}, "1": {"0": huge}}
    assert receipt["measurements"][-1]["recommendation"] == "uninformative"
    [outcome] = turn.as_dict()["floor_problem_outcomes"]
    assert outcome["kind"] == "observation" and not turn.model_generation


def test_unmodeled_measurement_does_not_yield_a_policy():
    raw = _request()
    raw["problem"]["probes"]["unmodeled"] = {"measure": _given(1), "cost_in_bits": 0.0}
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "unresolved"
    assert "best_measurement" not in receipt


def test_observation_counts_are_bound_to_a_canonical_named_scope_and_budget():
    raw = _request()
    raw["problem"]["probes"]["categorical"]["cost_in_bits"] = 2.0
    request = FloorProblemRequest.model_validate(raw)
    receipt = solve_floor_problem(request)
    assert receipt["best_measurement"] == "threshold"

    axes = raw["problem"]["state_space"]
    raw["problem"]["state_space"] = dict(reversed(list(axes.items())))
    assert solve_floor_problem(FloorProblemRequest.model_validate(raw)) == receipt

    # Optional proof strategies can be skipped under smaller budgets. A
    # budget below state admission tests the refusal without depending on them.
    raw["fuel"] = 1
    limited = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert limited["status"] == "unresolved" and limited["work"] <= raw["fuel"]
    assert "best_measurement" not in limited


def test_rare_possible_worlds_do_not_erase_an_informative_measurement():
    raw = _request()
    problem = raw["problem"]
    extent = 10**400
    problem["state_space"]["padding"]["stop"] = extent
    problem["probes"]["threshold"]["cost_in_bits"] = 0.5
    problem["refutations"].append({
        "where": {"mode": [2], "padding": {"start": 1, "stop": extent}},
        "because": "the third mode only occurs at the initial padding value",
    })

    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved", receipt
    assert receipt["population"] == str(2 * extent + 1)
    assert receipt["hypothesis_counts"] == {"0": str(extent), "1": str(extent), "2": "1"}
    assert receipt["joint_counts"]["categorical"]["2"] == {"2": "1"}
    assert receipt["best_measurement"] == "categorical"
    assert receipt["measurements"][0]["expected_bits"] == 1.0


@pytest.mark.parametrize("extent", [10**32, 10**400])
def test_floor_keeps_a_single_distinguishable_world_among_a_huge_support(extent):
    rare = _operation("same as", _given(0), _number(0))
    raw = {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "observation", "state_space": {"world": {"start": 0, "stop": extent}},
            "hypothesis": rare,
            "probes": {
                "rare": {"measure": rare, "cost_in_bits": 0.0},
                "constant": {"measure": _number(0), "cost_in_bits": 0.0},
            },
        },
    }
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved" and receipt["best_measurement"] == "rare"
    assert receipt["hypothesis_counts"] == {"0": str(extent - 1), "1": "1"}
    assert receipt["measurements"][0]["recommendation"] == "take"
    assert receipt["measurements"][1]["recommendation"] == "uninformative"
    if extent == 10**32:
        assert 0 < receipt["measurements"][0]["expected_bits"] < 1e-25
    else:
        assert "below numerical resolution" in receipt["measurements"][0]["because"]


def test_identical_instrument_programs_share_their_joint_support(monkeypatch):
    from core.cognition import floor_problem

    extent = 10**32
    raw = {
        "schema": "aura.floor_problem.v1", "fuel": 8_000,
        "problem": {
            "kind": "observation", "state_space": {
                "padding": {"start": 0, "stop": extent}, "value": {"start": 0, "stop": 96},
            },
            "hypothesis": _given(0),
            "probes": {
                "costly": {"measure": _given(0), "cost_in_bits": 1.0},
                "direct": {"measure": _given(0), "cost_in_bits": 0.25},
                "unchanged": {"measure": _number(4), "cost_in_bits": 1.0},
                "same_prediction": {"measure": _number(4), "cost_in_bits": 0.0},
            },
        },
    }
    classify, join = floor_problem.classify_floor_program, floor_problem.joint_floor_outcomes
    observations, joins = [], []

    def measured(*args, **kwargs):
        observations.append(args[0])
        return classify(*args, **kwargs)

    def counted(*args, **kwargs):
        joins.append(args[:2])
        return join(*args, **kwargs)

    monkeypatch.setattr(floor_problem, "classify_floor_program", measured)
    monkeypatch.setattr(floor_problem, "joint_floor_outcomes", counted)
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved", receipt
    assert receipt["best_measurement"] == "direct"
    assert len(observations) == 2 and len(joins) == 1
    assert receipt["joint_counts"]["direct"] == {str(value): {str(value): str(extent)} for value in range(96)}
    assert receipt["joint_counts"]["direct"] == receipt["joint_counts"]["costly"]
    assert receipt["joint_counts"]["unchanged"] == receipt["joint_counts"]["same_prediction"]


async def test_reconcile_actual_readings_before_recommending_the_next_probe():
    raw = _request()
    problem = raw["problem"]
    # The possible readings of this probe cannot be enumerated within the
    # budget. A reading already taken only asks for equality to that value.
    problem["probes"]["direct"] = {"measure": _given(1), "cost_in_bits": 0.1}
    problem["readings"] = [
        {"probe": "direct", "value": 500},
        {"probe": "threshold", "value": 0},
        {"probe": "direct", "value": 500},
    ]
    reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    assert "leave 2 possible states" in reply.text and "I would measure categorical" in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["hypothesis_counts"] == {"1": "1", "2": "1"}
    assert [reading["probe"] for reading in receipt["readings"]] == ["direct", "threshold"]
    assert "direct" not in receipt["joint_counts"]


async def test_a_later_reading_that_only_the_unconditioned_worlds_allow_is_refuted():
    raw = _request()
    raw["problem"]["readings"] = [
        {"probe": "threshold", "value": 1},
        {"probe": "categorical", "value": 2},
    ]
    reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_refuted"
    assert "No state consistent with the preceding evidence gives 2 for categorical." in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["conflicting_reading"] == {"probe": "categorical", "value": 2}
    assert [reading["probe"] for reading in receipt["readings"]] == ["threshold"]
    assert "best_measurement" not in receipt


def _rotated_instruments():
    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "observation",
            "state_space": {
                "padding": {"start": 0, "stop": 10**64},
                "x": {"start": 0, "stop": 8},
                "y": {"start": 0, "stop": 8},
            },
            "hypothesis": _operation("plus", _given(0), _given(1)),
            "probes": {
                "first": {"measure": _given(1), "cost_in_bits": 1.0},
                "second": {"measure": _given(0), "cost_in_bits": 0.0},
            },
            "generator": {
                "x": {"source": "y", "scale": 1, "offset": 0},
                "y": {"source": "x", "scale": 1, "offset": 0},
            },
        },
    }


async def test_chat_reuses_rotated_joint_counts_with_distinct_sensor_costs(monkeypatch):
    from core.cognition import floor_problem

    raw = _rotated_instruments()
    raw["problem"]["probes"]["first"]["measure"] = _operation("plus", _given(1), _number(2))
    raw["problem"]["probes"]["second"]["measure"] = _operation("plus", _number(2), _given(0))
    unrotated = {"schema": raw["schema"], "problem": dict(raw["problem"])}
    unrotated["problem"].pop("generator")
    plain = solve_floor_problem(FloorProblemRequest.model_validate(unrotated))
    assert plain["status"] == "proved", plain
    joins = []
    original = floor_problem.joint_floor_outcomes

    def join(*args, **kwargs):
        joins.append(args[:2])
        return original(*args, **kwargs)

    monkeypatch.setattr(floor_problem, "joint_floor_outcomes", join)
    checked = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert checked["status"] == "proved", checked
    assert checked["population"] == str(64 * 10**64)
    assert checked["rotated_measurements"] == {"second": "first"}
    assert checked["joint_counts"] == plain["joint_counts"]
    assert checked["best_measurement"] == plain["best_measurement"] == "second"
    assert len(joins) == 1 and checked["work"] < plain["work"]

    reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    assert "I would measure second" in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt == checked


@pytest.mark.parametrize("change", ["reading", "hypothesis"])
def test_observation_symmetry_cannot_survive_directional_evidence(change):
    raw = _rotated_instruments()
    problem = raw["problem"]
    if change == "reading":
        problem["probes"]["anchor"] = {"measure": _given(1), "cost_in_bits": 0.0}
        problem["readings"] = [{"probe": "anchor", "value": 0}]
    else:
        problem["hypothesis"] = _given(1)

    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved", receipt
    assert receipt["rotated_measurements"] == {}
    assert receipt["joint_counts"]["first"] != receipt["joint_counts"]["second"]


@pytest.mark.parametrize("anchor", [False, True])
def test_observation_group_can_keep_one_generator_after_a_reading_breaks_another(anchor):
    raw = _rotated_instruments()
    problem = raw["problem"]
    problem["state_space"]["z"] = {"start": 0, "stop": 8}
    x, y, z = _given(2), _given(1), _given(0)
    problem["hypothesis"] = _operation("plus", _operation("plus", x, y), z)
    problem["probes"] = {name: {"measure": value, "cost_in_bits": cost} for name, value, cost in (
        ("first", x, 0.0), ("second", y, 0.5), ("third", z, 0.0),
    )}
    problem["additional_generators"] = [{
        "y": {"source": "z", "scale": 1, "offset": 0},
        "z": {"source": "y", "scale": 1, "offset": 0},
    }]
    if anchor:
        problem["probes"]["anchor"] = {"measure": z, "cost_in_bits": 0.0}
        problem["readings"] = [{"probe": "anchor", "value": 0}]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved", receipt
    assert receipt["rotated_measurements"] == ({"second": "first"} if anchor else {"second": "first", "third": "first"})
    joints = receipt["joint_counts"]
    assert joints["first"] == joints["second"]
    assert (joints["first"] != joints["third"]) is anchor
    if not anchor:
        unshared = {key: value for key, value in problem.items() if key not in {"generator", "additional_generators"}}
        baseline = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": unshared, "fuel": 100_000}))
        assert baseline["status"] == "proved" and baseline["joint_counts"] == joints
        assert receipt["work"] < baseline["work"]


def test_optional_observation_symmetry_never_requires_unbudgeted_proof():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.floor_symmetry import rotated_observation_representatives
    from core.cognition.integer_possibilities import IntegerAffineCoordinate, IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import PLUS, V

    x, y, z = map(V, "xyz")
    scope = tuple("xyz")
    hypothesis = OpenFloorProgram.from_expression(PLUS(PLUS(x, y), z), scope)
    readings = {name: OpenFloorProgram.from_expression(term, scope) for name, term in zip(scope, (x, y, z), strict=True)}
    worlds = IntegerPossibilities({name: range(4) for name in scope})
    motion = {"y": IntegerAffineCoordinate("z", 1, 0), "z": IntegerAffineCoordinate("y", 1, 0)}
    for fuel in range(1, 120):
        representatives, work = rotated_observation_representatives(
            worlds, hypothesis, readings, (motion,), fuel=fuel, space=256, integer_bits=4096,
        )
        assert work <= fuel
        assert all(name == representative or name == "z" and representative == "y"
                   for name, representative in representatives.items())


async def test_joint_affine_observations_count_overlapping_regions_without_enumeration():
    n = 10**35
    triangle = n * (n + 1) // 2
    upper = n * (n - 1) // 2
    overlap = (triangle - n // 2) // 2
    x, y = _given(1), _given(0)
    hypothesis = _operation("below", _operation("plus", x, y), _number(n))
    raw = {"schema": "aura.floor_problem.v1", "fuel": 15_000, "space": 4, "problem": {
        "kind": "observation",
        "state_space": {"x": {"start": 0, "stop": n}, "y": {"start": 0, "stop": n}},
        "hypothesis": hypothesis,
        "probes": {
            "across": {"measure": _operation("below", x, y), "cost_in_bits": 0.0},
            "sum": {"measure": hypothesis, "cost_in_bits": 0.0},
        },
    }}
    with recording_turn("affine-probes", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["counting_method"] == "affine_lattice"
    assert receipt["hypothesis_counts"] == {"0": str(n**2 - triangle), "1": str(triangle)}
    assert receipt["joint_counts"]["across"] == {
        "0": {"0": str(n**2 - triangle - upper + overlap), "1": str(triangle - overlap)},
        "1": {"0": str(upper - overlap), "1": str(overlap)},
    }
    assert receipt["best_measurement"] == "sum"
    assert receipt["work"] < 2_000
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert not turn.model_generation

    raw["problem"]["readings"] = [{"probe": "across", "value": 1}]
    conditioned = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert conditioned["status"] == "proved", conditioned
    assert conditioned["readings"] == [{"probe": "across", "value": 1, "remaining": str(upper)}]
    assert conditioned["hypothesis_counts"] == {"0": str(upper - overlap), "1": str(overlap)}

    raw["problem"]["probes"]["opposite"] = {"measure": _operation("below", y, x), "cost_in_bits": 0.0}
    raw["problem"]["readings"].append({"probe": "opposite", "value": 1})
    impossible = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert impossible["status"] == "refuted"
    assert impossible["conflicting_reading"] == {"probe": "opposite", "value": 1}


def test_affine_observation_counts_survive_repeated_shifts_in_the_transition_frame():
    side = 10**28
    x, y = _given(1), _given(0)
    total = _operation("below", _operation("plus", x, y), _number(side))
    request = FloorProblemRequest.model_validate({
        "schema": "aura.floor_problem.v1", "fuel": 25_000, "space": 4,
        "problem": {"kind": "transition", "repeat": 10**40 + 1,
                    "state_space": {"x": {"start": 0, "stop": side}, "y": {"start": 0, "stop": side}},
                    "changes": {"x": {"source": "y", "scale": 1, "offset": 1},
                                "y": {"source": "x", "scale": 1, "offset": -1}},
                    "result_observation": {
                        "hypothesis": total,
                        "probes": {"ordering": {"measure": _operation("below", x, y), "cost_in_bits": 0.0},
                                   "total": {"measure": total, "cost_in_bits": 0.0}},
                    }},
    })
    result = solve_floor_problem(request)
    assert result["status"] == "proved", result
    observation = result["observation"]
    assert observation["counting_method"] == "affine_lattice"
    assert observation["population"] == str(side**2)
    assert observation["best_measurement"] == "total"
    # The translated comparison is y + 1 < x - 1, so the two-coordinate
    # triangle has a shortened edge even after the large odd repetition.
    assert sum(map(int, observation["joint_counts"]["ordering"]["1"].values())) == (side - 2) * (side - 3) // 2


def test_affine_equality_and_its_complement_condition_rare_states_exactly():
    side = 10**34
    x, y = _given(1), _given(0)
    diagonal = _operation("same as", _operation("plus", x, y), _number(side - 1))
    ordering = _operation("below", x, y)
    raw = {"schema": "aura.floor_problem.v1", "fuel": 25_000, "space": 4, "problem": {
        "kind": "observation",
        "state_space": {"x": {"start": 0, "stop": side}, "y": {"start": 0, "stop": side}},
        "hypothesis": diagonal,
        "probes": {
            "equals": {"measure": diagonal, "cost_in_bits": 0.0},
            "ordering": {"measure": ordering, "cost_in_bits": 0.0},
            "same_coordinate": {"measure": _operation("same as", x, y), "cost_in_bits": 0.0},
        },
    }}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved", result
    assert result["counting_method"] == "affine_lattice"
    assert result["hypothesis_counts"] == {"0": str(side**2 - side), "1": str(side)}
    assert result["joint_counts"]["ordering"]["1"]["1"] == str(side // 2)

    raw["problem"]["readings"] = [{"probe": "equals", "value": 0}]
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved", result
    assert result["population"] == str(side**2 - side)
    assert result["joint_counts"]["ordering"]["1"] == {"0": str(side * (side - 2) // 2)}
    # The excluded diagonal has odd coordinate sum. Every equal-coordinate point remains.
    assert result["joint_counts"]["same_coordinate"]["1"] == {"0": str(side)}

    raw["problem"]["readings"][0]["value"] = 1
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved", result
    assert result["joint_counts"]["same_coordinate"] == {"0": {"1": str(side)}}
    assert result["joint_counts"]["ordering"]["1"] == {"1": str(side // 2)}


async def test_unified_chat_counts_joint_residues_across_many_exact_copies():
    repetitions = 10**25
    period = 127
    raw = {
        "schema": "aura.floor_problem.v1",
        "fuel": 20_000,
        "space": period,
        "problem": {
            "kind": "observation",
            "state_space": {"column": {"start": 0, "stop": period * repetitions + 1}},
            "hypothesis": _operation("left over", _given(0), _number(period)),
            "probes": {
                "offset": {"measure": _operation("left over", _operation("plus", _given(0), _number(1)), _number(period)),
                           "cost_in_bits": 0.0},
            },
        },
    }
    with recording_turn("periodic-observation", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)

    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["population"] == str(period * repetitions + 1)
    assert receipt["joint_counts"]["offset"] == {
        str((value + 1) % period): {str(value): str(repetitions + (value == 0))} for value in range(period)
    }
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert not turn.model_generation


def _multi_residue_request(extent):
    x = _given(0)
    return {
        "schema": "aura.floor_problem.v1",
        "fuel": 1000,
        "space": 2,
        "problem": {
            "kind": "observation",
            "state_space": {"x": {"start": -extent, "stop": extent + 1, "step": 4}, "label": [0, 1]},
            "refutations": [{"where": {"x": [28], "label": [0]}, "because": "one excluded observation"}],
            "hypothesis": _given(1),
            "probes": {
                "first": {"measure": _operation("left over", _operation("plus", _operation("times", _number(3), x),
                                                                        _number(1)), _number(18)), "cost_in_bits": 0.0},
                "second": {"measure": _operation("left over", _operation("minus", x, _number(3)), _number(-10)),
                           "cost_in_bits": 0.0},
                "label": {"measure": _given(1), "cost_in_bits": 0.0},
            },
            "readings": [{"probe": "first", "value": 13}, {"probe": "second", "value": -5}],
        },
    }


async def test_native_observation_intersects_two_modular_readings_at_huge_scale():
    extent = 10**35
    raw = _multi_residue_request(extent)
    with recording_turn("combined residue observations", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)

    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    # The constraints jointly give x = 28 (mod 60); one surviving x/label
    # pair was excluded before either measurement.
    count = (extent - 28) // 60 - (-extent - 1 - 28) // 60
    assert receipt["hypothesis_counts"] == {"0": str(count - 1), "1": str(count)}
    assert receipt["readings"][-1]["remaining"] == str(2 * count - 1)
    assert receipt["work"] < raw["fuel"]
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert not turn.model_generation


def test_conditioned_residues_reach_the_next_floor_program_as_exact_domains():
    raw = _multi_residue_request(10**35)
    problem = raw["problem"]
    residue = _operation("left over", _given(0), _number(60))
    problem["hypothesis"] = residue
    problem["probes"]["combined"] = {"measure": residue, "cost_in_bits": 0.0}

    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))

    assert result["status"] == "proved", result
    assert result["hypothesis_counts"] == {"28": result["population"]}
    assert result["joint_counts"]["combined"] == {"28": {"28": result["population"]}}
    assert result["readings"][-1]["remaining"] == result["population"]


def test_third_modular_reading_conflicting_only_with_prior_readings_is_refuted():
    raw = _multi_residue_request(10**35)
    problem = raw["problem"]
    problem["probes"]["third"] = {"measure": _operation("left over", _given(0), _number(20)), "cost_in_bits": 0.0}
    problem["readings"].append({"probe": "third", "value": 0})

    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "refuted"
    assert result["conflicting_reading"] == {"probe": "third", "value": 0}
    assert [reading["probe"] for reading in result["readings"]] == ["first", "second"]


@pytest.mark.asyncio
async def test_chat_counts_coupled_residues_without_visiting_the_retained_positions():
    side = 60 * 10**34
    x, y, z = (_given(index) for index in (2, 1, 0))

    def remainder(expression, modulus):
        return _operation("left over", expression, _number(modulus))

    def scaled(coefficient, axis):
        return _operation("times", _number(coefficient), axis)

    hypothesis = remainder(_operation("minus", _operation("plus", x, scaled(2, y)), z), 5)
    first = remainder(_operation("plus", x, y), 4)
    second = remainder(_operation("plus", _operation("minus", scaled(2, x), y), z), -3)
    measurement = remainder(_operation("plus", _operation("minus", x, y), scaled(3, z)), 5)
    raw = {
        "schema": "aura.floor_problem.v1",
        "fuel": 150_000,
        "space": 2,
        "problem": {
            "kind": "observation",
            "state_space": {name: {"start": 0, "stop": side} for name in ("x", "y", "z")},
            "refutations": [{"where": {"x": [2], "y": [0], "z": [1]}, "because": "one excluded state"}],
            "hypothesis": hypothesis,
            "probes": {
                "first": {"measure": first, "cost_in_bits": 0.0},
                "second": {"measure": second, "cost_in_bits": 0.0},
                "next": {"measure": measurement, "cost_in_bits": 0.0},
                "identical": {"measure": hypothesis, "cost_in_bits": 0.0},
            },
            "readings": [{"probe": "first", "value": 2}, {"probe": "second", "value": -1}],
        },
    }
    with recording_turn("coupled lattice measurements", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved", reply
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    # The mod-4 and mod-3 choices are independent by CRT. The two mod-5
    # measurements are independent because their coefficient rows have rank two.
    cell = side**3 // (4 * 3 * 5 * 5)
    assert receipt["counting_method"] == "cyclic_residue_distribution"
    assert receipt["readings"][-1]["remaining"] == str(side**3 // 12 - 1)
    assert receipt["joint_counts"]["next"] == {
        str(reading): {str(value): str(cell - (reading == 0 and value == 1)) for value in range(5)}
        for reading in range(5)
    }
    assert receipt["joint_counts"]["identical"]["1"] == {"1": str(5 * cell - 1)}
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert not turn.model_generation


async def test_chat_counts_incomplete_cycles_without_crossing_their_residue_tables():
    modulus, phase = 1024, 100
    x_cycles, y_cycles = 10**52, 10**51
    x_tail, y_tail = 681, 779
    residue = _operation("left over", _operation("plus", _given(0), _given(1)), _number(modulus))
    raw = {
        "schema": "aura.floor_problem.v1",
        "fuel": 120_000,
        "space": 2,
        "problem": {
            "kind": "observation",
            "state_space": {
                "x": {"start": -modulus * x_cycles, "stop": x_tail},
                "y": {"start": 0, "stop": modulus * y_cycles + y_tail},
            },
            "hypothesis": residue,
            "probes": {"observed": {"measure": residue, "cost_in_bits": 0.0}},
            "readings": [{"probe": "observed", "value": phase}],
        },
    }

    with recording_turn("partially covered residue cycles", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved", reply
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])

    uniform = modulus * x_cycles * y_cycles + x_cycles * y_tail + y_cycles * x_tail

    def tail_pairs_at(total):
        return max(0, min(x_tail - 1, total) - max(0, total - y_tail + 1) + 1)

    expected = str(uniform + tail_pairs_at(phase) + tail_pairs_at(phase + modulus))
    assert receipt["counting_method"] == "cyclic_residue_distribution"
    assert receipt["readings"][-1]["remaining"] == expected
    assert receipt["hypothesis_counts"] == {str(phase): expected}
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert not turn.model_generation


def test_residue_distributions_match_enumeration_for_signed_and_strided_regions():
    from collections import Counter
    from itertools import product

    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions
    from core.cognition.integer_residue_count import AffineResidue, count_integer_residues

    domains = (
        (range(-6, 6), range(-9, 3)),
        (range(-6, 7, 2), range(-9, 6, 3)),
        (IntegerProgressions((range(-6, -2, 2), range(1, 8, 2))), {-9, 0, 4}),
        (range(-7, 13, 2), IntegerProgressions((range(-29, -17, 3), range(1, 10, 3), range(20, 30, 2)))),
    )
    for (xs, ys), (a, b) in product(domains, ((4, -3), (2, 6), (-7, 5), (24, -12))):
        worlds = IntegerPossibilities({"x": xs, "y": ys})
        worlds.exclude_products((({"x": {next(iter(xs))}, "y": {next(iter(ys))}}, "one observed exclusion"),))
        forms = (AffineResidue(AffineExpression((("x", -2), ("y", 3)), -1), a),
                 AffineResidue(AffineExpression((("x", 1), ("y", -1)), 3), b))
        expected = Counter(
            ((-2 * x + 3 * y - 1) % a, (x - y + 3) % b)
            for x, y in product(xs, ys) if worlds.count(x=x, y=y)
        )
        assert count_integer_residues(worlds, forms, work=AffineWork(15_000, 128)) == expected


def test_gapped_strided_axes_keep_their_exact_modular_population():
    from math import gcd

    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions, choices_size
    from core.cognition.integer_residue_count import AffineResidue, count_integer_residues

    modulus = 1024
    xs = range(-modulus * 10**47, 681)
    ys = IntegerProgressions((
        range(-modulus * 10**50 + 1, 733, 2),
        range(2049, modulus * 10**51 + 441, 2),
        range(modulus * 10**53 + 1, modulus * 10**54 + 987, 3),
    ))
    worlds = IntegerPossibilities({"x": xs, "y": ys})
    forms = (AffineResidue(AffineExpression((("x", 1), ("y", 1)), 0), modulus),)
    counts = count_integer_residues(worlds, forms, work=AffineWork(60_000, 512))

    def occurrences(axis, residue):
        distance = residue - axis.start
        common = gcd(axis.step, modulus)
        if distance % common:
            return 0
        period = modulus // common
        first = (distance // common * pow(axis.step // common, -1, period)) % period
        return max(0, 1 + (choices_size(axis) - 1 - first) // period)

    for phase in (0, 1, 40, 100, 700, 1023):
        assert counts[(phase,)] == sum(
            occurrences(xs, residue) * sum(occurrences(piece, phase - residue) for piece in ys.pieces)
            for residue in range(modulus)
        )
    assert sum(counts.values()) == choices_size(xs) * choices_size(ys)


@pytest.mark.parametrize("scale,modulus", [(-6, 12), (5, -7), (0, -9), (6, 9)])
def test_modular_reading_matches_literal_floor_across_strides_and_exclusions(scale, modulus):
    from core.cognition.floor_affine_observation import restrict_modular_reading
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import Code

    domain = range(-22, 37, 4)
    worlds = IntegerPossibilities({"x": domain, "other": range(2)})
    worlds.exclude_products([({"x": [domain[2]], "other": [1]}, "one measured exclusion")])
    # Applying a term in another coordinate frame must keep the argument's
    # dependency. The residue sees scale*x - 3 in the original frame.
    argument = Code("minus", (Code("times", (Code("a number", value=scale),
                                             Code("the one it was given", value=0))),
                              Code("a number", value=3)))
    body = Code("left over", (Code("the one it was given", value=0), Code("a number", value=modulus)))
    probe = OpenFloorProgram(Code("of", (Code("given a thing", (body,)), argument)), ("x",))

    for value in range(-abs(modulus), abs(modulus) + 1):
        restriction, spent = restrict_modular_reading(probe, value, worlds, fuel=1500, integer_bits=48)
        assert restriction is not None and restriction.worlds is not None
        assert spent + restriction.work <= 1500
        points = [x for x in domain if (scale * x - 3) % modulus == value]
        assert restriction.worlds.count() == 2 * len(points) - (domain[2] in points)
