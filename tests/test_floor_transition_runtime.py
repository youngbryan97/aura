import json
from hashlib import sha256

import pytest

from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
from core.verify.turn_receipt import recording_turn
from interface.routes.chat_preflight import _read_native_chat_answer


def _raw() -> dict:
    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "transition",
            "state_space": {"age": {"start": 0, "stop": 10**30}, "level": [0, 1], "position": [0, 1]},
            "changes": {"age": {"scale": 0, "offset": 0}, "position": {"scale": -2, "offset": 9}},
            "refutations": [
                {"where": {"level": [1], "position": [0]}, "because": "incompatible state"},
                {"where": {"age": [0], "level": [0], "position": [0]}, "because": "previous reading"},
            ],
            "observations": {"age": 0},
        },
    }


async def test_native_chat_verifies_a_many_to_one_transition():
    raw = _raw()
    with recording_turn("transition", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)

    assert reply is not None and reply.status == "floor_proved"
    assert "3 distinct possible states" in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["source_count"] == str(3 * 10**30 - 1)
    assert receipt["retained_count"] == "3"
    assert len(receipt["support"]["signed_products"]) == 2
    [outcome] = turn.as_dict()["floor_problem_outcomes"]
    assert outcome["kind"] == "transition" and not turn.model_generation


async def test_floor_pulls_back_an_entire_target_family_without_expanding_untouched_axes():
    extent = 10**44
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "preimage",
        "state_space": {"x": {"start": 0, "stop": 50}, "tag": {"start": 0, "stop": extent}},
        "refutations": [{"where": {"tag": [0], "x": [8, 12]}, "because": "excluded source pair"}],
        "target": {
            "state_space": {"p": {"start": 1, "stop": 30, "step": 3}, "q": {"start": -10, "stop": 30}, "flag": [5, 6]},
            "refutations": [{"where": {"p": [10, 22]}, "because": "excluded arrivals"}],
        },
        "changes": {
            "p": {"source": "x", "scale": 2, "offset": 0},
            "q": {"source": "x", "scale": -1, "offset": 11},
            "flag": {"scale": 0, "offset": 6},
        },
    }}
    # p is one of {4, 10, 16, 22, 28}. The target excludes 10 and 22.
    # Only one of the two source exclusions lies over an admitted x.
    expected = 3 * extent - 1
    with recording_turn("preimage", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved" and str(expected) in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["retained_count"] == str(expected)
    assert not turn.model_generation

    limited = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "fuel": 2}))
    assert limited["status"] == "unresolved" and "support" not in limited
    raw["problem"]["changes"]["flag"]["offset"] = 3
    empty = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert empty["status"] == "proved" and empty["retained_count"] == "0"


def test_preimage_distinguishes_any_legal_choice_from_every_legal_reply():
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "preimage",
        "state_space": {"x": {"start": 0, "stop": 20}},
        "target": {"state_space": {"x": [4, 5, 6, 7, 10]}},
        "actions": {
            "walk": {"where": {"x": {"start": 1, "stop": 8}},
                     "changes": {"x": {"scale": 1, "offset": 2}}},
            "slide": {"where": {"x": {"start": 4, "stop": 11}},
                      "changes": {"x": {"scale": 1, "offset": -1}}},
        },
    }}
    allowed = [4, 5, 6, 7, 10]
    moves = {x: [value for enabled, value in ((1 <= x < 8, x + 2), (4 <= x < 11, x - 1)) if enabled]
             for x in range(20)}
    for quantifier, test in (("any", any), ("all", all)):
        raw["problem"]["quantifier"] = quantifier
        expected = [x for x, successors in moves.items() if successors and test(out in allowed for out in successors)]
        proof = solve_floor_problem(FloorProblemRequest.model_validate(raw))
        assert proof["status"] == "proved" and proof["quantifier"] == quantifier
        assert proof["retained_count"] == str(len(expected))


def test_symbolic_reachability_closes_a_large_family_and_preserves_partial_bounds():
    extent = 10**44
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "preimage", "closure_rounds": 8,
        "state_space": {"x": {"start": 0, "stop": 5}, "tag": {"start": 0, "stop": extent}},
        "target": {"state_space": {"x": [4], "tag": {"start": 0, "stop": extent}}},
        "actions": {
            "forward": {"where": {"x": {"start": 0, "stop": 4}},
                        "changes": {"x": {"scale": 1, "offset": 1}}},
            "linger": {"where": {"x": [1]}},
        },
    }}
    def solve():
        return solve_floor_problem(FloorProblemRequest.model_validate(raw))

    exact = solve()
    assert exact["status"] == "proved" and exact["retained_count"] == str(5 * extent)
    assert exact["newly_reached_by_round"] == [str(extent)] * 5
    raw["problem"]["quantifier"] = "all"
    exact = solve()
    assert exact["status"] == "proved" and exact["retained_count"] == str(3 * extent)
    assert exact["newly_reached_by_round"] == [str(extent)] * 3
    raw["problem"]["closure_rounds"] = 1
    partial = solve()
    assert partial["status"] == "unresolved" and partial["proved_reachable_count"] == str(2 * extent)
    assert "retained_count" not in partial


async def test_symbolic_invariant_proves_all_subject_to_choice_and_finds_a_boundary_witness():
    from copy import deepcopy

    extent = 10**44
    tag = {"start": 0, "stop": extent}
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "preimage",
        "state_space": {"x": [0, 1, 2], "turn": [0, 1], "tag": tag},
        "target": {"state_space": {"x": [0, 1], "turn": [0, 1], "tag": tag}},
        "initial": {"state_space": {"x": [0], "turn": [0], "tag": tag}},
        "opposing_states": {"state_space": {"x": [0, 1, 2], "turn": [1], "tag": tag}},
        "actions": {
            "hold": {"changes": {"turn": {"scale": -1, "offset": 1}}},
            "bad friendly move": {"where": {"x": [1], "turn": [0]}, "changes": {"x": {"scale": 1, "offset": 1}}},
        },
    }}
    with recording_turn("symbolic invariant", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved" and "any number of steps" in reply.text
    assert not turn.model_generation
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["invariant"]["status"] == "proved"
    assert receipt["retained_count"] == str(4 * extent)

    adverse = deepcopy(raw)
    adverse["problem"]["actions"]["bad friendly move"]["where"]["turn"] = [1]
    with recording_turn("symbolic invariant pressure test", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(adverse), None, floor_only=True)
    assert reply is not None and reply.status == "floor_refuted" and not turn.model_generation
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["invariant"]["status"] == "refuted"
    assert receipt["invariant"]["breaches"]["continuation_fails"] == {
        "count": str(extent), "counterexample": {"x": 1, "turn": 1, "tag": 0},
    }
    assert receipt["invariant"]["continuation_witness"] == {"quantifier": "all", "legal_actions": [
        {"action": "hold", "successor": {"x": 1, "turn": 0, "tag": 0}, "inside": True},
        {"action": "bad friendly move", "successor": {"x": 2, "turn": 1, "tag": 0}, "inside": False},
    ]}
    assert receipt["retained_count"] == str(3 * extent)

    outside = deepcopy(raw)
    outside["problem"]["target"]["state_space"]["x"] = [0, 1, 3]
    outside["problem"]["initial"]["state_space"]["x"] = [3]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(outside))
    assert receipt["invariant"]["breaches"]["initial_outside"]["count"] == str(extent)
    assert receipt["invariant"]["breaches"]["candidate_outside_scope"]["count"] == str(2 * extent)


async def test_floor_synthesizes_checked_safety_policy_without_enumerating_the_population():
    extent = 10**44
    tags = {"start": 0, "stop": extent}

    def region(levels):
        return {"state_space": {"level": levels, "tag": tags}}

    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "preimage", **region([0, 1, 2, 3, 4]),
        "target": region([0, 1, 2, 3, 4]), "initial": region([0]), "forbidden": region([4]), "invariant_rounds": 4,
        "opposing_states": region([1, 3]),
        "actions": {
            "hold": {"where": {"level": [0, 1, 3]}},
            "advance": {"where": {"level": [1, 2, 3]}, "changes": {"level": {"scale": 1, "offset": 1}}},
        },
    }}
    with recording_turn("symbolic safety synthesis", phases_available=()) as turn:
        result = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert result is not None and result.status == "floor_proved" and not turn.model_generation
    checked = json.loads(result.text.split("\n```json\n")[1].split("\n```")[0])
    assert checked["retained_count"] == str(extent)
    invariant = checked["invariant"]
    assert invariant["excluded_by_round"] == [str(extent)] * 3
    assert invariant["breaches"]["forbidden_overlap"] == {"count": "0"}
    assert set(invariant["policy"]) == {"hold"}

    original = raw["problem"]
    shallow = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": {**original, "invariant_rounds": 2}}))
    assert shallow["status"] == "unresolved" and "invariant" not in shallow
    assert shallow["excluded_from_safety_candidate_count"] == str(2 * extent)
    contested = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": {**original, "initial": region([1])}}))
    assert contested["status"] == "refuted" and contested["invariant"]["breaches"]["initial_outside"]["count"] == str(extent)

    with_stop = {**original, "acceptable_stops": region([2]), "initial": region([1]),
                 "actions": {**original["actions"], "advance": {"where": {"level": [1, 3]},
                             "changes": {"level": {"scale": 1, "offset": 1}}}}}
    stopping = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": with_stop}))
    assert stopping["status"] == "proved" and stopping["retained_count"] == str(3 * extent)
    assert stopping["invariant"]["acceptable_stops_count"] == str(extent)
    with pytest.raises(ValueError, match="no enabled action"):
        solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": {**with_stop, "acceptable_stops": region([1])}}))


def test_symbolic_attractor_agrees_with_alternating_choices_on_every_position():
    from itertools import product

    world = {"x": list(range(7)), "turn": [0, 1]}
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "preimage", "closure_rounds": 14, "state_space": world,
        "target": {"state_space": {"x": [5], "turn": [0, 1]}},
        "opposing_states": {"state_space": {"x": list(range(7)), "turn": [1]}},
        "actions": {
            "advance": {"where": {"x": list(range(5))}, "changes": {
                "x": {"scale": 1, "offset": 1}, "turn": {"scale": -1, "offset": 1},
            }},
            "stall": {"where": {"x": [2], "turn": [1]}},
            "jump": {"where": {"x": [1], "turn": [0]}, "changes": {
                "x": {"scale": 1, "offset": 2}, "turn": {"scale": -1, "offset": 1},
            }},
            "reset": {"where": {"x": [3], "turn": [1]}, "changes": {
                "x": {"scale": 0, "offset": 0}, "turn": {"scale": 0, "offset": 0},
            }},
        },
    }}
    positions = list(product(range(7), [0, 1]))
    target = {(5, 0), (5, 1)}

    def replies(x, turn):
        if x < 5:
            yield x + 1, 1 - turn
        if (x, turn) == (2, 1):
            yield x, turn
        if (x, turn) == (1, 0):
            yield x + 2, 1 - turn
        if (x, turn) == (3, 1):
            yield 0, 0

    while True:
        grown = target | {state for state in positions if (moves := tuple(replies(*state)))
                          and (all if state[1] else any)(move in target for move in moves)}
        if grown == target:
            break
        target = grown
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved" and result["quantifier"] == "by_owner"
    assert result["retained_count"] == str(len(target))
    terms = result["support"]["signed_products"]
    for state in positions:
        matches = sum(term["weight"] for term in terms if all(
            name not in term["axes"] or value in term["axes"][name]["values"]
            for name, value in zip(("x", "turn"), state, strict=True)
        ))
        assert matches == int(state in target)


async def test_floor_interaction_decomposition_separates_binary_component_groups():
    from itertools import product

    names = [*("a", "b", "c", "d", "e"), *(f"idle{i}" for i in range(43))]
    # Counted from the last one declared, as every other kind counts them.
    axes = [{"head": "the one it was given", "value": len(names) - 1 - i} for i in range(5)]
    a, b, c, d, e = axes

    def number(value):
        return {"head": "a number", "value": value}

    def op(head, left, right):
        return {"head": head, "parts": [left, right]}

    ab = op("times", a, b)
    abc = op("times", ab, c)
    de = op("times", d, e)
    polynomial = op("plus", number(2), op("plus", op("times", number(3), a), op("plus",
        op("times", number(5), ab), op("plus", op("times", number(7), abc),
        op("plus", op("times", number(11), de), op("minus", op("times", d, d), d))))))
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "interactions", "variables": names, "polynomial": polynomial, "removed": ["b"],
        "partition": [["a", "b"], ["c"], ["d", "e"], names[5:]],
    }}
    with recording_turn("collective interaction", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved" and not turn.model_generation
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["configurations"] == str(2**48)
    assert receipt["independent_components"] == [["a", "b", "c"], ["d", "e"]]
    assert receipt["irrelevant_components"] == sorted(names[5:])
    assert receipt["baseline"] == "2" and receipt["full_value"] == "28" and receipt["removal_effect"] == "12"
    assert receipt["partition_preserves_additive_output"] is False
    assert receipt["crossing_interaction"] == {"components": ["a", "b", "c"], "coefficient": "7"}
    for state in product((0, 1), repeat=5):
        x, y, z, u, v = state
        enabled = {name for name, bit in zip(names[:5], state, strict=True) if bit}
        represented = int(receipt["baseline"]) + sum(
            int(row["coefficient"]) for row in receipt["terms"] if enabled.issuperset(row["components"])
        )
        assert represented == 2 + 3*x + 5*x*y + 7*x*y*z + 11*u*v


async def test_floor_addresses_distinct_groups_and_preserves_its_fuel_limit():
    problem = {"kind": "distinct_placements", "slots": 1000, "groups": {"trays": 2, "controller": 1},
               "placement": {"trays": [9, 8], "controller": [6]}}
    raw = {"schema": "aura.floor_problem.v1", "problem": problem}
    with recording_turn("placements", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    assert "collision-free placements" in reply.text
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["placement"] == {"controller": ["6"], "trays": ["8", "9"]}
    decoded = {key: value for key, value in problem.items() if key != "placement"}
    decoded["address"] = receipt["address"]
    assert solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": decoded}))["placement"] == receipt["placement"]
    open_result = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "problem": decoded, "fuel": 1}))
    assert open_result["status"] == "unresolved" and "address" not in open_result
    [outcome] = turn.as_dict()["floor_problem_outcomes"]
    assert outcome["kind"] == "distinct_placements" and not turn.model_generation


def test_reconciliation_uses_joint_support_and_leaves_budget_limits_open():
    raw = _raw()
    raw["problem"]["observations"].update(level=1, position=9)
    assert solve_floor_problem(FloorProblemRequest.model_validate(raw))["status"] == "refuted"

    raw["problem"]["observations"]["level"] = 0
    assert solve_floor_problem(FloorProblemRequest.model_validate(raw))["retained_count"] == "1"

    raw["fuel"] = 2
    limited = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert limited["status"] == "unresolved" and limited["work"] <= 2
    assert "support" not in limited


def test_consecutive_transitions_carry_observations_forward():
    raw = _raw()
    raw["problem"]["observations"]["position"] = 7
    raw["problem"]["following"] = [
        {"changes": {"position": {"scale": 1, "offset": 2}}, "observations": {"position": 9}},
        {"changes": {"level": {"scale": 0, "offset": 0}}, "observations": {"level": 0}},
    ]
    proved = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert proved["status"] == "proved"
    assert [step["retained_count"] for step in proved["completed_steps"]] == ["2", "2", "1"]
    assert proved["retained_count"] == "1"

    # The unconditioned source could reach eleven. The prior reading ruled
    # out every predecessor of eleven before the later transition.
    raw["problem"]["following"][0]["observations"]["position"] = 11
    conflict = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert conflict["status"] == "refuted" and conflict["conflict_step"] == 2
    assert len(conflict["completed_steps"]) == 1


async def test_native_chat_proves_a_routed_observation_on_a_huge_symbolic_domain():
    raw = _raw()
    raw["problem"]["changes"] = {
        "age": {"scale": 0, "offset": 0},
        "level": {"source": "position", "scale": 1, "offset": 0},
        "position": {"source": "level", "scale": -2, "offset": 9},
    }
    raw["problem"]["observations"] = {"level": 0, "position": 7}
    with recording_turn("routed-transition", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_refuted"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["retained_count"] == "0"
    assert receipt["source_count"] == str(3 * 10**30 - 1)
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert not turn.model_generation

    raw["problem"]["observations"]["position"] = 9
    replacement = FloorProblemRequest.model_validate(raw)
    assert not floor_receipt_matches(receipt, replacement)
    assert solve_floor_problem(replacement)["retained_count"] == "1"


def test_same_axis_requests_retain_their_earlier_receipt_identity():
    raw = _raw()
    request = FloorProblemRequest.model_validate(raw)
    body = request.model_dump(mode="json", by_alias=True)
    for change in body["problem"]["changes"].values():
        change.pop("source")
    body["problem"].pop("result_symmetry")
    body["problem"].pop("result_observation")
    body["problem"].pop("repeat")
    previous = sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert solve_floor_problem(request)["request_sha256"] == previous
    raw["problem"]["changes"]["position"]["source"] = "position"
    assert solve_floor_problem(FloorProblemRequest.model_validate(raw))["request_sha256"] == previous


async def test_a_shared_predecessor_keeps_relations_through_later_affine_steps():
    extent = 10**30
    raw = {
        "schema": "aura.floor_problem.v1", "fuel": 1500,
        "problem": {
            "kind": "transition", "state_space": {
                "x": {"start": 0, "stop": extent}, "y": [0, 1], "z": [0, 1, 2],
            },
            "changes": {"y": {"source": "x", "scale": -2, "offset": 5}},
            "refutations": [{"where": {"x": [1], "z": [2]}, "because": "ruled out predecessor"}],
            "following": [{
                "changes": {
                    "x": {"scale": 0, "offset": 0}, "z": {"scale": 0, "offset": 0},
                    "y": {"scale": 3, "offset": -2},
                },
                "observations": {"y": 1, "x": 0, "z": 0},
            }],
        },
    }
    with recording_turn("shared-predecessor", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["completed_steps"] == [
        {"transition_count": str(3 * extent - 1), "retained_count": str(3 * extent - 1)},
        {"transition_count": str(extent), "retained_count": "1"},
    ]
    assert receipt["support"]["schema"] == "aura.floor_affine_support.v1"
    assert receipt["support"]["coordinates"] == {
        "x": {"source": None, "scale": 0, "offset": 0},
        "y": {"source": "x", "scale": -6, "offset": 13},
        "z": {"source": None, "scale": 0, "offset": 0},
    }
    assert set(receipt["support"]["envelope"]) == {"x"}
    assert not turn.model_generation

    for observed in ({"x": 3, "y": 1}, {"x": 1, "z": 2}, {"y": 2}):
        raw["problem"]["observations"] = observed
        conflict = solve_floor_problem(FloorProblemRequest.model_validate(raw))
        assert conflict["status"] == "refuted" and conflict["conflict_step"] == 1

    raw["problem"].pop("observations")
    raw["problem"]["following"][0]["observations"]["x"] = 1
    conflict = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert conflict["status"] == "refuted" and conflict["conflict_step"] == 2


def test_transition_leaves_oversized_intermediate_states_unresolved():
    raw = _raw()
    raw["problem"]["following"] = [
        {"changes": {"position": {"scale": 1, "offset": 1 << 4080}}},
        {"changes": {"position": {"scale": 1 << 40, "offset": 0}}},
    ]
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "unresolved"
    assert "integer budget" in result["reason"]
    assert len(result["completed_steps"]) == 2 and "support" not in result


async def test_coupled_coordinates_and_later_observations_use_the_same_exact_support():
    extent = 10**40
    problem = {
        "kind": "transition",
        "state_space": {"x": {"start": 0, "stop": extent}, "y": {"start": 0, "stop": extent}},
        "changes": {
            "x": {"coefficients": {"x": 1, "y": 1}},
            "y": {"coefficients": {"x": 1, "y": -1}},
        },
        "refutations": [{"where": {"x": [4], "y": [3]}, "because": "observed excluded predecessor"}],
        "following": [{
            "changes": {
                "x": {"coefficients": {"x": 2, "y": 1}, "offset": 5},
                "y": {"scale": 1, "offset": 0},
            },
            "observations": {"x": 16, "y": 1},
        }],
    }
    raw = {"schema": "aura.floor_problem.v1", "fuel": 2000, "problem": problem}
    with recording_turn("coupled-state", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["completed_steps"] == [
        {"transition_count": str(extent**2 - 1), "retained_count": str(extent**2 - 1)},
        {"transition_count": str(extent**2 - 1), "retained_count": "1"},
    ]
    assert receipt["support"]["schema"] == "aura.floor_affine_support.v2"
    assert receipt["support"]["coordinates"] == {
        "x": {"coefficients": {"x": 3, "y": 1}, "offset": 5},
        "y": {"coefficients": {"x": 1, "y": -1}, "offset": 0},
    }
    assert receipt["support"]["envelope"] == {"x": {"values": [3]}, "y": {"values": [2]}}
    assert not turn.model_generation

    for x in (17, 20):
        problem["following"][0]["observations"]["x"] = x
        result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
        assert result["status"] == "refuted" and result["conflict_step"] == 2


def test_coupled_affine_proof_keeps_uncounted_images_open_and_counts_an_observed_sum():
    raw = {"schema": "aura.floor_problem.v1", "fuel": 300, "problem": {
        "kind": "transition",
        "state_space": {"x": {"start": 0, "stop": 10**20}, "y": {"start": 0, "stop": 10**20}},
        "changes": {"x": {"coefficients": {"x": 1, "y": 1}}, "y": {"scale": 0, "offset": 0}},
        "refutations": [{"where": {"x": [0], "y": [0]}, "because": "excluded a source pair"}],
    }}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "unresolved" and "kernel" in result["reason"]
    raw["problem"].pop("refutations")
    raw["problem"]["changes"].pop("y")
    raw["problem"]["state_space"]["z"] = {"start": 0, "stop": 10**20}
    raw["problem"]["changes"]["x"]["coefficients"]["z"] = 1
    raw["problem"]["observations"] = {"x": 2}
    raw["fuel"] = 8_000
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved" and result["retained_count"] == "6"
    assert result["support"]["schema"] == "aura.floor_affine_support.v3"

    problem = raw["problem"]
    problem["following"] = [{"changes": {"x": {"scale": 1, "offset": 5}}, "observations": {"x": 7}}]
    raw["fuel"] = 30_000
    assert solve_floor_problem(FloorProblemRequest.model_validate(raw))["retained_count"] == "6"
    problem["following"][0]["observations"]["x"] = 8
    rejected = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert rejected["status"] == "refuted" and rejected["conflict_step"] == 2



def test_rank_one_groups_share_exact_sum_coordinates_and_carry_later_readings():
    extent = 10**25
    width = 3 * (extent - 1) + 1
    raw = {"schema": "aura.floor_problem.v1", "fuel": 15_000, "problem": {
        "kind": "transition",
        "state_space": {name: {"start": 0, "stop": extent} for name in ("x", "y", "z", "w")},
        "changes": {
            "x": {"coefficients": {"x": 1, "y": 2}},
            "y": {"coefficients": {"x": -2, "y": -4}, "offset": 7},
            "z": {"coefficients": {"z": 1, "w": 2}},
            "w": {"scale": 0, "offset": 0},
        },
        "following": [{"changes": {}, "observations": {"y": 7 - 2 * extent, "z": extent + 2}}],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert result["status"] == "proved", result
    assert floor_receipt_matches(result, request)
    assert result["source_count"] == str(extent**4)
    assert result["completed_steps"][0]["transition_count"] == str(width**2)
    assert result["retained_count"] == "1"
    assert result["support"]["coordinates"]["y"] == {"coefficients": {"x": -2}, "offset": 7}
    assert result["support"]["envelope"] == {"x": {"values": [extent]}, "z": {"values": [extent + 2]}}
    assert result["work"] < 1_000

    raw["problem"]["following"][0]["observations"]["x"] = extent + 1
    conflict = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert conflict["status"] == "refuted" and conflict["conflict_step"] == 2


def test_rank_one_reduction_leaves_holes_and_an_exact_scan_handles_small_overlapping_sums():
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "transition",
        "state_space": {"a": [0, 2, 4], "b": [0, 3, 6]},
        "changes": {"a": {"coefficients": {"a": 1, "b": 1}}, "b": {"scale": 0, "offset": 0}},
    }}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    exact = sorted({a + b for a in (0, 2, 4) for b in (0, 3, 6)})
    assert result["status"] == "proved"
    assert result["support"]["envelope"] == {"a": {"values": exact}}
    assert result["retained_count"] == str(len(exact))

    problem = raw["problem"]
    problem["observations"] = {"a": 1}
    assert solve_floor_problem(FloorProblemRequest.model_validate(raw))["status"] == "refuted"
    problem.pop("observations")
    problem["state_space"]["c"] = [0, 1, 2]
    problem["changes"]["b"] = {"coefficients": {"b": 1, "c": 1}}
    problem["changes"]["c"] = {"scale": 0, "offset": 0}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    images = {(a + b, b + c) for a in (0, 2, 4) for b in (0, 3, 6) for c in (0, 1, 2)}
    assert result["status"] == "proved" and result["retained_count"] == str(len(images)), result


def test_overlapping_sums_quotient_one_kernel_direction_in_a_large_stepped_box():
    extent = 10**30
    raw = {"schema": "aura.floor_problem.v1", "fuel": 15_000, "problem": {
        "kind": "transition",
        "state_space": {name: {"start": 0, "stop": extent * step, "step": step}
                        for name, step in (("a", 2), ("b", 3), ("c", 5))},
        "changes": {
            "a": {"coefficients": {"a": 1, "b": 1}},
            "b": {"coefficients": {"b": 1, "c": 1}},
            "c": {"scale": 0, "offset": 0},
        },
        "following": [
            {"changes": {"a": {"scale": -1, "offset": 7}}},
            {"changes": {}, "observations": {"a": 7, "b": 0}},
        ],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert result["status"] == "proved", result
    assert floor_receipt_matches(result, request)
    expected = str(extent**3 - (extent - 15) * (extent - 10) * (extent - 6))
    assert result["completed_steps"][0]["transition_count"] == expected
    assert result["completed_steps"][1]["transition_count"] == expected
    assert result["retained_count"] == "1"
    assert result["work"] < 2_000
    too_small = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "space": 1}))
    assert too_small["status"] == "unresolved"
    assert "representation budget" in too_small["reason"]


def test_kernel_quotient_agrees_with_explicit_images_of_small_boxes():
    from itertools import product

    from core.cognition.integer_affine_frame import AffineExpression, AffineWork, LinearIntegerFrame
    from core.cognition.integer_possibilities import IntegerPossibilities

    for lengths, stride, coefficients in product(
        ((3, 4, 5), (4, 1, 9), (2, 2, 2), (6, 6, 6)), ((1, 1, 1), (2, 3, 3), (2, 3, 5)), ((1, 2), (3, -4), (-2, 1)),
    ):
        domains = {name: range(-2, -2 + length * step, step)
                   for name, length, step in zip("abc", lengths, stride, strict=True)}
        coupling_a, coupling_b = coefficients
        frame = LinearIntegerFrame.from_worlds(IntegerPossibilities(domains)).advance({
            "a": AffineExpression((("a", 1), ("b", coupling_a)), 0),
            "b": AffineExpression((("b", coupling_b), ("c", 1)), 0),
            "c": AffineExpression((), 0),
        }, AffineWork(10_000, 256))
        seen = {(a + coupling_a * b, coupling_b * b + c) for a, b, c in product(*domains.values())}
        assert frame.count() == len(seen)
        assert frame.advance({}, AffineWork(10_000, 256)).count() == len(seen)


def test_overlapping_sums_quotient_independent_kernel_directions():
    n, m = 10**20, 10**19
    raw = {"schema": "aura.floor_problem.v1", "fuel": 15_000, "problem": {
        "kind": "transition",
        "state_space": {
            **{axis: {"start": 0, "stop": n} for axis in "abc"},
            **{axis: {"start": 0, "stop": m} for axis in "def"},
        },
        "changes": {
            "a": {"coefficients": {"a": 1, "b": 1}},
            "b": {"coefficients": {"b": 1, "c": 1}},
            "c": {"scale": 0, "offset": 0},
            "d": {"coefficients": {"d": 1, "e": 1}},
            "e": {"coefficients": {"e": 1, "f": 1}},
            "f": {"scale": 0, "offset": 0},
        },
        "following": [{"changes": {"a": {"scale": -1, "offset": 7}}}],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    expected = str((n**3 - (n - 1)**3) * (m**3 - (m - 1)**3))
    assert result["status"] == "proved", result
    assert floor_receipt_matches(result, request)
    assert result["source_count"] == str(n**3 * m**3)
    assert result["completed_steps"][0]["transition_count"] == expected
    assert result["retained_count"] == expected
    assert result["work"] < 4_000


def test_shared_kernel_representatives_preserve_observed_small_worlds_and_defer_large_ones():
    from itertools import product

    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "transition",
        "state_space": {axis: {"start": 0, "stop": 3} for axis in "abcd"},
        "changes": {
            "a": {"coefficients": {"a": 1, "c": 1, "d": 1}},
            "b": {"coefficients": {"b": 1, "c": 1, "d": -1}},
            "c": {"scale": 0, "offset": 0},
            "d": {"scale": 0, "offset": 0},
        },
        "following": [{"changes": {"a": {"scale": -1, "offset": 5}}, "observations": {"a": 2}}],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    images = {(a + c + d, b + c - d) for a, b, c, d in product(range(3), repeat=4)}
    assert result["status"] == "proved" and floor_receipt_matches(result, request), result
    assert result["completed_steps"][0]["transition_count"] == str(len(images))
    assert result["retained_count"] == str(sum(a == 3 for a, _ in images))
    limited = solve_floor_problem(FloorProblemRequest.model_validate({**raw, "space": 1}))
    assert limited["status"] == "unresolved" and "representation budget" in limited["reason"]

    for domain in raw["problem"]["state_space"].values():
        domain["stop"] = 10**20
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "unresolved" and "kernel" in result["reason"]


def test_collinear_inputs_make_an_overlapping_kernel_countable_and_keep_later_observations():
    extent = 10**35
    raw = {"schema": "aura.floor_problem.v1", "fuel": 10_000, "problem": {
        "kind": "transition",
        "state_space": {axis: {"start": 0, "stop": extent} for axis in "abcd"},
        "changes": {
            "a": {"coefficients": {"a": 1, "c": 1, "d": -2}},
            "b": {"coefficients": {"b": 1, "c": 1, "d": -2}},
            "c": {"scale": 0, "offset": 0},
            "d": {"scale": 0, "offset": 0},
        },
        "following": [
            {"changes": {"a": {"scale": -1, "offset": 7}}},
            {"changes": {}, "observations": {"a": 7 + 2 * (extent - 1), "b": -2 * (extent - 1)}},
        ],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert result["status"] == "proved" and floor_receipt_matches(result, request), result
    assert result["source_count"] == str(extent**4)
    # Adjacent translated squares each contribute one row and one column with one shared point.
    population = str(extent**2 + 3 * (extent - 1) * (2 * extent - 1))
    assert [step["transition_count"] for step in result["completed_steps"]] == [population] * 3
    assert result["retained_count"] == "1" and result["work"] < 2500

    raw["problem"]["following"][1]["observations"]["b"] = 0
    refuted = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert refuted["status"] == "refuted" and refuted["conflict_step"] == 3


def test_collinear_inputs_agree_with_independent_observations_at_each_small_image():
    from itertools import product

    from core.cognition.integer_affine_frame import AffineExpression, AffineWork, LinearIntegerFrame
    from core.cognition.integer_possibilities import IntegerPossibilities

    domains = {"a": range(0, 7, 2), "b": range(0, 7, 3), "c": range(-2, 3), "d": range(1, 6, 2)}
    changes = {
        "a": AffineExpression((("a", 1), ("c", -1), ("d", 2)), 1),
        "b": AffineExpression((("b", 1), ("c", 2), ("d", -4)), -3),
        "c": AffineExpression((), 0),
        "d": AffineExpression((), 0),
    }
    frame = LinearIntegerFrame.from_worlds(IntegerPossibilities(domains)).advance(changes, AffineWork(25_000, 512))
    expected = {(a - c + 2*d + 1, b + 2*c - 4*d - 3) for a, b, c, d in product(*domains.values())}
    assert frame.count() == len(expected)
    for x, y in product(range(-1, 20), range(-27, 8)):
        retained = frame.conditioned({"a": x, "b": y}, AffineWork(5_000, 512))
        assert (retained.count() if retained is not None else 0) == int((x, y) in expected)


def _balance_changes():
    return {
        "a": {"coefficients": {"a": -2, "c": 2, "e": 2}, "offset": 3},
        "b": {"coefficients": {"a": 1, "b": -1, "d": -1}},
        "c": {"coefficients": {"b": 3, "c": -3}, "offset": -1},
        "d": {"coefficients": {"d": 1, "e": -1}},
        "e": {"scale": 0, "offset": 0},
    }


def test_floor_counts_distinct_balances_when_two_cycles_share_an_input():
    extent = 10**30
    raw = {"schema": "aura.floor_problem.v1", "fuel": 20_000, "problem": {
        "kind": "transition",
        "state_space": {axis: {"start": 0, "stop": 3 * extent, "step": 3} for axis in "abcde"},
        "changes": _balance_changes(),
        "following": [{"changes": {"a": {"scale": -2, "offset": 9}, "c": {"scale": -1, "offset": 0}}}],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    length = extent - 1
    # For fixed outer balances i, j, the shared path contributes an interval
    # with 3L + 1 - |i| - |j| entries after rescaling the step to one.
    count = str((2 * length + 1) * (4 * length**2 + 3 * length + 1))
    assert result["status"] == "proved" and floor_receipt_matches(result, request), result
    assert result["source_count"] == str(extent**5)
    assert result["retained_count"] == count
    assert [row["transition_count"] for row in result["completed_steps"]] == [count, count]
    assert result["work"] < 4000


def test_balance_representatives_cover_each_small_image_once():
    from itertools import product

    from core.cognition.integer_affine_frame import AffineExpression, AffineWork, LinearIntegerFrame
    from core.cognition.integer_possibilities import IntegerPossibilities

    domains = dict(zip("abcde", (range(-2, 3), range(-1, 1), range(1, 4), range(-3, 0), range(2, 6)), strict=True))
    changes = {
        name: AffineExpression(tuple(change.get("coefficients", {}).items()), change.get("offset", 0))
        for name, change in _balance_changes().items()
    }
    frame = LinearIntegerFrame.from_worlds(IntegerPossibilities(domains)).advance(changes, AffineWork(20_000, 256))
    expected = {(2 * (-a+c+e) + 3, a-b-d, 3 * (b-c) - 1, d-e, 0) for a, b, c, d, e in product(*domains.values())}
    kept = []
    for point in product(*(domains[name] for name in frame.worlds.unknowns)):
        binding = dict(zip(frame.worlds.unknowns, point, strict=True))
        if frame.worlds.count(**binding):
            kept.append(tuple(expr.offset + sum(binding[name] * weight for name, weight in expr.terms)
                              for expr in frame.coordinates.values()))
    assert frame.count() == len(kept) == len(expected)
    assert set(kept) == expected


def test_exact_position_addresses_match_sorted_retained_points_and_refute_stale_addresses():
    from itertools import product

    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "position_index",
        "state_space": {"b": [0, 2, 8], "a": {"progressions": [
            {"start": -12, "stop": -2, "step": 4}, {"start": 15, "stop": 20, "step": 2},
        ]}},
        "refutations": [{"where": {"a": [-8, 15], "b": [0, 8]}, "because": "observed obstruction"}],
    }}
    expected = [(a, b) for a, b in product((-12, -8, -4, 15, 17, 19), (0, 2, 8))
                if not (a in (-8, 15) and b in (0, 8))]

    def solve(**selection):
        request = FloorProblemRequest.model_validate({**raw, "problem": {**raw["problem"], **selection}})
        result = solve_floor_problem(request)
        assert floor_receipt_matches(result, request)
        return result

    for ordinal, (a, b) in enumerate(expected):
        proved = solve(position={"b": b, "a": a})
        assert proved["status"] == "proved" and proved["address"]["numerator"] == str(ordinal)
        assert proved["address"]["denominator"] == str(len(expected))
        decoded = solve(address=proved["address"])
        assert decoded["status"] == "proved" and decoded["position"] == {"a": a, "b": b}
        assert solve(ordinal=ordinal)["address"] == decoded["address"]
    assert solve(position={"a": -8, "b": 8})["status"] == "refuted"
    assert solve(ordinal=len(expected))["status"] == "refuted"
    old = solve(ordinal=3)["address"]
    raw["problem"]["state_space"] = dict(reversed(tuple(raw["problem"]["state_space"].items())))
    assert solve(address=old)["status"] == "proved"
    raw["problem"]["refutations"][0]["where"]["b"] = [0, 2]
    assert solve(address=old)["status"] == "refuted"


def test_exact_position_address_covers_a_non_enumerable_product():
    n = 10**60
    raw = {"schema": "aura.floor_problem.v1", "fuel": 5_000, "problem": {
        "kind": "position_index",
        "state_space": {name: {"start": -n, "stop": n, "step": 2} for name in "abcdef"},
    }}
    index = n**6 - n**2 + 21
    first = solve_floor_problem(FloorProblemRequest.model_validate({
        **raw, "problem": {**raw["problem"], "ordinal": str(index)},
    }))
    assert first["status"] == "proved" and first["address"]["denominator"] == str(n**6)
    assert first["work"] < 100
    second = solve_floor_problem(FloorProblemRequest.model_validate({
        **raw, "problem": {**raw["problem"], "position": first["position"]},
    }))
    assert first["address"] == second["address"]


@pytest.mark.asyncio
async def test_floor_chat_returns_the_exact_address_for_a_restricted_state_space():
    import json

    from core.verify.turn_receipt import recording_turn
    from interface.routes.chat_preflight import _read_native_chat_answer

    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "position_index", "ordinal": 2,
        "state_space": {"x": [-2, 1, 4], "y": [0, 3]},
        "refutations": [{"where": {"x": [1], "y": [0]}, "because": "measured obstruction"}],
    }}
    with recording_turn("position-index", phases_available=()) as turn:
        response = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert response is not None and response.status == "floor_proved"
    assert "x = 1, y = 3" in response.text and "exact address `2/5`" in response.text
    assert not turn.model_generation


def test_large_coupled_observation_counts_stay_with_following_computations():
    from math import comb

    extent = 10**32
    zero = {"head": "a number", "value": 0}
    coordinate = {"head": "the one it was given", "value": 2}
    z_coordinate = {"head": "the one it was given", "value": 0}
    hypothesis = {"head": "same as", "parts": [coordinate, zero]}
    raw = {
        "schema": "aura.floor_problem.v1", "fuel": 30_000,
        "problem": {
            "kind": "transition",
            "state_space": {name: {"start": 0, "stop": extent + 1} for name in "xyz"},
            "changes": {"x": {"coefficients": dict.fromkeys("xyz", 1)}},
            "observations": {"x": extent},
            "refutations": [{"where": {"x": [extent]}, "because": "observed predecessor restriction"}],
            "following": [{"changes": {"x": {"scale": -1, "offset": extent}}}],
            "result_symmetry": {"generator": {
                "y": {"source": "z", "scale": 1, "offset": 0},
                "z": {"source": "y", "scale": 1, "offset": 0},
            }},
            "result_observation": {
                "hypothesis": hypothesis,
                "probes": {
                    "same": {"measure": hypothesis, "cost_in_bits": 1},
                    "zero_z": {"measure": {"head": "same as", "parts": [z_coordinate, zero]}, "cost_in_bits": 1},
                },
            },
        },
    }
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    retained = str(comb(extent + 2, 2) - 1)
    assert receipt["status"] == "proved" and receipt["retained_count"] == retained
    assert receipt["completed_steps"][-1]["transition_count"] == retained
    assert receipt["observation"]["status"] == "proved"
    assert receipt["observation"]["hypothesis_counts"] == {"1": retained}
    assert receipt["observation"]["joint_counts"]["zero_z"]["1"] == {"1": str(extent)}
    assert receipt["symmetry"]["status"] == "proved", receipt["symmetry"]
    assert receipt["symmetry"]["orbits"] == str((int(retained) + extent // 2) // 2)
    assert receipt["work"] < raw["fuel"]



@pytest.mark.parametrize("extent", [5, 10**24])
def test_measured_equality_preserves_distinct_states_after_a_coordinate_is_discarded(extent):
    population = (extent + 1) * (extent + 2) // 2
    fixed = extent // 2 + 1
    following = {"changes": {"z": {"scale": 0, "offset": 7}, "total": {"scale": 0, "offset": -1}}}
    raw = {"schema": "aura.floor_problem.v1", "fuel": 30_000, "problem": {
        "kind": "transition",
        "state_space": {
            **{name: {"start": 0, "stop": extent + 1} for name in "xyz"},
            "total": [0],
        },
        "changes": {"total": {"coefficients": dict.fromkeys("xyz", 1)}},
        "observations": {"total": extent},
        "following": [following],
        "result_symmetry": {"generator": {
            "x": {"source": "y", "scale": 1, "offset": 0},
            "y": {"source": "x", "scale": 1, "offset": 0},
        }},
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    assert result["status"] == "proved", result
    assert floor_receipt_matches(result, request)
    assert result["retained_count"] == str(population)
    assert result["completed_steps"][-1]["transition_count"] == str(population)
    assert result["support"]["coordinates"]["z"] == {"coefficients": {}, "offset": 7}
    assert result["support"]["schema"] == "aura.floor_affine_support.v3"
    assert result["symmetry"]["status"] == "proved", result["symmetry"]
    assert result["symmetry"]["orbits"] == str((population + fixed) // 2)
    assert result["work"] < raw["fuel"]

    following["observations"] = {"x": extent - 1, "y": 1}
    observed = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert observed["status"] == "proved" and observed["retained_count"] == "1"
    following["observations"]["y"] = 2
    rejected = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert rejected["status"] == "refuted" and rejected["conflict_step"] == 2

    following.pop("observations")
    following["changes"]["y"] = {"scale": 0, "offset": 0}
    request = FloorProblemRequest.model_validate(raw)
    projected = solve_floor_problem(request)
    assert projected["status"] == "proved", projected
    assert floor_receipt_matches(projected, request)
    assert projected["retained_count"] == str(extent + 1)
    assert set(projected["support"]["envelope"]) == {"x"}
    assert projected["symmetry"]["status"] == "refuted", projected["symmetry"]


def test_partial_observations_retain_an_exact_lattice_and_later_exclude_its_holes():
    extent = 10**32
    total = 6 * extent + 1
    problem = {
        "kind": "transition",
        "state_space": {name: {"start": 0, "stop": total + 1} for name in ("x", "y", "z")},
        "changes": {
            "x": {"coefficients": {"x": 2, "y": 1}},
            "z": {"coefficients": {"z": 3, "y": 1}},
        },
        "observations": {"x": total, "z": total},
        "refutations": [{"where": {"x": [3 * (extent - 1)]}, "because": "measured predecessor exclusion"}],
    }
    raw = {"schema": "aura.floor_problem.v1", "fuel": 4000, "problem": problem}
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved"
    assert receipt["retained_count"] == str(extent)
    assert receipt["support"]["coordinates"] == {
        "x": {"coefficients": {}, "offset": total},
        "y": {"coefficients": {"z": -6}, "offset": total},
        "z": {"coefficients": {}, "offset": total},
    }

    problem["following"] = [{"changes": {}, "observations": {"y": 13}}]
    admitted = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert admitted["status"] == "proved" and admitted["retained_count"] == "1"
    for reading in (7, 8):
        problem["following"][0]["observations"]["y"] = reading
        rejected = solve_floor_problem(FloorProblemRequest.model_validate(raw))
        assert rejected["status"] == "refuted" and rejected["conflict_step"] == 2

    del problem["following"]
    problem["changes"]["z"]["coefficients"]["z"] = 2
    problem["observations"]["z"] = total - 1
    rejected = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert rejected["status"] == "refuted" and rejected["conflict_step"] == 1


def _shifted_square_with_symmetry(edge: int = 10**32) -> dict:
    return {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "transition",
            "state_space": {axis: {"start": -edge, "stop": edge + 1} for axis in "xy"},
            "changes": {"x": {"scale": 1, "offset": 10}, "y": {"scale": 1, "offset": 20}},
            "result_symmetry": {"generator": {
                "x": {"source": "y", "scale": -1, "offset": 30},
                "y": {"source": "x", "scale": 1, "offset": 10},
            }},
        },
    }


async def test_after_a_transition_symmetry_uses_the_current_anchor_and_readings():
    edge = 10**32
    width = 2 * edge + 1
    raw = _shifted_square_with_symmetry(edge)
    reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["symmetry"]["status"] == "proved"
    assert receipt["symmetry"]["orbits"] == str((width**2 + 3) // 4)
    assert "equivalence classes" in reply.text
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))

    raw["problem"]["following"] = [{"changes": {}, "observations": {"x": 10}}]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved" and receipt["retained_count"] == str(width)
    assert receipt["symmetry"]["status"] == "refuted" and receipt["symmetry"]["orbits"] is None


def test_symmetry_transports_through_coupled_coordinates_without_enumeration():
    edge = 10**30
    width = 2 * edge + 1
    raw = {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "transition",
            "state_space": {axis: {"start": -edge, "stop": edge + 1} for axis in "xy"},
            "changes": {"x": {"coefficients": {"x": 1, "y": 1}}, "y": {"coefficients": {"x": 1, "y": -1}}},
            "result_symmetry": {"generator": {
                "x": {"source": "y", "scale": -1, "offset": 0},
                "y": {"source": "x", "scale": 1, "offset": 0},
            }},
        },
    }
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved" and receipt["retained_count"] == str(width**2)
    assert receipt["symmetry"]["status"] == "proved", receipt
    assert receipt["symmetry"]["orbits"] == str((width**2 + 3) // 4)
    assert receipt["work"] < 1_000

    raw["problem"]["observations"] = {"x": 0}
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved" and receipt["retained_count"] == str(width)
    assert receipt["symmetry"]["status"] == "refuted" and receipt["symmetry"]["orbits"] is None
    point = receipt["symmetry"]["counterexample"]
    assert point["x"] == 0 and point["y"] != 0


def test_visible_coordinates_that_share_a_free_axis_are_counted_once():
    raw = {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "transition",
            "state_space": {"x": [-1, 0, 1], "z": [-1, 0, 1]},
            "changes": {"z": {"source": "x", "scale": 1, "offset": 0}},
            "result_symmetry": {"generator": {
                "x": {"scale": -1, "offset": 0}, "z": {"scale": -1, "offset": 0},
            }},
        },
    }
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["retained_count"] == "3"
    assert receipt["symmetry"] == {"status": "proved", "reason": "", "orbits": "2"}

    raw["problem"]["result_observation"] = {
        "hypothesis": {"head": "the one it was given", "value": 1},
        "probes": {"z": {"measure": {"head": "the one it was given", "value": 0}, "cost_in_bits": 0}},
    }
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["observation"]["population"] == "3"
    assert receipt["observation"]["joint_counts"] == {"z": {str(value): {str(value): "1"} for value in (-1, 0, 1)}}


async def test_measurement_plan_uses_the_exact_coupled_transition_image():
    edge = 10**32
    raw = {
        "schema": "aura.floor_problem.v1",
        "problem": {
            "kind": "transition",
            "state_space": {axis: {"start": -edge, "stop": edge + 1} for axis in "xy"},
            "changes": {"x": {"coefficients": {"x": 1, "y": 1}}, "y": {"coefficients": {"x": 1, "y": -1}}},
            "observations": {"x": 0},
        },
    }
    transition = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    sign = {"head": "below", "parts": [{"head": "the one it was given", "value": 0}, {"head": "a number", "value": 0}]}
    plan = {
        "hypothesis": sign,
        "probes": {
            "negative": {"measure": sign, "cost_in_bits": 0.1},
            "at_origin": {"measure": {"head": "same as", "parts": [sign["parts"][0], {"head": "a number", "value": 0}]},
                          "cost_in_bits": 0.1},
        },
    }
    raw["problem"]["result_observation"] = plan
    with recording_turn("transition-measurement", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved" and "measure negative next" in reply.text
    assert not turn.model_generation
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["observation"]["population"] == str(2 * edge + 1)
    assert receipt["observation"]["hypothesis_counts"] == {"0": str(edge + 1), "1": str(edge)}
    assert receipt["observation"]["joint_counts"]["at_origin"]["1"] == {"0": "1"}
    assert receipt["work"] < 5000

    # The visible coordinate is always even, even though its envelope includes one.
    plan["probes"]["literal"] = {"measure": sign["parts"][0], "cost_in_bits": 1}
    plan["readings"] = [{"probe": "literal", "value": 1}]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["observation"]["status"] == "refuted"
    assert receipt["status"] == "proved"

    raw["fuel"] = transition["work"]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved" and receipt["observation"]["status"] == "unresolved"
    assert receipt["retained_count"] == str(2 * edge + 1)
    assert receipt["work"] <= raw["fuel"]


@pytest.mark.parametrize(("case", "state_status", "symmetry_status", "expected_status"), [
    ("checked", "proved", "proved", "floor_proved"),
    ("asymmetric", "proved", "refuted", "floor_proved"),
    ("budget", "proved", "unresolved", "floor_unresolved"),
    ("contradiction", "refuted", "unavailable", "floor_refuted"),
])
async def test_native_completion_tracks_requested_symmetry_separately(
    monkeypatch, case, state_status, symmetry_status, expected_status,
):
    from core.cognition import invoking_herself
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.epistemics.checked_answer import Reading
    from core.verify import turn_receipt

    raw = _shifted_square_with_symmetry(4)
    if case == "asymmetric":
        raw["problem"]["observations"] = {"x": 10}
    elif case == "budget":
        raw["space"] = 2
    elif case == "contradiction":
        raw["problem"]["observations"] = {"x": 15}

    monkeypatch.setattr(turn_receipt, "_RECENT", [])
    credited = []
    monkeypatch.setattr(invoking_herself, "came_of", lambda *args: credited.append(args))
    text = json.dumps(raw)
    with bind_turn_evidence_custody(session_id="symmetry-proof", turn_id=case) as custody:
        reply = await _read_native_chat_answer(text, None, floor_only=True)
        assert reply is not None and reply.status == expected_status
        assert (custody.complete_answer(text) is not None) == (case != "budget")

    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert receipt["status"] == state_status
    assert receipt.get("symmetry", {}).get("status", "unavailable") == symmetry_status
    if case == "budget":
        assert "81 distinct possible states" in reply.text and "remains unresolved" in reply.text
    [turn] = turn_receipt.recent_receipts(1)
    [outcome] = turn["floor_problem_outcomes"]
    assert outcome["subproofs"] == {"symmetry": symmetry_status}
    assert outcome["status"] == state_status and outcome["complete"] is (case != "budget")
    assert turn_receipt.recent_floor_problem_completion() == float(case != "budget")
    assert len(credited) == int(case != "budget") and not turn["model_generation"]

    digest = receipt["receipt_sha256"]
    witness = Reading(f"program:floor/{digest}", digest, artifact=receipt)
    assert witness.supports(text) is (case != "budget")


def test_a_floor_plan_does_not_read_an_open_symmetry_as_a_proved_request():
    from core.cognition.floor_procedure import (
        FLOOR_REQUEST,
        FLOOR_RESULT,
        FLOOR_STATUS,
        floor_analysis_backend,
        register_floor_analysis,
    )
    from core.cognition.procedure import Backend, Precondition, ProcedureRegistry
    from core.cognition.procedure_planning import execute_procedure_plan, plan_procedure

    raw = _shifted_square_with_symmetry(4)
    raw["space"] = 2
    registry = ProcedureRegistry()
    register_floor_analysis(registry)
    initial = {FLOOR_REQUEST: raw}
    owners = {FLOOR_REQUEST: frozenset({"fixture:observed-symmetry-problem"})}
    backends = {Backend.FLOOR: floor_analysis_backend}
    plan = plan_procedure(registry, initial, (Precondition(FLOOR_STATUS, "string", "proved"),),
                          backends=backends, max_steps=1, max_expansions=1, state_sources=owners,
                          require_owned_inputs=True)
    worked = execute_procedure_plan(registry, plan, initial, backends=backends, state_sources=owners, closed_types=True)
    assert worked.execution is not None and not worked.requirements_met
    state = worked.execution.resulting_state
    assert state[FLOOR_STATUS] == "unresolved"
    assert state[FLOOR_RESULT]["status"] == "proved" and state[FLOOR_RESULT]["retained_count"] == "81"


@pytest.mark.parametrize("space", [2, 3])
async def test_owner_chat_keeps_the_exact_state_alongside_the_symmetry_result(monkeypatch, space):
    from types import SimpleNamespace
    from uuid import uuid4

    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_what_is_asked

    def no_model(*_args, **_kwargs):
        pytest.fail("the typed Floor request reached the model reader")

    monkeypatch.setattr(chat_what_is_asked, "her_client", no_model)
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    raw = _shifted_square_with_symmetry(4)
    raw["space"] = space
    session = f"floor-mixed-result-{uuid4().hex}"
    body = chat.ChatRequest(message=json.dumps(raw), session_id=session)
    request = SimpleNamespace(headers={"X-Idempotency-Key": session}, client=SimpleNamespace(host="test"))
    answer = json.loads((await chat.api_chat(body, request, None, None)).body)
    text = answer["response"]
    assert "81 distinct possible states" in text
    contract = answer["live_turn_contract"]
    assert contract["response_authority_proven"] is True
    assert contract["foreground_model_generation_count"] == 0
    if space == 2:
        assert answer["status"] == "floor_unresolved" and answer["response_confidence"] == "scoped"
        assert "remains unresolved" in text and contract["semantic_completion_satisfied"] is False
    else:
        assert answer["status"] == "floor_proved" and contract["semantic_completion_satisfied"] is True
        assert "21 equivalence classes" in text
        receipt = json.loads(text.split("\n```json\n")[1].split("\n```")[0])
        assert receipt["symmetry"] == {
            "status": "proved", "reason": "", "orbits": "21", "group_order": 4,
            "counting_method": "weighted_cyclic_divisors", "counting_terms": 3,
        }
        assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))



async def test_repeated_affine_changes_advance_a_huge_support_before_checking_observations():
    repetitions, extent = 10**60 + 1, 10**40
    problem = {
        "kind": "transition",
        "repeat": repetitions,
        "state_space": {"x": {"start": 0, "stop": extent}, "y": {"start": 0, "stop": extent}, "z": [4, 6]},
        "changes": {
            "x": {"coefficients": {"x": 1, "y": 1}, "offset": 2},
            "z": {"scale": -1, "offset": 10},
        },
        "observations": {"y": 3},
        "following": [{
            "changes": {"x": {"scale": 1, "offset": 7}},
            "observations": {"x": 5 * repetitions + 11, "z": 4},
        }],
    }
    raw = {"schema": "aura.floor_problem.v1", "fuel": 10_000, "problem": problem}
    with recording_turn("repeated-affine-state", phases_available=()) as turn:
        reply = await _read_native_chat_answer(json.dumps(raw), None, floor_only=True)
    assert reply is not None and reply.status == "floor_proved"
    receipt = json.loads(reply.text.split("\n```json\n")[1].split("\n```")[0])
    assert floor_receipt_matches(receipt, FloorProblemRequest.model_validate(raw))
    assert receipt["completed_steps"] == [
        {"applications": repetitions, "transition_count": str(2 * extent**2), "retained_count": str(2 * extent)},
        {"transition_count": str(2 * extent), "retained_count": "1"},
    ]
    assert receipt["support"]["coordinates"] == {
        "x": {"coefficients": {"x": 1}, "offset": 5 * repetitions + 7},
        "y": {"coefficients": {}, "offset": 3},
        "z": {"coefficients": {"z": -1}, "offset": 10},
    }
    assert receipt["support"]["envelope"] == {"x": {"values": [4]}, "z": {"values": [6]}}
    assert receipt["work"] < 4_000
    assert not turn.model_generation

    problem["following"][0]["observations"]["x"] = 5 * repetitions + 6
    shifted = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert shifted["status"] == "refuted" and shifted["conflict_step"] == 2

    raw["fuel"] = 50
    limited = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert limited["status"] == "unresolved" and limited["work"] <= 50
    assert "support" not in limited


@pytest.mark.parametrize("repeat", [2, 3, 8, 15])
def test_powered_maps_agree_with_successive_noncommuting_coordinate_updates(repeat):
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork, repeat_affine_map

    changes = {
        "a": AffineExpression((("b", 1),), 2),
        "b": AffineExpression((("a", 1), ("c", -1)), -3),
    }
    powered = repeat_affine_map(changes, repeat, AffineWork(5_000, 100))
    for a, b, c in ((0, 0, 0), (2, -4, 7), (-5, 2, -4), (9, 11, 13)):
        point = {"a": a, "b": b, "c": c}
        for _ in range(repeat):
            a, b = b + 2, a - c - 3
        assert {
            axis: expression.offset + sum(point[name] * weight for name, weight in expression.terms)
            for axis, expression in powered.items()
        } == {"a": a, "b": b}


def test_repeated_signed_permutations_keep_exact_drift_with_bounded_work():
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork, repeat_affine_map

    rounds = 10**100
    repeat = 12 * rounds + 7
    changes = {
        "x": AffineExpression((("y", 1),), 2),
        "y": AffineExpression((("x", -1),), 5),
        "u": AffineExpression((("v", 1),), 3),
        "v": AffineExpression((("w", 1),), 7),
        "w": AffineExpression((("u", 1),), -2),
    }
    work = AffineWork(400, 400)
    powered = repeat_affine_map(changes, repeat, work)
    drift = 32 * rounds + 16
    assert powered == {
        "x": AffineExpression((("y", -1),), 5),
        "y": AffineExpression((("x", 1),), -2),
        "u": AffineExpression((("v", 1),), drift + 3),
        "v": AffineExpression((("w", 1),), drift + 7),
        "w": AffineExpression((("u", 1),), drift - 2),
    }
    whole_periods = repeat_affine_map(changes, 12 * rounds, AffineWork(400, 400))
    assert whole_periods == {
        axis: AffineExpression(((axis, 1),), 0 if axis in {"x", "y"} else 32 * rounds)
        for axis in changes
    }

    raw = {"schema": "aura.floor_problem.v1", "fuel": 2500, "problem": {
        "kind": "transition", "state_space": {axis: [0, 1] for axis in changes}, "repeat": repeat,
        "changes": {axis: {"coefficients": dict(change.terms), "offset": change.offset}
                    for axis, change in changes.items()},
        "observations": {"x": 4, "u": drift + 3},
    }}
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert receipt["status"] == "proved"
    assert receipt["transition_count"] == "32" and receipt["retained_count"] == "8"


def test_symmetry_uses_measured_support_after_representational_changes():
    raw = {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "transition",
        "state_space": {
            "x": {"start": 0, "stop": 10**20},
            "y": {"start": 0, "stop": 10**19},
            "total": [0],
        },
        "changes": {"total": {"coefficients": {"x": 1, "y": 1}}},
        "observations": {"total": 10},
        "following": [{"changes": {"total": {"scale": 0, "offset": 0}}}],
        "result_symmetry": {"generator": {
            "x": {"source": "y", "scale": 1, "offset": 0},
            "y": {"source": "x", "scale": 1, "offset": 0},
        }},
    }}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved" and result["retained_count"] == "11"
    # The unequal axis limits do not preserve the ambient product. The
    # observation keeps only points on a slice where both limits are slack.
    assert result["symmetry"]["status"] == "proved" and result["symmetry"]["orbits"] == "6"

    raw["problem"]["changes"]["total"]["coefficients"]["y"] = 2
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "proved" and result["retained_count"] == "6"
    assert result["symmetry"]["status"] == "refuted" and result["symmetry"]["orbits"] is None


@pytest.mark.parametrize("extent", [6, 10**32])
def test_projection_counts_distinct_positions_over_a_measured_family(extent):
    from itertools import product

    limit = extent + 1
    raw = {"schema": "aura.floor_problem.v1", "fuel": 30_000, "problem": {
        "kind": "transition",
        "state_space": {
            "x": {"start": 0, "stop": limit}, "y": {"start": 0, "stop": limit},
            "u": {"start": 1, "stop": extent}, "v": {"start": -1, "stop": 2}, "total": [0],
        },
        "changes": {"total": {"coefficients": dict.fromkeys(("x", "y", "u", "v"), 1)}},
        "observations": {"total": extent},
        "following": [{"changes": {name: {"scale": 0, "offset": 0} for name in ("u", "v", "total")}}],
    }}
    request = FloorProblemRequest.model_validate(raw)
    result = solve_floor_problem(request)
    expected = limit * (limit + 1) // 2
    if extent == 6:
        images = {(x, y) for x, y, u, v in product(range(limit), range(limit), range(1, extent), range(-1, 2))
                  if x + y + u + v == extent}
        assert len(images) == expected
    assert result["status"] == "proved", result
    assert floor_receipt_matches(result, request)
    assert result["retained_count"] == str(expected)
    assert set(result["support"]["envelope"]) == {"x", "y"}
    assert all(set(row["coefficients"]) <= {"x", "y"} for row in result["support"]["affine_constraints"])
    assert result["work"] < 2_000

    raw["problem"]["following"].append({"changes": {}, "observations": {"x": extent, "y": 1}})
    contradicted = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert contradicted["status"] == "refuted" and contradicted["conflict_step"] == 3


def test_projection_cannot_replace_an_eliminated_integer_domain_with_its_hull():
    from types import MappingProxyType

    from core.cognition.integer_affine_frame import (
        AffineExpression, AffineProofLimit, AffineWork, LinearIntegerFrame,
    )
    from core.cognition.integer_possibilities import IntegerPossibilities

    # The missing value 1 in z changes the image. The unit-coefficient
    # projection is exact only when the entire eliminated interval exists.
    worlds = IntegerPossibilities({"x": range(4), "y": range(3), "z": range(0, 3, 2)})
    terms = (("x", 1), ("y", 1), ("z", 1))
    conditions = (
        (AffineExpression(terms, 0), 3),
        (AffineExpression(tuple((name, -weight) for name, weight in terms), 0), -3),
    )
    coordinates = MappingProxyType({
        name: AffineExpression(((name, 1),), 0) for name in worlds.unknowns
    })
    measured = LinearIntegerFrame(worlds, coordinates, conditions, conditioned_count=6)
    with pytest.raises(AffineProofLimit, match="distinct states"):
        measured.advance(
            {"y": AffineExpression((), 0), "z": AffineExpression((), 0)},
            AffineWork(10_000, 1024),
        )


def test_each_component_is_given_its_own_effect_and_not_anothers():
    from core.cognition.the_floor_she_stands_on import MINUS, TIMES, N, V, build, written_down

    written = written_down(build(MINUS(V("x"), TIMES(N(10), V("y"))), ("x", "y")))
    found = solve_floor_problem(FloorProblemRequest.model_validate({"schema": "aura.floor_problem.v1", "problem": {
        "kind": "interactions", "variables": ["x", "y"], "polynomial": written, "removed": ["y"]}}))
    assert {row["components"][0]: row["coefficient"] for row in found["terms"]} == {"x": "1", "y": "-10"}
    assert (found["full_value"], found["after_removal"]) == ("-9", "1")
