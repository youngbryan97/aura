import json
from hashlib import sha256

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


def test_coupled_affine_proof_keeps_uncounted_images_and_residual_constraints_open():
    raw = {"schema": "aura.floor_problem.v1", "fuel": 300, "problem": {
        "kind": "transition",
        "state_space": {"x": {"start": 0, "stop": 10**20}, "y": {"start": 0, "stop": 10**20}},
        "changes": {"x": {"coefficients": {"x": 1, "y": 1}}, "y": {"scale": 0, "offset": 0}},
    }}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "unresolved" and "kernel" in result["reason"]
    raw["problem"]["changes"].pop("y")
    raw["problem"]["state_space"]["z"] = {"start": 0, "stop": 10**20}
    raw["problem"]["changes"]["x"]["coefficients"]["z"] = 1
    raw["problem"]["observations"] = {"x": 2}
    result = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert result["status"] == "unresolved" and "coupled free inputs" in result["reason"]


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


async def test_after_a_transition_symmetry_uses_the_current_anchor_and_readings():
    edge = 10**32
    width = 2 * edge + 1
    raw = {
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
