import json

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
