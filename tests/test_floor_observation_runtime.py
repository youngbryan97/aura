import json

from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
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

    raw["fuel"] = receipt["work"] - 1
    limited = solve_floor_problem(FloorProblemRequest.model_validate(raw))
    assert limited["status"] == "unresolved" and limited["work"] <= raw["fuel"]
    assert "best_measurement" not in limited
