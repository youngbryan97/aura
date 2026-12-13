import pytest

from core.cognition.floor_problem import FloorProblemRequest, floor_receipt_matches, solve_floor_problem
from core.cognition.the_floor_she_stands_on import N, PLUS, TIMES, V, build, written_down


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
