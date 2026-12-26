"""Reproduce compound proof transport without the app or its test fixtures."""

import json
from copy import deepcopy

from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
from core.cognition.floor_source import floor_problem_from_message
from core.cognition.the_floor_she_stands_on import TIMES, V, build, written_down


def test_compound_transports_only_a_complete_positional_proof():
    from core.cognition.floor_execution import check_floor_result
    from core.cognition.floor_minimax import minimax
    from core.cognition.floor_problem import _Compiler, floor_proof_outcome, seal_floor_result
    from core.cognition.floor_result_text import floor_result_text

    game = {
        "kind": "minimax",
        "decisions": [
            {"variable": "batch", "objective": "max", "choices": [0, 1, 2]},
            {"variable": "rate", "objective": "min", "choices": [1, 2]},
        ],
        "payoff": written_down(build(TIMES(V("batch"), V("rate")), ("batch", "rate"))),
    }
    renamed = deepcopy(game)
    renamed["decisions"][0]["variable"] = "load"
    renamed["decisions"][1]["variable"] = "loss"
    spec = {
        "schema": "aura.floor_problem.v1", "fuel": 1200, "space": 64,
        "problem": {"kind": "compound_minimax", "groups": [
            {"name": "run", "copies": 2, "game": game},
            {"name": "other", "copies": 3, "game": renamed},
        ]},
    }
    request = FloorProblemRequest.model_validate(spec)
    receipt = solve_floor_problem(request)
    separate = solve_floor_problem(request, allow_compound_renaming=False)
    assert receipt["status"] == "proved"
    assert receipt["value"] == separate["value"] == 10
    assert receipt["possible_sequences"] == separate["possible_sequences"] == str(6**5)
    assert receipt["unique_components"] == receipt["component_proofs_reused"] == 1
    assert receipt["work"] < separate["work"]
    first, second = receipt["groups"]
    assert second["transported_from"] == {
        "receipt_sha256": first["receipt_sha256"], "names": {"batch": "load", "rate": "loss"},
    }
    assert second["optimal_next_action"] == ("load", 2)
    renamed_model = request.problem.groups[1].game
    local = request.model_copy(update={"problem": renamed_model, "fuel": second["proof_fuel"]})
    independent = seal_floor_result(local, minimax(local, renamed_model, _Compiler(), include_population_factors=True))
    assert second["receipt_sha256"] == independent["receipt_sha256"]

    message = json.dumps(spec)
    admitted = floor_problem_from_message(message)
    assert admitted is not None

    def retained(proof):
        return {
            "source_root": "test", "source_sha256": admitted.source_sha256,
            "proof_sha256": proof["receipt_sha256"], "computation_receipt": proof,
            "summary": floor_result_text(request, proof, floor_proof_outcome(request, proof)),
        }

    assert check_floor_result(retained(receipt), message, source_root="test")
    assert check_floor_result(retained(separate), message, source_root="test")
    changed = deepcopy(receipt)
    changed["groups"][1]["optimal_next_action"] = ("load", 1)
    changed.pop("receipt_sha256")
    assert not check_floor_result(retained(seal_floor_result(request, changed)), message, source_root="test")

    renamed["decisions"][0]["objective"] = "min"
    another = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert another["unique_components"] == 2 and another["component_proofs_reused"] == 0
    assert another["value"] == 4
