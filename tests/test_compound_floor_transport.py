"""Reproduce compound proof transport without the app or its test fixtures."""

import json
from copy import deepcopy
from itertools import product

import pytest

from core.cognition.floor_problem import FloorProblemRequest, solve_floor_problem
from core.cognition.floor_source import floor_problem_from_message
from core.cognition.the_floor_she_stands_on import (
    BELOW,
    MINUS,
    OVER,
    SAME,
    TIMES,
    N,
    V,
    build,
    written_down,
)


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


def test_compound_transport_requires_the_same_observation_and_domain_predicate():
    game = {
        "kind": "minimax", "observed_prefix": [2],
        "decisions": [
            {"variable": "load", "objective": "max", "choices": [1, 2, 3]},
            {"variable": "rate", "objective": "min", "choices": [1, 2, 3],
             "where": written_down(build(BELOW(V("rate"), N(3)), ("rate",)))},
        ],
        "payoff": written_down(build(TIMES(V("load"), V("rate")), ("load", "rate"))),
    }
    renamed = deepcopy(game)
    renamed["decisions"][0]["variable"], renamed["decisions"][1]["variable"] = "batch", "loss"
    spec = {
        "schema": "aura.floor_problem.v1", "fuel": 2000, "space": 64,
        "problem": {"kind": "compound_minimax", "groups": [
            {"name": "first", "copies": 1, "game": game},
            {"name": "second", "copies": 1, "game": renamed},
        ]},
    }

    def solve():
        receipt = solve_floor_problem(FloorProblemRequest.model_validate(spec))
        assert receipt["status"] == "proved"
        return receipt

    same = solve()
    assert same["value"] == 4 and same["possible_sequences"] == "4"
    assert same["component_proofs_reused"] == 1
    assert same["groups"][1]["optimal_next_action"] == ("loss", 1)

    renamed["observed_prefix"] = [1]
    different_prefix = solve()
    assert different_prefix["value"] == 3 and different_prefix["component_proofs_reused"] == 0

    renamed["observed_prefix"] = [2]
    renamed["decisions"][1]["where"] = written_down(build(SAME(V("loss"), N(2)), ("loss",)))
    different_domain = solve()
    assert different_domain["value"] == 6 and different_domain["component_proofs_reused"] == 0
    assert different_domain["groups"][1]["optimal_next_action"] == ("loss", 2)


def _shared_product():
    def group(name, copies, sign):
        variables = (name + "_stock", name + "_demand", name + "_reserve")
        stock, demand, reserve = map(V, variables)
        return {
            "name": name, "copies": copies, "game": {
                "kind": "minimax",
                "decisions": [
                    {"variable": variables[0], "objective": "max", "choices": [0, 1, 2]},
                    {"variable": variables[1], "objective": "min", "choices": [0, 1, 2]},
                    {"variable": variables[2], "objective": "max", "choices": [-1, 1]},
                ],
                "payoff": written_down(build(TIMES(MINUS(stock, demand), reserve if sign else N(-1)), variables)),
            },
        }

    return {
        "schema": "aura.floor_problem.v1", "space": 64, "fuel": 50000,
        "problem": {"kind": "compound_minimax", "shared_prefix": ["stock", "demand"],
                    "groups": [group("east", 2, True), group("west", 1, True), group("cost", 1, False)]},
    }


def test_shared_prefix_is_chosen_once_and_preserves_adversarial_order():
    from core.cognition.floor_execution import check_floor_result
    from core.cognition.floor_problem import floor_proof_outcome, seal_floor_result
    from core.cognition.floor_result_text import floor_result_text

    spec = _shared_product()
    request = FloorProblemRequest.model_validate(spec)
    result = solve_floor_problem(request)
    assert result["status"] == "proved"

    def exhaustive(stock, demand):
        return max((stock - demand) * (east1 + east2 + west - 1)
                   for east1, east2, west, cost in product((-1, 1), repeat=4))

    by_stock = [min(exhaustive(x, y) for y in range(3)) for x in range(3)]
    assert result["value"] == max(by_stock) == 0
    assert min(max(exhaustive(x, y) for x in range(3)) for y in range(3)) > result["value"]
    assert result["next_action"] == ("stock", 0)
    assert result["optimal_prefix"] == [0, 0]
    assert result["possible_sequences"] == str(9 * 2**4)
    assert result["branches_proved"] == 9
    assert result["component_proofs_reused"] == 9
    assert result["groups"][1]["optimal_next_action"][0] == "west_reserve"
    message = json.dumps(spec)
    admitted = floor_problem_from_message(message)

    def retained(proof):
        return {
            "source_root": "test", "source_sha256": admitted.source_sha256,
            "proof_sha256": proof["receipt_sha256"], "computation_receipt": proof,
            "summary": floor_result_text(request, proof, floor_proof_outcome(request, proof)),
        }

    assert "stock = 0" in retained(result)["summary"]
    assert check_floor_result(retained(result), message, source_root="test")
    separate = solve_floor_problem(request, allow_compound_renaming=False)
    assert separate["work"] > result["work"]
    assert separate["value"] == result["value"]
    assert check_floor_result(retained(separate), message, source_root="test")
    for field, fake in (("branches_sha256", "f" * 64), ("next_action", ("stock", 2)), ("value", 5)):
        changed = dict(result, **{field: fake})
        changed.pop("receipt_sha256")
        assert not check_floor_result(retained(seal_floor_result(request, changed)), message, source_root="test")

    del spec["problem"]["shared_prefix"]
    independent = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert independent["possible_sequences"] == str(18**4)
    assert independent["request_sha256"] != result["request_sha256"]


def test_shared_offer_accounts_for_copies_once_and_rejects_an_undefined_branch():
    spec = _shared_product()
    problem = spec["problem"]
    problem["shared_prefix"] = ["global"]
    problem["groups"].pop(1)
    first, second = problem["groups"]
    for group, expression in ((first, V("x")), (second, MINUS(N(2), V("x")))):
        game = group["game"]
        game["decisions"] = game["decisions"][:1]
        game["payoff"] = written_down(build(expression, ("x",)))
    first["copies"] = 2**4096 - 1
    result = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert result["status"] == "proved" and result["value"] is None
    assert result["next_action"] == ("global", 2)
    assert result["possible_sequences"] == "3"
    first["copies"] = 2
    result = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert result["value"] == 4
    independent = deepcopy(spec)
    del independent["problem"]["shared_prefix"]
    assert solve_floor_problem(FloorProblemRequest.model_validate(independent))["value"] == 6
    second["game"]["payoff"] = written_down(build(OVER(N(1), MINUS(N(2), V("x"))), ("x",)))
    result = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert result["status"] == "unresolved" and result["branches_proved"] == 2
    assert "value" not in result and "next_action" not in result


def test_shared_decisions_bind_observations_and_fail_closed_on_limits():
    spec = _shared_product()
    games = [group["game"] for group in spec["problem"]["groups"]]
    for game in games:
        game["observed_prefix"] = [2]

    def solve(**changes):
        return solve_floor_problem(FloorProblemRequest.model_validate({**spec, **changes}))

    result = solve()
    assert result["next_action"] == ("demand", 2)
    assert result["optimal_prefix"] == [2, 2]
    assert result["possible_sequences"] == str(3 * 2**4)
    for limited in (solve(space=2), solve(fuel=20)):
        assert limited["status"] == "unresolved" and "value" not in limited
    for game in games:
        game["observed_prefix"] = [2, 1]
    assert solve()["value"] == 2 and solve()["next_action"] is None
    games[0]["observed_prefix"] = [1]
    with pytest.raises(ValueError, match="agree"):
        solve()
    games[0]["observed_prefix"] = [2, 1]
    games[0]["decisions"][0]["objective"] = "min"
    with pytest.raises(ValueError, match="agree"):
        solve()
    games[0]["decisions"][0]["objective"] = "max"
    games[0]["decisions"][1]["choices"] = [0, 1]
    with pytest.raises(ValueError, match="agree"):
        solve()
    games[0]["decisions"][1]["choices"] = [0, 1, 2]
    for game in games:
        game["decisions"][1]["choices"] = {"start": 0, "stop": 10**100}
        game["observed_prefix"] = [2]
    assert solve()["status"] == "unresolved"


def test_nested_copies_keep_one_global_decision_and_legacy_proof_identity():
    from core.cognition.floor_problem import _digest

    spec = _shared_product()
    component = spec["problem"]["groups"][0]
    spec["problem"]["groups"] = [{
        "name": "plant", "copies": 10**18,
        "game": {"kind": "compound_minimax", "groups": [component]},
    }]
    receipt = solve_floor_problem(FloorProblemRequest.model_validate(spec))
    assert receipt["status"] == "proved"
    assert receipt["possible_sequences_factors"] == [
        {"base": "2", "exponent": str(2 * 10**18)}, {"base": "3", "exponent": "2"},
    ]
    assert receipt["groups"][0]["path"] == ["plant", "east"]
    del spec["problem"]["shared_prefix"]
    original = FloorProblemRequest.model_validate(spec)
    body = original.model_dump(mode="json", by_alias=True)
    del body["problem"]["shared_prefix"]
    del body["problem"]["groups"][0]["game"]["shared_prefix"]
    assert solve_floor_problem(original)["request_sha256"] == _digest(body)
    spec["problem"]["groups"][0]["game"]["shared_prefix"] = ["nested"]
    with pytest.raises(ValueError, match="outermost"):
        solve_floor_problem(FloorProblemRequest.model_validate(spec))
