from __future__ import annotations

import json

import pytest

from core.cognition.finite_game_history import FiniteHistoryGame, solve_finite_history
from core.cognition.native_problem import work_out_native_problem

WORLD = {"start": "waiting", "states": {
    "waiting": {"observation": "at the counter", "owner": "against",
                "transitions": {"stall": "hold", "submit": "finished"}},
    "hold": {"observation": "receipt pending", "transitions": {"wait": "waiting", "file": "finished"}},
    "finished": {"observation": "accepted", "terminal": 1},
}}


def _value(receipt):
    proof = receipt["certificate"]
    return proof["outcomes"][proof["start_class"]]


@pytest.mark.asyncio
async def test_native_history_game_distinguishes_claims_from_automatic_draws():
    given = {"world": WORLD, "claim_clock": 4, "automatic_clock": 5, "initial_clock": 3}

    async def solve(**options):
        result = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite history game", "inputs": {**given, **options},
        }), within_s=4)
        assert result is not None
        return result.receipt["worker_evidence"]

    without_claim = await solve()
    assert _value(without_claim) == [1, 2]
    assert without_claim["certificate"]["optimal_actions_by_state"]["0"] == ["stall"]
    with_claim = await solve(claim_by_declaring_move=True)
    assert _value(with_claim) == [0, -1]
    assert with_claim["certificate"]["optimal_actions_by_state"]["0"] == ["claim draw"]
    assert with_claim["claims"]["0"] == {"current": False, "by_move": ["stall", "submit"]}
    retained = await solve(claim_by_declaring_move=True, certificate=with_claim["certificate"])
    assert retained["certificate_rechecked"] is True
    assert (await solve(certificate=with_claim["certificate"]))["status"] == "unresolved"

    # A terminal result has priority even when this move reaches the automatic clock.
    terminal = solve_finite_history(FiniteHistoryGame.model_validate({
        **given, "automatic_clock": 4, "claim_clock": None, "clock_resets": {"waiting": ["stall"]},
    }))
    finished = terminal["world"]["states"]["0"]["transitions"]["submit"]
    assert terminal["world"]["states"][finished]["terminal"] == 1


def test_exact_repetition_history_preserves_and_resets_only_declared_evidence():
    given = {"world": WORLD, "claim_repetitions": 3, "automatic_repetitions": 5,
             "history": ["waiting", "hold", "waiting", "hold"]}
    current = solve_finite_history(FiniteHistoryGame.model_validate(given))
    assert current["claims"]["0"]["current"] and _value(current) == [0, -1]
    collapsed = solve_finite_history(FiniteHistoryGame.model_validate({
        **given, "history": ["waiting", "hold", "waiting", "hold"] * 2,
    }))
    assert not collapsed["world"]["states"]["0"]["transitions"]
    assert _value(collapsed) == [0, 0]

    varied = {**given, "claim_by_declaring_move": True, "history": ["hold", "hold"]}
    inherited = solve_finite_history(FiniteHistoryGame.model_validate(varied))
    assert inherited["claims"]["0"]["by_move"] == ["stall"]
    reset = solve_finite_history(FiniteHistoryGame.model_validate({
        **varied, "repetition_resets": {"waiting": ["stall"]},
    }))
    assert "0" not in reset["claims"]
    assert _value(reset) == [1, 2]
    opened = solve_finite_history(FiniteHistoryGame.model_validate({**given, "max_states": 2}))
    assert opened["status"] == "unresolved"
    assert "certificate" not in opened


def test_unreachable_repetition_counts_do_not_multiply_future_states():
    stages = 16
    states = {str(stages): {"observation": "finished", "terminal": 1}}
    for stage in range(stages):
        left, right = f"{stage} left", f"{stage} right"
        states[str(stage)] = {"observation": "choose", "transitions": {"route a": left, "route b": right}}
        for label in (left, right):
            states[label] = {"observation": "heading to the next transfer", "transitions": {"go": str(stage + 1)}}
    spec = FiniteHistoryGame.model_validate({
        "world": {"start": "0", "states": states}, "automatic_repetitions": 3, "max_states": 49,
    })
    receipt = solve_finite_history(spec)
    assert receipt["status"] == "proved"
    assert receipt["certificate"]["states"] == 49
    assert _value(receipt) == [1, 32]
    assert all(row["occurrences"] == {row["state"]: 1} for row in receipt["history_by_state"].values())
