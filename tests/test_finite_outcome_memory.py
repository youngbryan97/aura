"""A retained policy can constrain a new task only through rechecked transition structure."""
import json

import pytest

from core.cognition.finite_game_history import FiniteHistoryGame, solve_finite_history
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.finite_state_abstraction import (
    FiniteObservationWorld,
    abstract_finite_outcomes,
    abstract_finite_world,
    recheck_finite_abstraction,
)
from core.cognition.finite_trace_model import FiniteTraceSpec, learn_finite_trace


def _board():
    return {"start": "b2", "states": {
        "b2": {"observation": "private tile", "transitions": {"leap": "d4", "step": "a1"}},
        "d4": {"observation": "exit", "terminal": 1},
        "a1": {"observation": "trap", "terminal": -1},
    }}


def _trace():
    return {"start": "unsaved", "states": {
        "unsaved": {"observation": "modified", "legal_actions": ["publish", "discard"]},
        "closed": {"observation": "saved", "terminal": 1},
        "lost": {"observation": "empty", "terminal": -1},
    }, "observations": [
        {"before": "unsaved", "action": "publish", "after": "closed"},
        {"before": "unsaved", "action": "discard", "after": "lost"},
    ]}


def test_reopened_history_policy_skips_search_and_derives_new_controls(tmp_path, monkeypatch):
    from core.cognition import what_a_small_world_comes_to as engine

    path = tmp_path / "classes.db"
    writer = FiniteOutcomeMemory(path)
    solve_finite_history(FiniteHistoryGame.model_validate({"world": _board()}), memory=writer)
    assert writer.retained and not writer.reused_decisions
    assert all(word not in path.read_bytes() for word in (b"private tile", b"leap", b"trap"))
    trace = FiniteTraceSpec.model_validate(_trace())
    cold = learn_finite_trace(trace)
    monkeypatch.setattr(engine, "worked_out_by_number", lambda *args, **kw: pytest.fail("searched again"))
    reader = FiniteOutcomeMemory(path)
    warm = learn_finite_trace(trace, memory=reader)
    assert reader.reused_decisions == 1
    assert warm == cold
    proof = warm["abstraction"]
    assert recheck_finite_abstraction(FiniteObservationWorld.model_validate(warm["world"]), proof)
    assert proof["optimal_actions"][proof["start_class"]] == ["publish"]


def test_changed_interaction_computes_only_missing_classes_and_never_imports_an_action(tmp_path, monkeypatch):
    from core.cognition import what_a_small_world_comes_to as engine

    memory = FiniteOutcomeMemory(tmp_path / "classes.db")
    abstract_finite_outcomes(FiniteObservationWorld.model_validate(_board()), memory=memory)
    target = _board()
    target["states"]["b2"]["transitions"] = {"leap": "a1", "new choice": "d4"}
    target["states"]["initial"] = {"owner": "against", "observation": "new challenge",
                                   "transitions": {"accept": "b2", "deny": "a1"}}
    target["start"] = "initial"
    world = FiniteObservationWorld.model_validate(target)
    expected = abstract_finite_outcomes(world)
    original = engine.worked_out_by_number
    boundaries = []

    def solve(*args, **kwargs):
        boundaries.append(kwargs["checked_boundary"])
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "worked_out_by_number", solve)
    result = abstract_finite_outcomes(world, memory=memory)
    assert result == expected
    assert memory.reused_decisions == 1
    assert len(boundaries) == 1 and len(boundaries[0]) == 3
    assert result["optimal_actions_by_state"]["b2"] == ["new choice"]
    assert result["outcomes"][result["start_class"]][0] == -1


def test_unverified_memory_and_open_trials_never_supply_evidence(tmp_path, monkeypatch):
    memory = FiniteOutcomeMemory(tmp_path / "classes.db")
    world = FiniteObservationWorld.model_validate(_board())
    baseline = abstract_finite_world(world)
    monkeypatch.setattr(memory.store, "candidates", lambda key: ({"world": _board(), "receipt": baseline},))
    assert abstract_finite_world(world, memory=memory) == baseline
    assert memory.rejected == 1 and memory.reused_decisions == 0
    incomplete = _trace()
    incomplete["observations"].pop()
    monkeypatch.setattr(memory, "boundary", lambda *args: pytest.fail("open trace consulted a policy"))
    assert learn_finite_trace(FiniteTraceSpec.model_validate(incomplete), memory=memory)["status"] != "proved"


def test_a_cheap_source_that_only_matches_shallowly_does_not_hide_an_exact_source(tmp_path):
    def state(**transitions):
        return {"observation": "state", "transitions": transitions}

    win = {"observation": "complete", "terminal": 1}
    target = FiniteObservationWorld.model_validate({
        "start": "begin",
        "states": {"begin": state(retry="begin", finish="end"), "end": win},
    })
    # The decoy has exactly the same immediate owner and successor kinds.
    # Its retry leads to a state that can only loop forever.
    decoy = FiniteObservationWorld.model_validate({
        "start": "preview",
        "states": {"preview": state(retry="stall", finish="done"),
                   "stall": state(wait="stall"), "done": win},
    })
    source = FiniteObservationWorld.model_validate({
        "start": "exercise",
        "states": {"exercise": state(back="exercise", finish="done"), "done": win,
                   "lost": {"observation": "halted", "terminal": -1},
                   "entry": {"observation": "stage", "owner": "against",
                             "transitions": {"fail": "lost", "try": "exercise"}}},
    })
    memory = FiniteOutcomeMemory(tmp_path / "classes.db")
    for solved in (source, decoy):
        memory.keep(solved, abstract_finite_outcomes(solved))
        assert memory.retained
    expected = abstract_finite_outcomes(target)
    actual = abstract_finite_outcomes(target, memory=memory)
    assert actual == expected
    assert memory.reused_decisions == 1


@pytest.mark.asyncio
async def test_separate_native_workers_recover_a_decision_without_a_supplied_source(tmp_path, monkeypatch):
    from core.cognition.native_problem import work_out_native_problem

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))

    async def solve(backend, inputs):
        result = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs,
        }), within_s=8)
        assert result is not None and result.complete
        return result

    await solve("finite history game", {"world": _board()})
    task = await solve("finite trace model", _trace())
    assert "reused outcomes for 1 decision class" in task.text
    assert task.receipt["worker_evidence"]["abstraction"]["optimal_actions"].count(["publish"]) == 1


@pytest.mark.asyncio
async def test_native_workers_share_outcomes_only_within_an_admitted_principal(tmp_path, monkeypatch):
    from core.cognition.native_problem import work_out_native_problem
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))

    async def solve(principal, surface, session, backend, inputs):
        with bind_shared_past_scope(SharedPastScope(session, principal, surface)):
            result = await work_out_native_problem(json.dumps({
                "schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs,
            }), within_s=8)
        assert result is not None and result.complete
        return result

    await solve("first", "owner", "train", "finite history game", {"world": _board()})
    for principal, surface in (("second", "owner"), ("first", "guest"), ("", "owner")):
        answer = await solve(principal, surface, "test", "finite trace model", _trace())
        assert "reused outcomes" not in answer.text
    answer = await solve("first", "owner", "test", "finite trace model", _trace())
    assert "reused outcomes for 1 decision class" in answer.text


@pytest.mark.asyncio
async def test_native_acquisition_reuses_outcomes_after_trials_close_the_model(tmp_path, monkeypatch):
    from core.cognition.native_problem import work_out_native_problem

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))

    async def solve(backend, inputs):
        result = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs,
        }), within_s=8)
        assert result is not None
        return result

    await solve("finite history game", {"world": _board()})
    world = {"start": "record", "states": {
        "record": {"observation": "form edited", "transitions": {"publish": "saved", "discard": "lost"}},
        "saved": {"observation": "readable record", "terminal": 1},
        "lost": {"observation": "record absent", "terminal": -1},
    }}
    deployment = {"world": world, "observation_budget": 8, "history_depth": 1}
    incomplete = await solve("finite trace acquisition", {**deployment, "transition_budget": 1})
    assert not incomplete.complete and "reused outcomes" not in incomplete.text
    done = await solve("finite trace acquisition", {**deployment, "transition_budget": 8})
    assert done.complete and "reused outcomes for 1 decision class" in done.text
    proof = done.receipt["worker_evidence"]["model"]
    state = proof["world"]["start"]
    assert proof["abstraction"]["optimal_actions"][proof["abstraction"]["class_by_state"][state]] == ["publish"]
    assert len(done.receipt["worker_evidence"]["trace"]["observations"]) == 2
