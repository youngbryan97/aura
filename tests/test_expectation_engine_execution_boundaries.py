from __future__ import annotations

import pytest

from core.world_model.expectation_engine import (
    ExpectationEngine,
    result_supports_learning,
)


@pytest.mark.parametrize(
    "result",
    [
        {"ok": False, "status": "deferred", "error": "orchestrator_busy"},
        "{'ok': False, 'status': 'deferred', 'error': 'orchestrator_busy'}",
        {"success": False, "reason": "temporal_obligation_active:repair"},
        {"status": "admission-denied"},
        "WILL REFUSED: standing authority lease missing",
    ],
)
def test_non_executed_results_do_not_support_learning(result) -> None:
    assert result_supports_learning(result) is False


@pytest.mark.asyncio
async def test_only_what_a_result_states_exactly_is_kept_as_a_belief(monkeypatch) -> None:
    """Until 7 December 2026 her model wrote "Entity | Relation | Target" lines out of any other result, and each was kept
    as a belief at confidence 0.8."""
    import core.world_model.belief_graph as belief_module

    updates: list[tuple[str, str, str, float]] = []

    class BeliefGraph:
        @staticmethod
        def detect_contradiction(_entity, _relation, _target):
            return None

        @staticmethod
        def update_belief(entity, relation, target, *, confidence_score):
            updates.append((entity, relation, target, confidence_score))

    monkeypatch.setattr(belief_module, "belief_graph", BeliefGraph())
    engine = ExpectationEngine()

    await engine.update_beliefs_from_result("web_search", {"ok": True, "results": [{"title": "Europa ocean evidence"}]})
    await engine.update_beliefs_from_result("web_search", {"ok": False, "status": "deferred", "error": "orchestrator_busy"})
    assert updates == []

    await engine.update_beliefs_from_result("read_file", {"ok": True, "path": "/tmp/notes.txt", "exists": False})
    assert updates == [("/tmp/notes.txt", "exists", "false", 0.8), ("/tmp/notes.txt", "state", "missing", 0.8)]


def test_nothing_here_asks_her_model_for_a_belief_a_prediction_or_a_surprise() -> None:
    import inspect

    import core.world_model.belief_graph as belief_module
    import core.world_model.expectation_engine as expectation_module

    for gone in ("predict_outcome", "calculate_surprise", "_run_internal_analysis"):
        assert not hasattr(ExpectationEngine, gone)
    assert not hasattr(belief_module.BeliefGraph, "calculate_surprise")
    assert ".think(" not in inspect.getsource(expectation_module)
    assert ".generate(" not in inspect.getsource(expectation_module)
