"""Her record of exchanges keeps each one and asks her model nothing of it (core/learning/continuous_learning.py).

Until 7 December 2026 her model was asked to distil "learning patterns" from her last fifty exchanges, each with a
confidence it gave itself and a keyword that put its advice into her prompt, and to summarise older exchanges into facts
before deleting them. None was ever kept, and nothing in the record says what an exchange came to.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.learning.continuous_learning import ContinuousLearningEngine

pytestmark = pytest.mark.unit


def test_an_exchange_is_kept_and_her_model_is_asked_nothing(tmp_path, monkeypatch):
    async def no_model(*_a, **_k):
        raise AssertionError("her model was asked about her exchanges")

    monkeypatch.setattr("core.cognition.what_a_person_tells.what_a_person_tells", lambda turn, *, by: [])
    engine = ContinuousLearningEngine(base_dir=str(tmp_path),
                                      orchestrator=SimpleNamespace(cognitive_engine=SimpleNamespace(think=no_model)))
    engine.knowledge = SimpleNamespace(add_knowledge=lambda **_k: None, remember_person=lambda *_a, **_k: None,
                                       get_stats=lambda: {"total_knowledge": 0})

    async def exchange() -> str:
        kept = await engine.record_interaction("How do tides work?", "The Moon pulls the oceans.", user_name="Sam")
        await asyncio.sleep(0.05)
        return kept

    kept = asyncio.run(exchange())
    assert kept != "error"
    assert [e.input_summary for e in engine.store.get_experiences()] == ["How do tides work?"]
    assert engine.get_stats()["exchanges_kept"] == 1
    for gone in ("consolidate_experiences", "metabolic_compression", "get_relevant_context", "run_maintenance"):
        assert not hasattr(engine, gone), f"{gone} asked her model, or put its keyword advice in her prompt"
    assert not hasattr(engine.store, "save_pattern") and not hasattr(engine.store, "update_outcome")
