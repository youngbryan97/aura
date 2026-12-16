"""A critique her model writes of an answer replaces the answer only where her revision gate takes it, on what her truth
engines check of each (core/brain/reasoning_strategies.py _self_critique).

Her model's critique replaced the answer itself until 2 December 2026, whenever it said no phrase of confirmation, and
its prompt carried the answers to particular trick questions.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.brain.reasoning_strategies import ReasoningStrategies
from core.brain.verifiers.base import VerificationResult

pytestmark = pytest.mark.unit

QUESTION = "What is 17 times 23? Check the arithmetic."
ANSWER = "17 times 23 is 381."
CORRECTED = "Recomputing: 17 x 23 = 391. <answer>391</answer>"


def _strategies(asked: list[str], critique: str = CORRECTED) -> ReasoningStrategies:
    async def generate(prompt, **_kwargs):
        asked.append((prompt, _kwargs))
        return critique

    strategies = ReasoningStrategies(generate)
    strategies._is_logical_check = lambda query: True  # type: ignore[method-assign]
    return strategies


def _registry(monkeypatch, *, engines: list[str], verdicts: dict[str, VerificationResult]):
    import core.brain.verifiers.registry as registry

    async def verify(candidate, *, task_type=None, context=None):
        return verdicts[candidate]

    fake = SimpleNamespace(select=lambda kind: [SimpleNamespace(name=name) for name in engines], verify=verify)
    monkeypatch.setattr(registry, "get_verifier_registry", lambda: fake)


def test_a_correction_a_truth_engine_bears_out_replaces_an_answer_it_refutes(monkeypatch):
    asked: list[str] = []
    _registry(monkeypatch, engines=["math", "logic"], verdicts={
        ANSWER: VerificationResult(domain="math", ok=False, checked=True, score=0.1, engine="math"),
        "391": VerificationResult(domain="math", ok=True, checked=True, score=0.95, engine="math", reaches_the_answer=True)})
    assert asyncio.run(_strategies(asked)._self_critique(QUESTION, ANSWER)) == "391"
    (prompt, kwargs), = asked
    assert prompt == QUESTION
    assert kwargs["allow_tools"] is False
    assert kwargs["clean_user_surface_contract"] is False
    assert kwargs["user_surface_validation_prompt"] == ""
    assert kwargs["internal_reasoning_stage"] == "critique"
    assert kwargs["bypass_critique"] is True


def test_a_correction_nothing_checks_does_not_replace_the_answer(monkeypatch):
    _registry(monkeypatch, engines=["math", "logic"], verdicts={
        ANSWER: VerificationResult(domain="math", ok=True, checked=True, score=0.9, engine="math"),
        "391": VerificationResult(domain="math", ok=True, checked=False, engine="math")})
    asked = []
    assert asyncio.run(_strategies(asked)._self_critique(QUESTION, ANSWER)) == ANSWER
    assert asked == []


def test_where_only_the_logic_engine_applies_her_model_is_not_asked_and_the_answer_stands(monkeypatch):
    asked: list[str] = []
    _registry(monkeypatch, engines=["logic"], verdicts={})
    assert asyncio.run(_strategies(asked)._self_critique("Do electric trains make smoke?", "Yes.")) == "Yes."
    assert not asked
