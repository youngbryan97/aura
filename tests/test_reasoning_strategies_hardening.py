from __future__ import annotations

import pytest

from core.brain.reasoning_strategies import (
    _REASONING_FAILURE_MESSAGE,
    ReasoningStrategies,
    StrategyType,
)


@pytest.mark.asyncio
async def test_direct_generation_failure_returns_honest_degraded_result():
    async def generate(prompt, **_kwargs):
        if prompt:
            raise RuntimeError("backend offline")
        return ""

    strategies = ReasoningStrategies(generate)

    result = await strategies.execute(
        "Explain the current runtime health contract.",
        strategy=StrategyType.DIRECT,
    )

    assert result.content == _REASONING_FAILURE_MESSAGE
    assert result.confidence == 0.0
    assert result.metadata["degraded"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", [
    StrategyType.DEBATE, StrategyType.DECOMPOSE, StrategyType.CHAIN_OF_THOUGHT,
])
async def test_an_open_question_uses_wording_without_model_deliberation(strategy):
    asked = []

    async def generate(prompt, **kwargs):
        asked.append((prompt, kwargs["allow_tools"]))
        return "Validate before deployment when rollback would be costly."

    objective = "Compare quick deployment versus validating the runtime first."
    result = await ReasoningStrategies(generate).execute(
        objective, strategy=strategy, bypass_amplifier=True, allow_tools=True,
    )

    assert asked == [(objective, False)]
    assert result.strategy_used is StrategyType.DIRECT
    assert "Validate before deployment" in result.content
    assert result.metadata["verification_status"] == "unmeasured"
    assert result.metadata["requested_strategy"] == strategy.name
    assert result.confidence == 0
    assert result.sub_tasks == []


@pytest.mark.asyncio
async def test_decomposition_keeps_only_parts_from_the_request():
    async def generate(_prompt, **_kwargs):
        return "1. Invent a deadline. 2. Close the project."

    result = await ReasoningStrategies(generate).execute(
        'Read "/tmp/brief.txt" and copy "/tmp/report.txt" to "/tmp/archive.txt".',
        strategy=StrategyType.DECOMPOSE, bypass_amplifier=True,
    )

    assert result.sub_tasks == [
        'Read "/tmp/brief.txt"',
        'copy "/tmp/report.txt" to "/tmp/archive.txt".',
    ]
    assert "Invent a deadline" in result.content
    assert result.metadata["verification_status"] == "unmeasured"


@pytest.mark.asyncio
async def test_tool_augmented_degradation_does_not_mask_reasoning(monkeypatch):
    from core.brain import tool_augmented_reasoning

    monkeypatch.setattr(
        tool_augmented_reasoning,
        "tool_augmented_answer",
        lambda _query: (_ for _ in ()).throw(RuntimeError("cas unavailable")),
    )

    async def generate(prompt, **_kwargs):
        return "fallback answer"

    result = await ReasoningStrategies(generate).execute(
        "hello there",
        strategy=StrategyType.DIRECT,
        bypass_amplifier=True,
    )

    assert result.content == "fallback answer"
    assert result.strategy_used is StrategyType.DIRECT


@pytest.mark.asyncio
async def test_consistency_without_verification_uses_one_unmeasured_draft(monkeypatch):
    monkeypatch.setenv("AURA_REASONING_AMPLIFIER_V2", "0")
    calls = []

    async def generate(prompt, **_kwargs):
        calls.append(prompt)
        return "A provisional comparison."

    result = await ReasoningStrategies(generate).execute(
        "compare two possibilities",
        strategy=StrategyType.CONSISTENCY,
    )

    assert calls == ["compare two possibilities"]
    assert result.content == "A provisional comparison."
    assert result.strategy_used is StrategyType.DIRECT
    assert result.metadata["verification_status"] == "unmeasured"
    assert result.confidence == 0.0
