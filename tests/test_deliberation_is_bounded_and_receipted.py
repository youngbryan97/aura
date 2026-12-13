"""A missing or incomplete deliberation leaves the choice open."""

from __future__ import annotations

import asyncio

import pytest

from core.brain.deliberation import Decision, DeliberationController

ACTIONS = ["restart the worker", "wait and retry"]


class _Voice:
    async def generate(self, *args, **kwargs):
        pytest.fail("deliberation attempted to give its choice to the voice model")


@pytest.mark.asyncio
async def test_a_hanging_native_search_leaves_no_action(monkeypatch):
    controller = DeliberationController(_Voice())

    async def hang(*args, **kwargs):
        await asyncio.sleep(3600)

    monkeypatch.setattr(controller, "_native_system2_deliberate", hang)
    decision = await controller.deliberate("ctx", ACTIONS, deliberation_timeout_s=0.01)
    assert decision.action == "" and decision.confidence == 0.0
    assert "TimeoutError" in decision.reason
    assert decision.metadata["deliberated"] is False


@pytest.mark.asyncio
async def test_a_native_failure_remains_a_failed_decision(monkeypatch):
    controller = DeliberationController(_Voice())

    async def fail(*args, **kwargs):
        raise RuntimeError("prediction source unavailable")

    monkeypatch.setattr(controller, "_native_system2_deliberate", fail)
    decision = await controller.deliberate("ctx", ACTIONS)
    assert decision.action == "" and decision.confidence == 0.0
    assert "RuntimeError" in decision.reason


@pytest.mark.asyncio
async def test_native_cancellation_reaches_the_caller(monkeypatch):
    controller = DeliberationController(_Voice())

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(controller, "_native_system2_deliberate", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await controller.deliberate("ctx", ACTIONS)


@pytest.mark.asyncio
async def test_disabled_native_path_has_no_model_fallback():
    controller = DeliberationController(_Voice())
    decision = await controller.deliberate("ctx", ACTIONS, use_native_system2=False)
    assert decision.action == "" and decision.metadata["deliberated"] is False


@pytest.mark.asyncio
async def test_a_native_decision_is_passed_through(monkeypatch):
    controller = DeliberationController(_Voice())
    made = Decision(action=ACTIONS[0], reason="observed", raw="", confidence=0.9)

    async def decided(*args, **kwargs):
        return made

    monkeypatch.setattr(controller, "_native_system2_deliberate", decided)
    assert await controller.deliberate("ctx", ACTIONS) is made
