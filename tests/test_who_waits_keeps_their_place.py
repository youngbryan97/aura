"""Somebody who said they would wait keeps their place behind what her model is at work on.

LIVE 24 December 2026: her model was reading a conversation over for 47 s. The next question waited 12 s for it, twice, and a
smaller model answered somebody who had said they would wait 40 minutes.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from core.brain.llm import mlx_client
from core.runtime import response_policy
from core.runtime.response_policy import worth_waiting_longer
from core.utils.deadlines import get_deadline


@pytest.fixture(autouse=True)
def _nobody_waiting():
    response_policy.the_asker_will_wait(None)
    yield
    response_policy.the_asker_will_wait(None)


def test_a_place_is_kept_while_she_is_at_work_and_an_answer_still_fits() -> None:
    assert not worth_waiting_longer(1.0, time_left=None, quiet_for=0.0), "nobody said they would wait"
    response_policy.the_asker_will_wait(2400)
    assert worth_waiting_longer(47.0, time_left=None, quiet_for=2.0)
    assert not worth_waiting_longer(47.0, time_left=None, quiet_for=31.0), "her model has stopped"
    assert not worth_waiting_longer(47.0, time_left=40.0, quiet_for=2.0), "this request has less time than it has waited"
    response_policy.the_asker_will_wait(40)
    assert not worth_waiting_longer(47.0, time_left=None, quiet_for=2.0), "and so has whoever asked"


async def _in_line(monkeypatch, wait: float | None, heard_from: float, deadline=None, foreground: bool = True) -> tuple[bool, float]:
    """Whether a request gets a lane let go after 0.4 s, where the ordinary wait is 0.05 s, and how long it took to know."""
    client = mlx_client.MLXLocalClient(model_path="/models/test-32b")
    monkeypatch.setattr(client, "_request_lock_timeout", lambda *_args, **_kwargs: 0.05)
    assert client._try_acquire_request_lock(owner_label="another turn")
    client._last_heartbeat = time.time() - heard_from
    response_policy.the_asker_will_wait(wait)
    began = time.monotonic()
    turn = asyncio.create_task(client._acquire_request_lock(owner_label="Cortex", deadline=deadline, foreground_request=foreground))
    await asyncio.wait({turn}, timeout=0.4)
    took = time.monotonic() - began
    client._release_request_lock()
    got = await turn
    if got:
        client._release_request_lock()
    return got, took


async def test_a_request_keeps_its_place_in_the_line(monkeypatch) -> None:
    assert (await _in_line(monkeypatch, 2400, 0.0))[0] is True
    for wait, heard_from, more in ((None, 0.0, {}), (2400, 60.0, {}), (2400, 0.0, {"foreground": False}),
                                   (2400, 0.0, {"deadline": get_deadline(0.2)})):
        got, took = await _in_line(monkeypatch, wait, heard_from, **more)
        assert got is False and took < 0.35, (wait, heard_from, more)


@pytest.mark.parametrize("wait, heard_from, served", [(2400, 0.0, True), (None, 0.0, False), (2400, 60.0, False)])
async def test_a_turn_keeps_its_place_behind_another_persons(monkeypatch, wait, heard_from, served) -> None:
    monkeypatch.setattr(mlx_client, "_foreground_owner_wait_budget", lambda *_args, **_kwargs: 0.05)
    monkeypatch.setattr(mlx_client, "_foreground_owner_silence", lambda *_args: heard_from)
    response_policy.the_asker_will_wait(wait)
    first_ended = asyncio.Event()

    async def first() -> None:
        async with mlx_client._foreground_owner_context("first", foreground_request=True):
            await first_ended.wait()

    async def second() -> bool:
        try:
            async with mlx_client._foreground_owner_context("second", foreground_request=True):
                return first_ended.is_set()
        except TimeoutError:
            return False

    ahead = asyncio.create_task(first())
    await asyncio.sleep(0.02)
    behind = asyncio.create_task(second())
    await asyncio.wait({behind}, timeout=0.4)
    assert behind.done() is not served
    first_ended.set()
    assert await behind is served
    await ahead
