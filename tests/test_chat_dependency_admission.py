"""A dependency still initializing must get its chance to finish admission.

A smaller lane that fits is the answer where memory is short and will not come
back (b6069a445, 27 September). It is no answer to a chat that is still waking,
which takes seconds, nor for whoever has said how long they will wait. Whether
it fits is read from the host's memory, so each test says which host it is on;
left to the real one, this test passed on a full machine and failed on an idle
one.
"""

import pytest


SHORT_OF_MEMORY = "foreground_warmup_deferred:memory_pressure:81.0%/11.9GB"


class _Gate:
    def __init__(self, why: str) -> None:
        self.calls = 0
        self.why = why

    async def ensure_foreground_ready(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError(self.why)
        return {"conversation_ready": True, "state": "ready"}


async def _admit(monkeypatch, *, smaller_lane_fits: bool, why: str = "chat_dependencies_warming"):
    from interface.routes import chat, chat_foreground_lane

    async def yield_once(_delay):
        return None

    monkeypatch.setattr(chat.asyncio, "sleep", yield_once)
    monkeypatch.setattr(chat_foreground_lane, "_a_smaller_lane_already_fits", lambda: smaller_lane_fits)
    gate = _Gate(why)
    _, reason, hard_failure, lane = await chat._admit_to_foreground_lane(
        _remaining_foreground_budget=lambda **kwargs: 30.0,
        gate=gate,
        lane={"state": "ready", "conversation_ready": False},
    )
    return gate, reason, hard_failure, lane


@pytest.mark.asyncio
async def test_dependency_warmup_retries_without_downgrading(monkeypatch):
    gate, reason, hard_failure, lane = await _admit(monkeypatch, smaller_lane_fits=False)
    assert gate.calls == 2
    assert reason == ""
    assert hard_failure is False
    assert lane["conversation_ready"] is True


@pytest.mark.asyncio
async def test_a_chat_still_waking_is_waited_for_though_a_smaller_lane_fits(monkeypatch):
    """21 December 2026: a question typed as she finished waking went to the smallest lane, 6.9 s before she was ready."""
    gate, reason, _hard_failure, lane = await _admit(monkeypatch, smaller_lane_fits=True)
    assert gate.calls == 2 and reason == "" and lane["conversation_ready"] is True


@pytest.mark.asyncio
async def test_a_lane_that_fits_already_is_not_kept_waiting(monkeypatch):
    gate, reason, _hard_failure, _lane = await _admit(monkeypatch, smaller_lane_fits=True, why=SHORT_OF_MEMORY)
    assert gate.calls == 1
    assert reason, "a turn that did not wait has to say why the cortex did not answer it"


@pytest.mark.asyncio
async def test_whoever_said_how_long_they_will_wait_is_not_given_the_smaller_lane(monkeypatch):
    from core.runtime import response_policy

    token = response_policy._THE_ASKER_WAITS.set(1200.0)
    try:
        gate, reason, _hard_failure, _lane = await _admit(monkeypatch, smaller_lane_fits=True, why=SHORT_OF_MEMORY)
    finally:
        response_policy._THE_ASKER_WAITS.reset(token)
    assert gate.calls == 2 and reason == ""
