"""A deadline asks how long; what matters about long work is whether it stopped.

LIVE 2026-09-20 at 09:27: a game she had been asked to play until the 2048
tile was killed an hour in — "Task computer_use timed out" — while it was
landing a move every two seconds and had climbed 32, 64, 128 and 256.
"""
from __future__ import annotations

import asyncio
import contextlib
import time

import pytest

from core.governance_context import (
    GovernanceViolationError,
    get_active_governance,
    local_internal_governed_scope,
    require_governance,
    stay_governed_for,
)
from core.resilience.cognitive_governor import CognitiveGovernor
from core.runtime.still_getting_somewhere import a_place_to_report_it, it_got_somewhere


@pytest.mark.asyncio
async def test_work_that_reports_nothing_still_times_out():
    async def wedged():
        await asyncio.sleep(5)
        return {"ok": True}

    result = await CognitiveGovernor().execute_safely(
        "wedged", wedged, timeout_seconds=0.05
    )
    assert result["status"] == "timeout"


@pytest.mark.asyncio
async def test_a_queued_call_checks_the_circuit_again_before_dispatch(monkeypatch):
    governor = CognitiveGovernor(max_concurrent_tasks=1, base_backoff=0.1)
    governor.max_errors = 1
    failing = asyncio.Event()
    fail = asyncio.Event()
    recovered = asyncio.Event()
    cool_down = governor._cooldown_recovery

    async def track_recovery(cooldown):
        await cool_down(cooldown)
        recovered.set()

    monkeypatch.setattr(governor, "_cooldown_recovery", track_recovery)

    async def breaks():
        failing.set()
        await fail.wait()
        raise RuntimeError("fixture failure")

    async def next_call():
        return {"ok": True}

    active = asyncio.create_task(governor.execute_safely("active", breaks))
    await failing.wait()
    queued = asyncio.create_task(governor.execute_safely("queued", next_call))
    await asyncio.sleep(0)
    fail.set()
    assert (await active)["status"] == "failed"
    result = await queued
    assert result["deferred"] is True and result["reason"] == "circuit_open"
    assert 0 < result["retry_after_s"] <= 0.2
    await asyncio.wait_for(recovered.wait(), timeout=2)
    assert await governor.execute_safely("queued", next_call) == {"ok": True}
    assert governor.circuit_state == "CLOSED"


@pytest.mark.asyncio
async def test_work_that_keeps_moving_is_given_as_long_again():
    async def playing():
        for _ in range(10):
            await asyncio.sleep(0.02)
            it_got_somewhere("a key landed")
        return {"ok": True, "moves": 10}

    result = await CognitiveGovernor().execute_safely(
        "playing", playing, timeout_seconds=0.05
    )
    assert result == {"ok": True, "moves": 10}


@pytest.mark.asyncio
async def test_work_that_moved_and_then_stopped_is_cancelled():
    cancelled: list[bool] = []

    async def stalls():
        it_got_somewhere("one key landed")
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return {"ok": True}

    result = await CognitiveGovernor().execute_safely(
        "stalls", stalls, timeout_seconds=0.05
    )
    assert result["status"] == "timeout"
    assert cancelled == [True], "the work it gave up on is stopped"


@pytest.mark.asyncio
async def test_a_stop_waits_for_the_nested_governed_work_to_put_its_state_away():
    governor = CognitiveGovernor()
    started = asyncio.Event()
    saved = asyncio.Event()
    stopped = asyncio.Event()

    async def work():
        try:
            it_got_somewhere("the first action landed")
            started.set()
            await stopped.wait()
            pytest.fail("the cancelled turn kept acting")
        finally:
            await asyncio.sleep(0)
            saved.set()

    async def turn():
        return await governor.execute_safely("nested work", work)

    running = asyncio.create_task(governor.execute_safely("turn", turn))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        running.cancel("stop requested")
        with pytest.raises(asyncio.CancelledError, match="stop requested"):
            await running
        assert saved.is_set()
        assert governor.error_count == 0
    finally:
        stopped.set()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_report_from_nowhere_is_not_an_error():
    assert it_got_somewhere("nobody is listening") is False


@pytest.mark.asyncio
async def test_nested_work_reports_to_its_active_owner_and_late_work_cannot():
    finish = asyncio.Event()
    descendant = None

    async def finish_late():
        await finish.wait()
        return it_got_somewhere("late report")

    async def nested():
        nonlocal descendant
        assert it_got_somewhere("verified step")
        descendant = asyncio.create_task(finish_late())
        return {"ok": True}

    with a_place_to_report_it() as outer:
        assert await CognitiveGovernor().execute_safely("nested", nested) == {"ok": True}
        assert outer.note == "verified step"
        assert it_got_somewhere("caller continued")
        assert outer.note == "caller continued"
        finish.set()
        assert await descendant is False
        assert outer.note == "caller continued"
    assert it_got_somewhere("there is no longer an owner") is False


def test_a_move_landed_in_a_game_on_a_page_reaches_the_pages_pursuit():
    """LIVE 2026-10-03 08:57: a move every few seconds, and the page's pursuit
    was ended for 600 seconds with no progress."""
    import inspect

    from core.skills import screen_pursuit_acting
    from core.skills.sovereign_browser_one_question import SAYING_IT_MOVES, it_moves

    with a_place_to_report_it() as outside:
        it_moves("one move in")
        assert outside.note == "one move in"
        heard: list[str] = []
        held = SAYING_IT_MOVES.set(heard.append)
        try:
            it_moves("two moves in")
        finally:
            SAYING_IT_MOVES.reset(held)
        assert heard == ["two moves in"] and outside.note == "one move in"
    assert "it_moves(" in inspect.getsource(screen_pursuit_acting)


# ── what it is allowed lasts as long as it is let go on ─────────────────────
#
# LIVE 29 November 2026 at 05:30:57 a game was given as long again, and the click it made in that second was refused:
# what it was allowed had run out with its first time.

BUDGET = 0.3


@contextlib.contextmanager
def _allowed_for(seconds):
    """A governed scope of so long. One is never made shorter than half a minute, so it is cut to that here."""
    with local_internal_governed_scope("a test of how long it lasts", domain="tool_execution") as token:
        token.ttl = seconds
        yield token


async def _clicks(for_s, *, says=True):
    until, made = time.monotonic() + for_s, 0
    while time.monotonic() < until:
        require_governance("a click", strict=True)
        made += 1
        if says:
            it_got_somewhere("a click")
        await asyncio.sleep(BUDGET / 10)
    return made


@pytest.fixture(autouse=True)
def the_rule_as_it_is_where_she_runs(monkeypatch):
    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "strict")


@pytest.mark.asyncio
async def test_work_given_as_long_again_is_still_allowed_to_act():
    with _allowed_for(BUDGET):
        made = await CognitiveGovernor().execute_safely("playing", lambda: _clicks(5 * BUDGET), timeout_seconds=BUDGET)
    assert isinstance(made, int) and made > 10, made


@pytest.mark.asyncio
async def test_without_it_the_click_after_its_first_time_is_refused():
    """What the test above would do had nothing kept it allowed."""
    with _allowed_for(BUDGET):
        with pytest.raises(GovernanceViolationError):
            await _clicks(5 * BUDGET)


@pytest.mark.asyncio
async def test_what_it_was_allowed_ends_when_the_work_is_over_or_stopped():
    refused = []

    async def leaves_one_behind():
        async def later():
            await asyncio.sleep(BUDGET)
            try:
                require_governance("a click", strict=True)
            except GovernanceViolationError as error:
                refused.append(error)

        leaves_one_behind.left = asyncio.ensure_future(later())
        return "over"

    with _allowed_for(BUDGET):
        assert await CognitiveGovernor().execute_safely("leaves", leaves_one_behind, timeout_seconds=BUDGET) == "over"
    await leaves_one_behind.left
    assert len(refused) == 1

    with _allowed_for(BUDGET) as token:
        stopped = await CognitiveGovernor().execute_safely("quiet", lambda: _clicks(50 * BUDGET, says=False), timeout_seconds=BUDGET)
        assert stopped["status"] == "timeout" and get_active_governance() is token
    assert get_active_governance() is None


def test_it_only_lengthens_and_brings_nothing_back():
    assert stay_governed_for(60.0) is False, "there is no scope here to lengthen"
    with _allowed_for(50.0) as token:
        assert stay_governed_for(1.0) is True and token.ttl == 50.0
        assert stay_governed_for(90.0) is True and 90.0 <= token.ttl < 100.0
        token.ttl = -1.0
        assert stay_governed_for(60.0) is False and token.ttl == -1.0 and get_active_governance() is None


@pytest.mark.asyncio
async def test_work_that_was_allowed_nothing_is_given_nothing():
    said = await CognitiveGovernor().execute_safely("not allowed", lambda: _clicks(5 * BUDGET), timeout_seconds=BUDGET)
    assert said["status"] == "failed" and "outside governed context" in said["error"]
