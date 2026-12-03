"""Idle play reaches the verified practice owner through the service registry."""
from __future__ import annotations

import asyncio
import time

import pytest

import core.agency.self_play as self_play
from core.learning.selfplay_flywheel import SelfPlayFlywheel


@pytest.mark.parametrize("idle_for", [0.0, 1799.0, 1801.0])
def test_only_a_real_idle_window_reaches_the_practice_owner(monkeypatch, idle_for):
    requested = []
    now = 5000.0

    class Practice:
        def request_practice_check(self):
            requested.append(True)

    def service(name, default=None):
        assert name == "selfplay_flywheel"
        return Practice()

    monkeypatch.setattr(self_play.time, "time", lambda: now)
    monkeypatch.setattr(self_play, "get_runtime_service", service)
    play = self_play.ContinuousSelfPlay()
    asyncio.run(play.trigger_cycle(now - idle_for))
    asyncio.run(play.trigger_cycle(0.0))
    assert len(requested) == int(idle_for >= 1800)


@pytest.mark.asyncio
async def test_idle_checks_coalesce_without_dispatching_practice(monkeypatch):
    monkeypatch.setenv("AURA_SELFPLAY_FLYWHEEL", "1")
    flywheel = SelfPlayFlywheel()
    assert not flywheel.request_practice_check()
    await flywheel.start()
    try:
        assert flywheel.request_practice_check() is True
        assert flywheel.request_practice_check() is False
        assert not flywheel._last_burst_at
    finally:
        await flywheel.stop()
