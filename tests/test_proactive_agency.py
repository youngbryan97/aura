"""Tests for the proactive agency bridge (goal → planned → pursued, gated)."""
from __future__ import annotations

import pytest

from core.agency.goal_pursuit import GoalPursuitEngine
from core.agency.proactive_agency import ProactiveAgency
from core.skills.fluid_executor import FluidExecutor, Step


class _OkVerifier:
    async def verify(self, predicate, args=None):
        from types import SimpleNamespace

        return SimpleNamespace(success=True, detail="ok")


async def _noop():
    return None


def _engine():
    return GoalPursuitEngine(executor=FluidExecutor(verifier=_OkVerifier(), sleep=lambda _s: _an()))


async def _an():
    return None


async def _planner(goal):
    return [Step(f"do:{goal[:10]}", _noop)]


@pytest.mark.asyncio
async def test_no_planner_with_default_disabled_is_safe_noop():
    pa = ProactiveAgency(pursuit=_engine(), default_planner_enabled=False)
    assert await pa.pursue_goal("organize my notes") is None
    assert pa.status()["has_planner"] is False


@pytest.mark.asyncio
async def test_default_pursuit_defers_while_local_investigation_is_open(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine

    monkeypatch.setattr(inquiry_engine, "_default_db_path", lambda: tmp_path / "inquiries.json")
    inquiries = inquiry_engine.InquiryEngine()
    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", lambda *args, **kwargs: inquiries)

    pa = ProactiveAgency(pursuit=_engine(), default_planner_enabled=True)
    goal = "Figure out the best approach to organizing notes"
    out = await pa.pursue_goal(goal)

    assert out is not None and out.deferred and not out.completed and out.attempts == 1
    assert inquiries.get_active_question().question == goal
    assert pa.status()["completed"] == 0


@pytest.mark.asyncio
async def test_pursues_goal_when_planner_registered():
    async def checked_plan(goal):
        return [Step(goal, _noop, verify="observed_result")]

    pa = ProactiveAgency(pursuit=_engine(), planner=checked_plan)
    out = await pa.pursue_goal("research the Knicks")
    assert out is not None and out.completed and out.verified
    assert pa.status()["completed"] == 1


@pytest.mark.asyncio
async def test_unverified_goal_does_not_count_as_completed():
    agency = ProactiveAgency(pursuit=_engine(), planner=_planner)
    out = await agency.pursue_goal("inspect the result")
    assert out is not None and out.completed and not out.verified
    assert "verification open" in out.reason
    assert agency.status()["completed"] == 0


@pytest.mark.asyncio
async def test_background_gate_blocks_when_not_allowed():
    pa = ProactiveAgency(pursuit=_engine(), planner=_planner, background_allowed=lambda: False)
    assert await pa.pursue_goal("do a thing") is None
    assert pa.status()["pursued"] == 0                 # never even planned


@pytest.mark.asyncio
async def test_timing_gate_defers():
    pa = ProactiveAgency(pursuit=_engine(), planner=_planner, timing_ok=lambda: False)
    out = await pa.pursue_goal("ping the user")
    assert out is not None and out.deferred and not out.completed


@pytest.mark.asyncio
async def test_empty_goal_ignored():
    pa = ProactiveAgency(pursuit=_engine(), planner=_planner)
    assert await pa.pursue_goal("") is None


@pytest.mark.asyncio
async def test_empty_plan_does_not_pursue():
    async def _empty_planner(goal):
        return []

    pa = ProactiveAgency(pursuit=_engine(), planner=_empty_planner)
    assert await pa.pursue_goal("unplannable") is None
    assert pa.status()["pursued"] == 0
