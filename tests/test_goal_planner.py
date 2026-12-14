"""Tests for the goal planner (goal text → executable plan)."""
from __future__ import annotations

import asyncio

import pytest

from core.agency.goal_planner import GoalPlanner
from core.skills.fluid_executor import FluidExecutor


async def _an():
    return None


def _executor():
    return FluidExecutor(verifier=None, sleep=lambda _s: _an())


# ── classification ────────────────────────────────────────────────────────

def test_classify_computational():
    assert GoalPlanner().classify("calculate 47 * 89") == "computational"
    assert GoalPlanner().classify("solve x^2 - 5*x + 6 = 0 for x") == "computational"


def test_classify_general_is_reasoning():
    assert GoalPlanner().classify("figure out the best approach to X") == "reasoning"
    assert GoalPlanner().classify("decide what to prioritize") == "reasoning"


def test_classify_empty_is_none():
    assert GoalPlanner().classify("") == "none"


# ── computational plan: exact answer, no model ────────────────────────────

@pytest.mark.asyncio
async def test_computational_plan_solves_exactly():
    results = []
    planner = GoalPlanner(on_result=lambda g, k, a: results.append((k, a)))
    steps = await planner.plan("what is 47 * 89")
    assert len(steps) == 1
    receipt = await _executor().run("compute", steps)
    assert receipt.completed
    assert results and results[0][0] == "computational" and "4183" in results[0][1]


@pytest.mark.asyncio
async def test_reasoning_plan_retains_the_goal_without_claiming_resolution(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine

    monkeypatch.setattr(inquiry_engine, "_default_db_path", lambda: tmp_path / "inquiries.json")
    inquiry = inquiry_engine.InquiryEngine()

    def get_service(name, default=None):
        assert name == "inquiry_engine"
        return inquiry

    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", get_service)

    captured = []
    planner = GoalPlanner(on_result=lambda g, k, a: captured.append((k, a)))
    goal = "How should I organize my notes?"
    steps = await planner.plan(goal)
    assert steps[0].name == "investigate"
    receipt = await _executor().run("reason", steps)
    assert not receipt.completed and not captured and receipt.steps[0].deferred
    held = inquiry_engine.InquiryEngine().get_active_question()
    assert held is not None and held.question == goal and held.id in receipt.steps[0].detail


# ── reach plan: governed ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_reach_plan_uses_governed_gateway():
    from core.skills.reach_gateway import ReachGateway, ReachPolicy

    class _FakeResp:
        status_code = 200
        text = "service ok"

    class _FakeHttp:
        async def request(self, method, url, json=None, headers=None, *, follow_redirects):
            return _FakeResp()

    gw = ReachGateway(policy=ReachPolicy(read_hosts=frozenset({"api.example.com"})), http=_FakeHttp())
    captured = []
    planner = GoalPlanner(reach=gw, on_result=lambda g, k, a: captured.append((k, a)))
    assert await asyncio.to_thread(planner.classify, "fetch https://api.example.com/status") == "reach"
    steps = await planner.plan("fetch https://api.example.com/status")
    receipt = await _executor().run("reach", steps)
    assert receipt.completed and receipt.verification_complete
    assert receipt.steps[0].detail == "Observed GET 200 from https://api.example.com/status"
    assert captured and captured[0][0] == "reach" and "service ok" in captured[0][1]
    assert await planner.plan("fetch https://api.example.com/status", avoid=("reach",)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", [
    'Review the phrase "fetch https://api.example.com/status".',
    "Do not fetch https://api.example.com/status",
    "Fetch https://api.example.com/status and decide what to tell the team",
    "Send a HEAD request to https://api.example.com/status",
    "Send a GET request to https://api.example.com/status with a timeout of 5 seconds",
])
async def test_reach_requires_a_complete_get_supported_by_its_gateway(goal):
    planner = GoalPlanner(reach=object())
    assert all(step.approach != "reach" for step in await planner.plan(goal))


@pytest.mark.asyncio
async def test_empty_goal_yields_no_steps():
    assert await GoalPlanner().plan("") == []
