"""Tests for autonomous goal pursuit (the orchestrator over fluid + parallel)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.agency.goal_pursuit import GoalPursuitEngine
from core.agency.parallel_executor import ParallelExecutor, ParallelTask
from core.skills.fluid_executor import FluidExecutor, Step


class _Verifier:
    def __init__(self, results=None):
        self._results = {k: list(v) for k, v in (results or {}).items()}

    async def verify(self, predicate, args=None):
        """Scripted results, with the LAST one repeating once the script ends.

        It used to fall back to True for every call past the script, so
        ``{"bad": [False, False, False]}`` meant "fails three times, then
        passes" — and a fourth verification, from an attempt the executor was
        entitled to make, turned a test about never succeeding into a
        completed pursuit. A predicate nobody scripted still passes.
        """
        from types import SimpleNamespace

        seq = self._results.get(predicate)
        if seq is None:
            ok = True
        elif len(seq) > 1:
            ok = seq.pop(0)
        else:
            ok = seq[0]
        return SimpleNamespace(success=ok, detail=str(ok))


async def _noop():
    return None


def _engine(verifier=None, **kw):
    ex = FluidExecutor(verifier=verifier or _Verifier(), sleep=lambda _s: _an())
    pex = ParallelExecutor(executor_factory=lambda: FluidExecutor(verifier=verifier or _Verifier(), sleep=lambda _s: _an()))
    return GoalPursuitEngine(executor=ex, parallel=pex, **kw)


async def _an():
    return None


@pytest.mark.asyncio
async def test_pursue_sequential_to_completion():
    eng = _engine(_Verifier({"file_exists": [True]}))
    out = await eng.pursue("make file", [Step("write", _noop, verify="file_exists")])
    assert out.completed and out.attempts == 1 and not out.deferred


@pytest.mark.asyncio
async def test_pursue_parallel_to_completion():
    eng = _engine()
    tasks = [
        ParallelTask("research-a", [Step("a", _noop)]),
        ParallelTask("research-b", [Step("b", _noop)]),
    ]
    out = await eng.pursue("research two things", tasks, parallel=True)
    assert out.completed
    assert out.receipts[0].all_completed


@pytest.mark.asyncio
async def test_timing_gate_defers():
    eng = _engine()
    out = await eng.pursue("ping user", [Step("x", _noop)], timing_ok=lambda: False)
    assert out.deferred and not out.completed and "timing" in out.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("reading", ["yes", None, RuntimeError("clock unavailable")])
async def test_missing_or_unreadable_timing_never_admits_pursuit(reading):
    def timing():
        if isinstance(reading, RuntimeError):
            raise reading
        return reading

    async def action():
        pytest.fail("An unreadable timing observation admitted an action.")

    out = await _engine().pursue("act", [Step("action", action)], timing_ok=timing)
    assert out.deferred and not out.completed and out.attempts == 0


@pytest.mark.asyncio
async def test_timing_gate_async_allows():
    eng = _engine()

    async def _ok():
        return True

    out = await eng.pursue("act", [Step("x", _noop)], timing_ok=_ok)
    assert out.completed


@pytest.mark.asyncio
async def test_follow_through_replans_after_stall():
    # first plan's step fails verification; replan supplies a working step.
    eng = _engine(_Verifier({"bad": [False, False, False], "good": [True]}), max_replans=1)
    replans = []

    def _replan(receipt):
        replans.append(receipt)
        return [Step("recovered", _noop, verify="good")]

    out = await eng.pursue("ship it", [Step("broken", _noop, verify="bad", max_retries=2)], replan=_replan)
    assert out.completed and out.attempts == 2 and len(replans) == 1


@pytest.mark.asyncio
async def test_implicit_plan_can_recover_without_language_generation(monkeypatch):
    from unittest.mock import AsyncMock

    original = Step("observe", _noop, verify="unavailable", max_retries=0)
    alternate = Step("observe another way", _noop, verify="found")
    planner = SimpleNamespace(plan=AsyncMock(return_value=[original]))
    monkeypatch.setattr("core.agency.goal_planner.get_goal_planner", lambda: planner)

    def replanner(goal, plan, *, think):
        assert think is None and plan == [original]

        async def revise(receipt):
            assert not receipt.completed and receipt.steps[-1].name == original.name
            return [alternate]

        return revise

    monkeypatch.setattr("core.agency.replanning.replanner", replanner)
    engine = _engine(_Verifier({"unavailable": [False], "found": [True]}), max_replans=1)
    outcome = await engine.pursue("observe a missing result")
    assert outcome.completed and outcome.verified and outcome.attempts == 2


@pytest.mark.asyncio
async def test_repair_keeps_the_proved_prefix_without_dispatching_it_again():
    effects = []

    async def send():
        effects.append("sent")

    first = Step("send the receipt", send, verify="sent")
    stalled = Step("read the status", _noop, verify="unreadable", max_retries=0)
    fixed = Step("read the status another way", _noop, verify="found")
    engine = _engine(_Verifier({"sent": [True], "unreadable": [False], "found": [True]}), max_replans=1)

    outcome = await engine.pursue("send and track", [first, stalled], replan=lambda _: [first, fixed])

    assert effects == ["sent"]
    assert outcome.completed and outcome.verified and outcome.attempts == 2
    assert [step.name for step in outcome.receipts[-1].steps] == [first.name, fixed.name]
    assert outcome.receipts[-1].verified_progress == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrite_receipt", [False, True])
async def test_repair_cannot_replay_an_effect_under_a_new_step_with_the_same_name(rewrite_receipt):
    effects = []

    async def send():
        effects.append("sent")

    first = Step("send the receipt", send, verify="sent")
    copy = Step(first.name, send, verify="sent")
    stalled = Step("read the status", _noop, verify="unreadable", max_retries=0)
    engine = _engine(_Verifier({"sent": [True], "unreadable": [False]}), max_replans=1)

    def replan(receipt):
        if rewrite_receipt:
            receipt.steps[0].action_completed = False
            receipt.steps.clear()
        return [copy, stalled]

    outcome = await engine.pursue("send and track", [first, stalled], replan=replan)

    assert effects == ["sent"]
    assert outcome.deferred and not outcome.completed and not outcome.verified
    assert outcome.attempts == 1
    assert "completed actions" in outcome.reason
    assert outcome.receipts[0].steps[0].action_completed


@pytest.mark.asyncio
async def test_no_replan_returns_not_completed():
    # No replan means max_replans=0. The engine defaults to 1 and builds its
    # own repairer, so this ran a second attempt with a repaired plan — which
    # is the engine working, and the opposite of what the test is named for.
    eng = _engine(_Verifier({"bad": [False, False, False]}), max_replans=0)
    out = await eng.pursue("ship it", [Step("broken", _noop, verify="bad", max_retries=2)])
    assert not out.completed and not out.deferred and out.attempts == 1
    assert out.receipts and not out.receipts[0].completed


@pytest.mark.asyncio
async def test_a_policy_refusal_stops_optional_steps_and_replanning():
    attempts = []

    async def must_not_dispatch():
        attempts.append("dispatched")
        pytest.fail("The pursuit continued after a policy refusal.")

    engine = GoalPursuitEngine(executor=FluidExecutor(
        gateway=SimpleNamespace(approve=lambda _name: {"allowed": False, "reason": "policy refused"}),
    ))
    outcome = await engine.pursue(
        "inspect the result",
        [Step("optional inspection", must_not_dispatch, optional=True), Step("next path", must_not_dispatch)],
        replan=lambda _receipt: pytest.fail("A refusal triggered an alternative route."),
    )

    assert outcome.reason == "blocked by governance"
    assert not outcome.completed and not attempts
    receipt, = outcome.receipts
    assert receipt.outcome == "blocked_by_governance"
    result, = receipt.steps
    assert result.blocked


@pytest.mark.asyncio
async def test_a_user_stop_ends_follow_through(monkeypatch):
    async def stopped(*_args, **_kwargs):
        return SimpleNamespace(stopped=True)

    monkeypatch.setattr("core.skills.fluid_executor.a_word_in", stopped)
    outcome = await _engine().pursue(
        "continue the plan", [Step("initial step", _noop)],
        replan=lambda _receipt: pytest.fail("A stopped pursuit started another plan."),
    )
    assert not outcome.completed and outcome.reason == "stopped by the user"
    assert outcome.attempts == 1 and not outcome.receipts[0].steps


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [
    {"allowed": False, "reason": "policy refused"},
    {"allowed": "false", "reason": "unreadable decision"},
])
async def test_parallel_refusal_cannot_trigger_an_alternative_route(verdict):
    engine = GoalPursuitEngine(parallel=ParallelExecutor(
        may_run=lambda _task: verdict,
    ))
    outcome = await engine.pursue(
        "look up the items", [ParallelTask("look up the first item", [Step("read", _noop)])], parallel=True,
        replan=lambda _receipt: pytest.fail("A refused task triggered a new plan."),
    )
    assert not outcome.completed and outcome.reason == "blocked by governance"
    assert outcome.receipts[0].refused_count == 1


@pytest.mark.asyncio
async def test_parallel_deadline_after_an_action_does_not_replan_an_unknown_effect():
    import asyncio

    effects = []

    async def measure_then_wait():
        effects.append("sample recorded")
        await asyncio.Event().wait()

    engine = GoalPursuitEngine(parallel=ParallelExecutor(
        may_run=lambda _task: True,
        per_task_timeout_s=0.1,
        executor_factory=lambda: FluidExecutor(verifier=_Verifier(), sleep=lambda _s: _an()),
    ))
    outcome = await engine.pursue(
        "observe both samples",
        [ParallelTask("first", [Step("measure", measure_then_wait)]),
         ParallelTask("second", [Step("measure", _noop)])],
        parallel=True,
        replan=lambda _receipt: pytest.fail("A task whose effect is unknown must not be retried"),
    )
    assert effects == ["sample recorded"]
    assert outcome.deferred and not outcome.completed
    assert outcome.reason == "the previous action needs reconciliation"
    assert outcome.receipts[0].completed_count == 1
