from types import SimpleNamespace

import pytest

from core.orchestrator.meta_cognition_shard import MetaCognitionShard


@pytest.mark.asyncio
async def test_reasoning_monitor_reads_the_settled_turn_without_model_judgment():
    import json
    from unittest.mock import AsyncMock

    from core.consciousness.metacognition import MetaCognitionEngine
    from core.runtime.turn_outcome import TurnOutcome, VerificationGrade, bind_turn

    model = SimpleNamespace(think=AsyncMock(side_effect=AssertionError("model judgment was requested")))
    engine = MetaCognitionEngine(model)
    observed = await engine.monitor.assess_reasoning("Check the sum", "I'm certain.", {"success": True})
    assert observed.outcome_status == "unknown" and observed.confidence is None
    assert observed.reasoning_quality.value == "unmeasured"

    turn = TurnOutcome(origin="test")
    candidate = turn.record_candidate("Eight.", source="native computation", verification=VerificationGrade.POSTCONDITION_VERIFIED)
    turn.mark_served("Eight.", candidate_id=candidate)
    receipt = turn.finalize()
    with bind_turn(turn):
        observed = await engine.after_reasoning("Check the sum", "I must not say Eight.", "Eight.", success=False)
    assert observed.turn_id == receipt.turn_id
    assert observed.outcome_status == receipt.status.value
    assert observed.verification_grade == receipt.verification_grade.value
    assert observed.confidence is None and observed.reasoning_quality.value == "unmeasured"
    audit = json.loads(await engine.perform_architectural_audit())
    assert audit["recorded_turn_outcomes"] == {"unknown": 1, receipt.status.value: 1}
    assert audit["reasoning_samples"] == 1
    model.think.assert_not_awaited()


class AsyncCallRecorder:
    def __init__(self):
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append(SimpleNamespace(args=args, kwargs=kwargs))


@pytest.mark.asyncio
async def test_meta_cognition_audit_loop_defers_when_background_policy_blocks(monkeypatch):
    orchestrator = SimpleNamespace(status=SimpleNamespace(healthy=True))
    shard = MetaCognitionShard(orchestrator)
    shard.is_running = True
    perform_audit = AsyncCallRecorder()
    shard.perform_audit = perform_audit

    monkeypatch.setattr(
        "core.orchestrator.meta_cognition_shard.background_activity_reason",
        lambda *args, **kwargs: "failure_lockdown_0.24",
    )

    sleep_calls = {"count": 0}

    async def _fake_sleep(_seconds):
        sleep_calls["count"] += 1
        shard.is_running = False

    monkeypatch.setattr("core.orchestrator.meta_cognition_shard.asyncio.sleep", _fake_sleep)

    await shard._audit_loop()

    assert perform_audit.calls == []
    assert sleep_calls["count"] == 1
