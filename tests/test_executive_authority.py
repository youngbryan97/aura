import asyncio
import time
from types import SimpleNamespace

import pytest

from core.consciousness.executive_authority import ExecutiveAuthority
from core.state.aura_state import AuraState


class AsyncCallFixture:
    def __init__(self, return_value=None, side_effect=None):
        self.return_value = return_value
        self.side_effect = side_effect
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.side_effect is not None:
            result = self.side_effect(*args, **kwargs)
            if hasattr(result, "__await__"):
                return await result
            return result
        return self.return_value

    @property
    def await_args(self):
        return self.calls[-1] if self.calls else None

    @property
    def await_count(self):
        return len(self.calls)

    def assert_awaited_once(self):
        assert len(self.calls) == 1


@pytest.mark.asyncio
async def test_executive_authority_queues_and_refreshes_initiatives(service_container):
    state = AuraState()

    repo = SimpleNamespace()
    repo.current = state
    repo.get_current = AsyncCallFixture(side_effect=lambda: repo.current)

    async def _commit(new_state, _cause):
        repo.current = new_state
        return new_state

    repo.commit = AsyncCallFixture(side_effect=_commit)
    service_container.register_instance("state_repository", repo)

    authority = ExecutiveAuthority()

    first = await authority.queue_initiative(
        "Investigate thermal surprise",
        source="personhood_engine",
        urgency=0.55,
    )
    second = await authority.queue_initiative(
        "Investigate thermal surprise",
        source="personhood_engine",
        urgency=0.9,
    )

    assert first["ok"] is True
    assert first["action"] == "queued"
    assert second["reason"] == "initiative_refreshed"
    assert repo.commit.await_count == 2
    assert repo.current.cognition.pending_initiatives[0]["goal"] == "Investigate thermal surprise"
    assert repo.current.cognition.pending_initiatives[0]["urgency"] == pytest.approx(0.9, abs=1e-6)


@pytest.mark.asyncio
async def test_same_title_keeps_producer_subjects_separate():
    authority = ExecutiveAuthority()
    state = AuraState()
    state, _ = await authority.propose_initiative_to_state(
        state, "Check the observation", source="owner_work", kind="assessment",
    )
    state, _ = await authority.propose_initiative_to_state(
        state, "Check the observation", source="motivation_update", kind="marked",
        metadata={"research_subject": "the sampling gap"},
    )

    by_source = {item["source"]: item for item in state.cognition.pending_initiatives}
    assert len(by_source) == 2
    assert "research_subject" not in by_source["owner_work"]["metadata"]
    assert by_source["motivation_update"]["metadata"]["research_subject"] == "the sampling gap"


@pytest.mark.asyncio
async def test_executive_authority_reroutes_low_urgency_output_to_secondary(service_container):
    gate = SimpleNamespace(emit=AsyncCallFixture())
    orch = SimpleNamespace(
        output_gate=gate,
        _last_user_interaction_time=time.time() - 5.0,
        status=SimpleNamespace(is_processing=False),
        is_busy=False,
    )

    service_container.register_instance("orchestrator", orch)
    service_container.register_instance(
        "executive_closure",
        SimpleNamespace(
            get_status=lambda: {
                "dominant_need": "stability",
                "need_pressure": 0.91,
                "closure_score": 0.24,
                "vitality": 0.78,
            }
        ),
    )

    authority = ExecutiveAuthority(orch)
    result = await authority.release_expression(
        "I noticed a pattern worth holding internally for now.",
        source="personhood_engine",
        urgency=0.45,
    )

    assert result["ok"] is True
    assert result["target"] == "secondary"
    gate.emit.assert_awaited_once()
    _, kwargs = gate.emit.await_args
    assert kwargs["target"] == "secondary"
    assert kwargs["metadata"]["autonomous"] is True
    assert kwargs["metadata"]["authority_reason"] in {"runtime_guard", "closure_low", "user_recently_active"}


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", ["accepted-output", None])
async def test_executive_authority_requires_a_primary_delivery_receipt(service_container, receipt):
    gate = SimpleNamespace(emit=AsyncCallFixture(return_value=receipt))
    orch = SimpleNamespace(
        output_gate=gate,
        _last_user_interaction_time=time.time() - 300.0,
        status=SimpleNamespace(is_processing=False),
        is_busy=False,
    )

    service_container.register_instance("orchestrator", orch)
    service_container.register_instance(
        "executive_closure",
        SimpleNamespace(
            get_status=lambda: {
                "dominant_need": "curiosity",
                "need_pressure": 0.21,
                "closure_score": 0.82,
                "vitality": 0.91,
            }
        ),
    )

    authority = ExecutiveAuthority(orch)
    result = await authority.release_expression(
        "I found something important and I want to share it with you now.",
        source="initiative_engine",
        urgency=0.95,
        metadata={"voice": True},
    )

    assert result["ok"] is bool(receipt)
    assert result["target"] == "primary"
    assert result.get("output_receipt_id") == receipt
    assert result["action"] == ("released" if receipt else "deferred")
    gate.emit.assert_awaited_once()
    _, kwargs = gate.emit.await_args
    assert kwargs["target"] == "primary"
    assert kwargs["metadata"]["spontaneous"] is True
    assert kwargs["metadata"]["force_user"] is True
    assert kwargs["metadata"]["voice"] is True


@pytest.mark.asyncio
async def test_executive_authority_reroutes_visible_presence_when_user_was_recently_active(service_container):
    gate = SimpleNamespace(emit=AsyncCallFixture())
    orch = SimpleNamespace(
        output_gate=gate,
        _last_user_interaction_time=time.time() - 12.0,
        status=SimpleNamespace(is_processing=False),
        is_busy=False,
    )

    service_container.register_instance("orchestrator", orch)
    service_container.register_instance(
        "executive_closure",
        SimpleNamespace(
            get_status=lambda: {
                "dominant_need": "curiosity",
                "need_pressure": 0.33,
                "closure_score": 0.34,
                "vitality": 0.68,
            }
        ),
    )

    authority = ExecutiveAuthority(orch)
    result = await authority.release_expression(
        "I keep circling back to that idea, and I want to say it out loud.",
        source="proactive_presence",
        urgency=0.72,
        metadata={"visible_presence": True, "overt_presence": True},
    )

    assert result["ok"] is True
    assert result["target"] == "secondary"
    gate.emit.assert_awaited_once()
    _, kwargs = gate.emit.await_args
    assert kwargs["target"] == "secondary"
    assert kwargs["metadata"]["visible_presence"] is True
    assert kwargs["metadata"]["spontaneous"] is False
    assert kwargs["metadata"]["authority_reason"] == "user_recently_active"


@pytest.mark.asyncio
async def test_release_claims_in_flight_expression_within_its_exchange(service_container):
    started = asyncio.Event()
    finish = asyncio.Event()

    async def emit(_content, **kwargs):
        if kwargs["metadata"]["transcript_exchange_id"] == "first":
            started.set()
            await finish.wait()
        return "output-receipt"

    gate = SimpleNamespace(emit=AsyncCallFixture(side_effect=emit))
    authority = ExecutiveAuthority(SimpleNamespace(output_gate=gate))
    words = "Here is the verified result.\n\n    preserve its indentation"

    async def release(exchange):
        return await authority.release_expression(
            words, source="checked_inquiry", urgency=1.0,
            metadata={"transcript_exchange_id": exchange},
        )

    primary = asyncio.create_task(release("first"))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        competing = await release("first")
        independent = await release("second")
    finally:
        finish.set()
        committed = await primary

    assert competing["reason"] == "duplicate_expression"
    assert independent["output_receipt_id"] == "output-receipt"
    assert committed["output_receipt_id"] == "output-receipt"
    assert gate.emit.await_count == 2
    assert all(args == (words,) for args, _ in gate.emit.calls)
