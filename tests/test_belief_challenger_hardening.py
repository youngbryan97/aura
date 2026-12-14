from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.epistemics.belief_challenger import BeliefChallenger


@pytest.mark.asyncio
async def test_start_is_idempotent_when_event_bus_registration_fails(monkeypatch):
    class BrokenBus:
        async def publish(self, event: str, payload: dict):
            self.last_event = event
            self.last_payload = payload
            if event:
                raise RuntimeError("event bus offline")

    def _service_get(name, default=None):
        services = {
            "epistemic_tracker": object(),
            "inquiry_engine": object(),
        }
        return services.get(name, default)

    monkeypatch.setattr("core.container.ServiceContainer.get", _service_get)
    monkeypatch.setattr("core.event_bus.get_event_bus", lambda: BrokenBus())

    challenger = BeliefChallenger()
    first = await challenger.start()
    first_task = challenger._challenge_task
    second = await challenger.start()

    assert first["ok"] is True
    assert first["event_registered"] is False
    assert second["already_running"] is True
    assert challenger._challenge_task is first_task
    assert getattr(first_task, "_aura_supervised", False) is True
    assert challenger.get_status()["healthy"] is True

    await challenger.stop()
    assert challenger.running is False
    assert challenger.get_status()["healthy"] is False


@pytest.fixture
def retained_inquiry(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine
    from core.epistemics.what_she_has_verified import VerifiedFacts

    monkeypatch.setattr(inquiry_engine, "_default_db_path", lambda: tmp_path / "inquiries.json")
    facts = VerifiedFacts(tmp_path / "facts.json")
    monkeypatch.setattr("core.epistemics.what_she_has_verified.her_verified_facts", lambda: facts)
    return inquiry_engine.InquiryEngine()


@pytest.mark.asyncio
async def test_review_refutes_a_claim_and_leaves_the_unmeasured_claim_open(retained_inquiry):
    from core.epistemics.inquiry_engine import InquiryEngine

    challenger = BeliefChallenger()
    challenger._inquiry = retained_inquiry

    result = await challenger.challenge_pair("17 * 23 + 4 = 396", "This enclosure is airtight.")

    assert result["ok"] and not result["checked"]
    computed, waiting = result["reviews"]
    assert computed["state"] == "checked" and computed["evidence"]["claim_value"] == "refuted"
    assert "395" in computed["evidence"]["answer"]
    assert waiting["state"] == "open"
    assert "evidence" not in waiting

    challenger._inquiry = InquiryEngine()
    assert (await challenger.challenge_pair("17 * 23 + 4 = 396", "This enclosure is airtight.")) == result
    assert challenger._inquiry.get_active_question().question == "This enclosure is airtight."


@pytest.mark.asyncio
async def test_review_preserves_current_inquiries_at_capacity(retained_inquiry):
    challenger = BeliefChallenger()
    challenger._inquiry = retained_inquiry
    for number in range(retained_inquiry.MAX_ACTIVE):
        await retained_inquiry.open_question_async(f"How was specimen {number} stored?", "observations")
    before = tuple(retained_inquiry._questions)

    result = await challenger.challenge_pair("The sample is pure.", "7 + 5 = 12")

    assert not result["ok"]
    unavailable, computed = result["reviews"]
    assert unavailable["state"] == "unavailable"
    assert computed["state"] == "checked" and computed["evidence"]["claim_value"] == "holds"
    assert tuple(retained_inquiry._questions) == before


@pytest.mark.asyncio
async def test_failed_journal_write_cannot_report_a_checked_review(monkeypatch, retained_inquiry):
    challenger = BeliefChallenger()
    challenger._inquiry = retained_inquiry
    save = retained_inquiry._save

    def unavailable(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(retained_inquiry, "_save", unavailable)
    result = await challenger.challenge_pair("2 + 2 = 5", "3 + 3 = 6")
    assert not result["ok"] and not result["checked"]
    assert all(item["state"] == "unavailable" for item in result["reviews"])

    monkeypatch.setattr(retained_inquiry, "_save", save)
    recovered = await challenger.challenge_pair("2 + 2 = 5", "3 + 3 = 6")
    assert recovered["ok"] and recovered["checked"]
    assert len(retained_inquiry._settled) == 2


@pytest.mark.asyncio
async def test_background_review_rotates_among_claims_even_after_cooldown(monkeypatch, retained_inquiry):
    challenger = BeliefChallenger()
    challenger._inquiry = retained_inquiry
    claims = ["1 + 1 = 2", "2 + 1 = 3", "3 + 1 = 4"]
    profile = SimpleNamespace(strong_nodes=[SimpleNamespace(concept=claim) for claim in claims])
    challenger._epistemic = SimpleNamespace(get_profile=lambda: profile)
    ticks = iter([2.0, 1.0 * challenger._CHALLENGE_COOLDOWN + 3, 2.0 * challenger._CHALLENGE_COOLDOWN + 4])
    monkeypatch.setattr("core.epistemics.belief_challenger.time", SimpleNamespace(monotonic=lambda: next(ticks)))

    reviewed = [(await challenger.review_next_claim())["review"]["claim"] for _ in claims]

    assert reviewed == claims
