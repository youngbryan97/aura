from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from core.cognition.knowledge_enrichment import KnowledgeEnricher
from core.runtime import runtime_settings


@pytest.fixture(autouse=True)
def _isolated_runtime_settings(tmp_path, monkeypatch):
    path = tmp_path / "runtime.json"
    monkeypatch.setenv("AURA_SETTINGS_PATH", str(path))
    runtime_settings.clear_runtime_settings_cache()
    yield path
    runtime_settings.clear_runtime_settings_cache()


def _write_settings(path, values):
    path.write_text(json.dumps(values), encoding="utf-8")
    runtime_settings.clear_runtime_settings_cache()


class _Beliefs:
    def __init__(self, fail_first=False):
        self.claims = []
        self.fail_first = fail_first

    async def process_new_claim(self, claim, domain, source, confidence=0.5):
        if self.fail_first and not self.claims and not getattr(self, "failed", False):
            self.failed = True
            raise OSError("temporary belief store failure")
        self.claims.append((claim, domain, source))
        return {"ok": True}


def _reader(monkeypatch, tellings):
    """What her readers would say the person told, and the lines they were asked to read."""
    from core.cognition import what_a_person_tells as telling

    read = []

    def tells(turn, *, by):
        read.append(turn)
        return [telling.Telling(said, by, kind) for said, kind in tellings]

    monkeypatch.setattr(telling, "what_a_person_tells", tells)
    return read


def _messages():
    return [
        {"role": "user", "content": "I prefer detailed release evidence."},
        {"role": "assistant", "content": "I will retain exact verification receipts."},
    ]


@pytest.mark.asyncio
async def test_enrichment_setting_blocks_reading_and_storage(_isolated_runtime_settings, monkeypatch):
    _write_settings(
        _isolated_runtime_settings,
        {"learning.auto_enrichment_enabled": False},
    )
    read = _reader(monkeypatch, [("I prefer detailed release evidence.", "likes")])
    beliefs = _Beliefs()
    enricher = KnowledgeEnricher(belief_engine=beliefs)

    result = await enricher.enrich_from_conversation(_messages(), force=True)

    assert result == {"facts": 0, "entities": 0, "preferences": 0, "beliefs": 0}
    assert read == [] and beliefs.claims == []
    assert enricher.get_stats()["last_outcome"] == "disabled_by_runtime_setting"


@pytest.mark.asyncio
async def test_only_what_the_person_said_last_is_read_and_a_claim_is_no_belief(monkeypatch):
    from core.cognition.what_a_person_tells import CLAIM, LIKES, SELF

    read = _reader(monkeypatch, [("I'm a nurse.", SELF), ("I prefer detailed release evidence.", LIKES),
                                 ("The library opens at nine.", CLAIM)])
    beliefs = _Beliefs()
    enricher = KnowledgeEnricher(belief_engine=beliefs)

    result = await enricher.enrich_from_conversation(_messages(), force=True)

    assert read == ["I prefer detailed release evidence."]
    assert [c[0] for c in beliefs.claims] == ["the person said: I'm a nurse.",
                                              "the person said: I prefer detailed release evidence."]
    assert result == {"facts": 0, "entities": 0, "preferences": 1, "beliefs": 2}
    # The same message read on the next turn is not a second confirmation.
    again = await enricher.enrich_from_conversation(_messages(), force=True)
    assert again["beliefs"] == 0 and len(beliefs.claims) == 2


@pytest.mark.asyncio
async def test_invalid_message_container_is_rejected_before_reading(monkeypatch):
    read = _reader(monkeypatch, [("I prefer tea.", "likes")])
    enricher = KnowledgeEnricher(belief_engine=_Beliefs())

    result = await enricher.enrich_from_conversation(None, force=True)

    assert result == {"facts": 0, "entities": 0, "preferences": 0, "beliefs": 0}
    assert read == []
    assert enricher.get_stats()["last_outcome"] == "invalid_messages_container"
    assert enricher.get_stats()["last_attempt"] == 0.0


@pytest.mark.asyncio
async def test_non_mapping_metadata_does_not_break_enrichment(monkeypatch):
    from core.cognition.what_a_person_tells import SELF

    _reader(monkeypatch, [("A sufficiently detailed message.", SELF)])
    enricher = KnowledgeEnricher(belief_engine=_Beliefs())
    messages = [
        {"role": "user", "content": "A sufficiently detailed message.", "metadata": []},
        {"role": "assistant", "content": "A grounded response.", "metadata": "bad"},
    ]

    result = await enricher.enrich_from_conversation(messages, force=True)

    assert result["beliefs"] == 1
    assert enricher.get_stats()["last_outcome"] == "completed"


@pytest.mark.asyncio
async def test_enrichment_continues_after_independent_storage_failure(monkeypatch):
    from core.cognition.what_a_person_tells import LIKES, SELF

    _reader(monkeypatch, [("I'm a nurse.", SELF), ("I prefer tea.", LIKES)])
    beliefs = _Beliefs(fail_first=True)
    degradations = []
    monkeypatch.setattr(
        "core.cognition.knowledge_enrichment.record_degradation",
        lambda *args, **kwargs: degradations.append((args, kwargs)),
    )
    enricher = KnowledgeEnricher(belief_engine=beliefs)

    result = await enricher.enrich_from_conversation(_messages(), force=True)

    assert result["beliefs"] == 1
    assert [c[0] for c in beliefs.claims] == ["the person said: I prefer tea."]
    assert enricher.get_stats()["last_outcome"] == "completed_with_storage_errors"
    assert len(degradations) == 1
    assert degradations[0][0][0] == "knowledge_enrichment.storage"
    assert degradations[0][1]["extra"]["error_count"] == 1


@pytest.mark.asyncio
async def test_conversation_reflection_setting_blocks_generation(
    _isolated_runtime_settings,
):
    from core.conversation_reflection import ConversationReflector

    _write_settings(
        _isolated_runtime_settings,
        {"learning.reflection_enabled": False},
    )

    class _ReflectionBrain:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            return SimpleNamespace(content="A durable reflection with enough text.")

    brain = _ReflectionBrain()
    reflector = ConversationReflector()
    result = await reflector.maybe_reflect(
        [*_messages(), *_messages()],
        brain,
    )

    assert result is None
    assert brain.calls == 0
    assert list(reflector.reflections) == []


@pytest.mark.asyncio
async def test_setting_changed_during_reflection_prevents_persistence(monkeypatch):
    from core import conversation_reflection

    checks = iter((True, False))
    monkeypatch.setattr(
        conversation_reflection,
        "_reflection_learning_enabled",
        lambda: next(checks),
    )

    class _ReflectionBrain:
        async def think(self, *_args, **_kwargs):
            return SimpleNamespace(content="A durable reflection with enough text.")

    reflector = conversation_reflection.ConversationReflector()
    result = await reflector.maybe_reflect(
        [*_messages(), *_messages()],
        _ReflectionBrain(),
    )

    assert result is None
    assert list(reflector.reflections) == []


@pytest.mark.asyncio
async def test_pattern_reflector_honors_reflection_learning_setting(
    _isolated_runtime_settings,
):
    from core.conversation.conversation_reflector import ConversationReflector

    _write_settings(
        _isolated_runtime_settings,
        {"learning.reflection_enabled": False},
    )
    opened = []
    reflector = ConversationReflector()
    reflector._inquiry_engine = SimpleNamespace(
        open_question=lambda **payload: opened.append(payload)
    )

    await reflector.reflect_on_history(
        [{"role": "user", "content": "What remains unaddressed?"}]
    )

    assert opened == []
    assert reflector._last_reflection == 0.0


@pytest.mark.asyncio
async def test_learning_phase_does_not_schedule_disabled_enrichment(
    _isolated_runtime_settings,
    monkeypatch,
):
    from core.phases.learning_phase import LearningPhase
    from core.state.aura_state import AuraState

    _write_settings(
        _isolated_runtime_settings,
        {"learning.auto_enrichment_enabled": False},
    )
    monkeypatch.setattr(
        "core.cognition.knowledge_enrichment.get_enricher",
        lambda **_kwargs: pytest.fail("disabled enrichment owner was resolved"),
    )
    state = AuraState.default()
    state.cognition.last_response = "Checksums reveal accidental data changes."
    state.cognition.working_memory.extend(_messages())
    phase = LearningPhase(SimpleNamespace())

    await phase._wire_conversation_learning(
        state,
        "Why do checksums matter?",
    )

    assert state.response_modifiers["knowledge_enrichment"] == {
        "status": "disabled_by_runtime_setting",
        "setting": "learning.auto_enrichment_enabled",
    }
