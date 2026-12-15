"""A live social reading needs attributable evidence for the exact turn."""

from types import SimpleNamespace

import pytest

from core.cognition import semantic_runtime
from core.cognition.concept_handle import ConceptRegistry
from core.cognition.semantic_development import SemanticDevelopment
from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.session_scope import (
    conversation_session_var,
    conversation_turn_var,
    user_question_var,
)
from core.language.contextual_usage import MeaningFeedback, UsageEvent, UsageRelation
from core.phases.response_generation_unitary import UnitaryResponsePhase
from core.phases.social_context_phase import SocialContextPhase

HEADING = "## PRAGMATIC EVIDENCE"
MESSAGE = "The greenhouse vent is open."


@pytest.fixture
def turn(monkeypatch, tmp_path):
    session, identity = "greenhouse", "turn-1"
    store = SemanticDevelopment(registry=ConceptRegistry(), state_path=tmp_path / "semantic.json")
    monkeypatch.setattr(semantic_runtime, "_SERVICE", store)
    scope_token = conversation_session_var.set(session)
    turn_token = conversation_turn_var.set(identity)
    try:
        with bind_shared_past_scope(SharedPastScope(session, "owner-1", "owner")):
            source, context = semantic_runtime._chat_usage_identity(session, identity)
            yield SimpleNamespace(store=store, source=source, context=context, session=session)
    finally:
        conversation_turn_var.reset(turn_token)
        conversation_session_var.reset(scope_token)


def _render(modifiers):
    state = SimpleNamespace(cognition=SimpleNamespace(modifiers=modifiers))
    return UnitaryResponsePhase._pragmatic_reading(state)


async def _read(message, modifiers=None):
    if modifiers is None:
        modifiers = {}
    await SocialContextPhase()._read_pragmatic_evidence(modifiers, message)
    return modifiers


def _usage(turn, message=MESSAGE, *, relation=True):
    return UsageEvent.from_text(
        turn.source, turn.context, message, observed_at=10,
        relations=(UsageRelation("vent", "state", "open", "inspection-1", "claim", turn.source, 10, exclusive=True),)
        if relation else (),
    )


@pytest.mark.asyncio
async def test_punctuation_and_assurance_cannot_become_evidence_of_intent(turn):
    message = "Honestly!!! Explain what you would do if the greenhouse vent closed."
    turn.store.observe_usage(_usage(turn, message, relation=False))
    stale = {"communicative_stance": "deceptive", "flagged_false_claim": "old"}
    assert await _read(message, stale) == {}
    assert _render(stale) == ""


@pytest.mark.asyncio
async def test_scoped_disagreement_reaches_the_voice_without_a_stance_label(turn):
    turn.store.observe_usage(_usage(turn))
    turn.store.observe_usage(UsageEvent.from_text(
        "sensor", turn.context, "Vent observation", observed_at=11,
        relations=(UsageRelation("vent", "state", "closed", "inspection-1", "observation", "sensor", 11,
                                 exclusive=True),),
    ))
    modifiers = await _read(MESSAGE)
    evidence = modifiers["pragmatic_evidence"]
    assert evidence["incongruent"] == 1 and evidence["serving_authority"] is False
    (binding,) = evidence["scoped_evidence"]
    assert binding["proposition"] == {"subject": "vent", "predicate": "state", "value": "open", "scope": "inspection-1"}
    assert binding["status"] == "observed_false"
    assert binding["observations"] == (("sensor", False, 11, "closed"),)
    assert binding["claims"] == ((turn.source, True, 10),)
    assert "flagged_false_claim" not in modifiers
    rendered = _render(modifiers)
    assert rendered.startswith(HEADING)
    assert "in the same scope disagree" in rendered
    assert '"value": "closed"' in rendered and '"scope": "inspection-1"' in rendered
    assert '"source": "sensor"' in rendered and '"status": "observed_false"' in rendered
    assert "deception" not in rendered


@pytest.mark.asyncio
async def test_prompt_context_keeps_the_original_utterance_as_evidence_subject(turn):
    turn.store.observe_usage(_usage(turn))
    turn.store.observe_meaning_feedback(
        MeaningFeedback("clarification", turn.source, "open", "vent", "user_correction", observed_at=12, mode="joke"),
    )
    augmented = "A retained measurement goes beside this turn.\n\n" + MESSAGE
    assert await _read(augmented) == {}
    token = user_question_var.set(MESSAGE)
    try:
        assert "joke" in _render(await _read(augmented))
    finally:
        user_question_var.reset(token)


@pytest.mark.asyncio
async def test_unrelated_observations_do_not_affect_the_chat_turn(turn):
    turn.store.observe_usage(_usage(turn))
    for context, scope in ((turn.context, "inspection-2"), ("different conversation", "inspection-1")):
        turn.store.observe_usage(UsageEvent.from_text(
            context + scope, context, "Vent observation", observed_at=12,
            relations=(UsageRelation("vent", "state", "closed", scope, "observation", context + scope, 12,
                                     exclusive=True),),
        ))
    assert await _read(MESSAGE) == {}


@pytest.mark.asyncio
async def test_conflicting_independent_observations_stay_disputed(turn):
    turn.store.observe_usage(_usage(turn))
    for source, polarity in (("sensor", True), ("inspection", False)):
        turn.store.observe_usage(UsageEvent.from_text(
            source, turn.context, "Vent observation", observed_at=11,
            relations=(UsageRelation("vent", "state", "open", "inspection-1", "observation", source, 11,
                                     polarity=polarity),),
        ))
    evidence = (await _read(MESSAGE))["pragmatic_evidence"]
    (binding,) = evidence["scoped_evidence"]
    assert binding["status"] == "disputed"
    assert evidence["serving_authority"] is False


@pytest.mark.asyncio
async def test_only_attributed_interpretation_is_read_and_cannot_follow_a_different_turn(turn):
    from core.brain.what_she_is_given import _READINGS, readings_in

    turn.store.observe_usage(_usage(turn))
    turn.store.observe_meaning_feedback(
        MeaningFeedback("clarification", turn.source, "open", "vent", "user_correction", observed_at=12, mode="joke"),
    )
    modifiers = await _read(MESSAGE)
    reported = _render(modifiers)
    assert "The speaker supplied an interpretation of this utterance: joke" in reported
    assert readings_in("Narrative anchor: nothing\n" + reported, _READINGS) == [reported]
    assert await _read(MESSAGE + " A different utterance.") == {}
    token = conversation_turn_var.set("other")
    try:
        assert _render(modifiers) == ""
    finally:
        conversation_turn_var.reset(token)


@pytest.mark.asyncio
async def test_a_refuted_interpretation_does_not_become_a_live_reading(turn):
    turn.store.observe_usage(_usage(turn))
    for name, stance, at in (("first", "supports", 11), ("later", "refutes", 12)):
        turn.store.observe_meaning_feedback(
            MeaningFeedback(name, turn.source, "open", "vent", "user_correction", observed_at=at,
                            mode="joke", stance=stance),
        )
    assert await _read(MESSAGE) == {}


@pytest.mark.asyncio
async def test_retained_evidence_cannot_cross_principal_or_surface_even_if_turn_ids_match(turn):
    turn.store.observe_usage(_usage(turn))
    turn.store.observe_meaning_feedback(
        MeaningFeedback("clarification", turn.source, "open", "vent", "user_correction", observed_at=12, mode="joke"),
    )
    original = await _read(MESSAGE)
    assert _render(original)
    for scope in (SharedPastScope(turn.session, "owner-2", "owner"),
                  SharedPastScope(turn.session, "owner-1", "web"),
                  SharedPastScope("other", "owner-1", "owner")):
        with bind_shared_past_scope(scope):
            assert await _read(MESSAGE) == {}
            assert _render(original) == ""
    assert await _read(MESSAGE)
