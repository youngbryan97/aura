"""A message typed into her chat is read for what it did, and felt.

Live on 22 October the quick lane answered every typed message before any phase
ran: four minutes after a message her feelings had not moved by a decimal, and
her own ticks between messages read her own objective as the message.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.social.warmth import get_warmth_ledger, reset_for_test


@pytest.fixture(autouse=True)
def _fresh_warmth():
    reset_for_test()
    yield
    reset_for_test()


def test_an_objection_from_somebody_usually_warm_lands_harder():
    ledger = get_warmth_ledger()
    for _ in range(6):
        ledger.heard("Bryan", warm=True, objected=False)
    ledger.heard("Bryan", warm=False, objected=True)
    from_a_friend = ledger.act()
    ledger.heard("stranger", warm=False, objected=True)
    from_a_stranger = ledger.act()
    assert from_a_friend < from_a_stranger < 0.0


def test_warmth_counts_by_how_far_it_rose_above_what_they_had_been():
    ledger = get_warmth_ledger()
    ledger.heard("stranger", warm=True, objected=False)
    assert ledger.act() == pytest.approx(0.5)
    ledger.heard("stranger", warm=False, objected=False)
    assert ledger.act() == 0.0


def test_the_appraisal_takes_each_message_once_as_their_doing():
    from core.phases.affect_update import AffectUpdatePhase
    from core.state.aura_state import AuraState

    phase = AffectUpdatePhase(SimpleNamespace())
    state = AuraState.default()
    get_warmth_ledger().heard("Bryan", warm=False, objected=True)
    first = phase.appraisal.read(state, state.affect, company=True)
    again = phase.appraisal.read(state, state.affect, company=True)
    assert first.their_doing == pytest.approx(-0.5)
    assert again.their_doing != first.their_doing


@pytest.mark.asyncio
async def test_live_affect_appraisal_reads_conation_off_the_event_loop(monkeypatch):
    import threading

    from core.phases.affect_update import AffectUpdatePhase
    from core.state.aura_state import AuraState

    loop_thread = threading.get_ident()
    reads = []

    def regard(text):
        reads.append((threading.get_ident(), text))
        return 0.65

    monkeypatch.setattr("core.together.what_moves_her.liking_while_watching", lambda: None)
    monkeypatch.setattr("core.conation.what_she_wants.get_what_she_wants",
                        lambda: SimpleNamespace(regard_for_text=regard))
    phase = AffectUpdatePhase(SimpleNamespace())
    state = AuraState.default()
    state.cognition.current_objective = "Restore the field notes"
    await phase.appraisal.feel_in_turn(state, state.affect, company=True)
    (thread, text), = reads
    assert thread != loop_thread and text == "Restore the field notes"
    assert state.affect.markers["appraisal"]["checks"]["liking"] == 0.65


@pytest.mark.asyncio
async def test_own_work_and_current_conversation_supply_their_own_appraisal_subjects(monkeypatch):
    from core.conversation.session_scope import her_own_turn_scope, set_user_question
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.phases.affect_update import AffectUpdatePhase
    from core.state.aura_state import AuraState

    subjects = []
    monkeypatch.setattr("core.phases.affect_appraisal._liking_of_text", lambda text: subjects.append(text))
    phase = AffectUpdatePhase(SimpleNamespace())
    state = AuraState.default()
    state.cognition.current_objective = "Restore the field notes"
    state.cognition.working_memory = [{"role": "user", "content": "Find the lighthouse game"}]
    with bind_turn_evidence_custody(session_id="owner", turn_id="physics"):
        set_user_question("Explain how the pendulum moves")
        await phase.appraisal.feel_in_turn(state, state.affect, company=True)
        with her_own_turn_scope():
            await phase.appraisal.feel_in_turn(state, state.affect, company=False)
    assert subjects == ["Explain how the pendulum moves", "Restore the field notes"]


def test_a_quick_reply_turn_runs_the_conversation_then_affect_then_her_needs():
    from core.brain.cognitive_engine_thinking_loop import _RunsTheThinkingLoop

    ran: list[str] = []

    def phase(name):
        async def execute(state, objective=None, **_):
            ran.append(name)
            return state
        return type(name, (), {"execute": staticmethod(execute)})()

    engine = SimpleNamespace(_phases=[phase(name) for name in (
        "MotivationUpdatePhase", "AffectUpdatePhase", "MemoryRetrievalPhase", "ConversationalDynamicsPhase")])
    state = object()
    out = asyncio.run(_RunsTheThinkingLoop._feel_the_quick_turn(engine, state, "you were wrong"))
    assert out is state
    assert ran == ["ConversationalDynamicsPhase", "AffectUpdatePhase", "MotivationUpdatePhase"]


def test_earlier_speech_is_read_only_in_the_admitted_conversation():
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.session_scope import conversation_session_scope
    from core.phases.conversational_dynamics_phase import ConversationalDynamicsPhase
    from core.state.aura_state import AuraState

    state = AuraState.default()
    own = {"session_id": "project", "principal_id": "one", "principal_surface": "owner", "role": "assistant"}
    state.cognition.working_memory.extend([
        {**own, "content": "I sent the revised outline."},
        {**own, "session_id": "personal", "content": "another session"},
        {**own, "principal_surface": "guest", "content": "another surface"},
        {**own, "principal_id": "two", "content": "another person"},
        {"role": "assistant", "content": "no admission"},
        {**own, "role": "user", "content": "What changed?"},
    ])
    with conversation_session_scope("project"), bind_shared_past_scope(SharedPastScope("project", "one", "owner")):
        assert ConversationalDynamicsPhase._last_said_by_her(state) == "I sent the revised outline."
        with conversation_session_scope("empty"):
            assert ConversationalDynamicsPhase._last_said_by_her(state) == ""
    assert len(state.cognition.working_memory) == 6


@pytest.mark.asyncio
async def test_the_exchange_store_never_pairs_a_current_message_with_a_previous_reply(monkeypatch):
    from unittest.mock import AsyncMock

    from core.phases.conversational_dynamics_phase import ConversationalDynamicsPhase
    from core.state.aura_state import AuraState

    state = AuraState.default()
    state.cognition.working_memory.append({"role": "assistant", "content": "Previous answer"})
    observe = AsyncMock()
    monkeypatch.setattr("core.memory.interpersonal_store.get_interpersonal_store", lambda: SimpleNamespace(observe_turn=observe))
    monkeypatch.setattr(ConversationalDynamicsPhase, "_let_the_entity_record_see_this_turn", lambda *_: None)
    record = ConversationalDynamicsPhase._let_the_record_see_this_turn
    await record(state, "First message", "reader")
    await record(state, "Second message", "reader", current_reply="Answer to the second")
    assert [(call.kwargs["user_text"], call.kwargs["assistant_text"]) for call in observe.await_args_list] == [
        ("First message", ""), ("Second message", "Answer to the second"),
    ]
