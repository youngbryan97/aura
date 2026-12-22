import asyncio
import builtins
from pathlib import Path
from types import SimpleNamespace

from core.container import ServiceContainer
from core.phases.conversational_dynamics_phase import ConversationalDynamicsPhase
from core.runtime.errors import get_degradation_tracker
from core.state.aura_state import AuraState
from tools.audit_degradation import analyze_file


def _dynamics(**overrides):
    base = {
        "current_topic": "launch_readiness",
        "partner_frame": "focused",
        "partner_intensity": 0.8,
        "floor_state": "user_floor",
        "humor_frame_active": False,
        "humor_type": "",
        "escalation_invited": False,
        "last_speech_act": "directive",
        "illocutionary_intent": "request",
        "conditional_relevance_open": False,
        "register": "technical",
        "in_group_active": False,
        "accommodation_cues": [],
        "hedge_level": 0,
        "challenge_is_face_threat": False,
        "open_threads": [],
        "association_chain": [],
        "topic_anchors": [],
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class FakeDynamicsEngine:
    def __init__(self, dynamics=None, update_error: BaseException | None = None):
        self._dynamics = dynamics or _dynamics()
        self._update_error = update_error
        self.calls = []

    def update(self, *, message, role, working_memory):
        self.calls.append((message, role, list(working_memory or [])))
        if self._update_error:
            raise self._update_error
        return self._dynamics

    def get_prompt_injection(self):
        return "CONVERSATIONAL DYNAMICS BLOCK"


def test_conversational_dynamics_degradation_audit_is_clean():
    assert analyze_file(Path("core/phases/conversational_dynamics_phase.py")) == []


def test_phase_returns_original_state_when_core_engine_update_fails():
    tracker = get_degradation_tracker()
    tracker.reset()
    phase = ConversationalDynamicsPhase(kernel=None)
    phase._engine = FakeDynamicsEngine(update_error=RuntimeError("engine update failed"))
    state = AuraState()

    result = asyncio.run(phase.execute(state, "hello", origin="user"))

    assert result is state
    recent = tracker.recent(subsystem="conversational_dynamics_phase", limit=1)
    assert recent
    assert recent[0].severity == "error"
    assert recent[0].action == "returned original state after conversational dynamics phase failed"


def test_phase_preserves_core_dynamics_when_optional_context_modules_fail(monkeypatch):
    tracker = get_degradation_tracker()
    tracker.reset()
    phase = ConversationalDynamicsPhase(kernel=None)
    phase._engine = FakeDynamicsEngine()
    state = AuraState()
    state.cognition.working_memory = [{"role": "assistant", "content": "Earlier answer."}]

    blocked_imports = {
        "core.consciousness.agency_comparator",
        "core.consciousness.hot_engine",
        "core.consciousness.intersubjectivity",
        "core.consciousness.multiple_drafts",
        "core.consciousness.narrative_gravity",
    }
    real_import = builtins.__import__

    def controlled_import(name, *args, **kwargs):
        if name in blocked_imports:
            raise ImportError(f"blocked optional module: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", controlled_import)
    monkeypatch.setattr(
        ServiceContainer,
        "get",
        classmethod(lambda cls, name, default=None: None),
    )

    result = asyncio.run(phase.execute(state, "ship it carefully", origin="user"))

    assert result is not state
    assert result.response_modifiers["conversational_dynamics"] == "CONVERSATIONAL DYNAMICS BLOCK"
    dynamics_state = result.response_modifiers["conv_dynamics_state"]
    assert dynamics_state["partner_frame"] == "focused"
    assert result.cognition.discourse_topic == "launch_readiness"
    assert result.cognition.conversation_energy == 0.8
    assert result.cognition.user_emotional_trend == ""
    recent_actions = {
        event.action
        for event in tracker.recent(subsystem="conversational_dynamics_phase", limit=10)
    }
    assert "continued without multiple-drafts context for this turn" in recent_actions
    assert "continued without higher-order thought context for this turn" in recent_actions
    assert "continued without intersubjectivity context for this turn" in recent_actions


def test_humor_phase_updates_observed_banter_without_emitting_style_guidance(monkeypatch):
    phase = ConversationalDynamicsPhase(kernel=None)
    phase._engine = FakeDynamicsEngine()
    state = AuraState()
    state.cognition.current_partner = "bryan"
    operations = []

    class Humor:
        def __init__(self):
            self.updated_for = ""
            self.guidance_for = ""
            self.banter_for = ""

        def update_banter_state(self, _objective, _dynamics, *, user_id):
            self.updated_for = user_id

        def get_humor_guidance(self, user_id):
            self.guidance_for = user_id
            return "calibrated humor"

        def get_banter_directive(self, user_id):
            self.banter_for = user_id
            return "land the bit"

    humor = Humor()

    def allows(user_id, kind, operation):
        assert user_id == "bryan"
        if kind == "style_preference":
            operations.append(operation)
            return operation in {"recall", "prompt"}
        return False

    monkeypatch.setattr(
        "core.phases.conversational_dynamics_phase.relational_memory_allows",
        allows,
    )
    monkeypatch.setattr(
        ServiceContainer,
        "get",
        classmethod(
            lambda cls, name, default=None: humor if name == "humor_engine" else default
        ),
    )

    result = asyncio.run(phase.execute(state, "continue", origin="user"))

    assert operations == ["recall"]
    assert humor.updated_for == "bryan"
    assert not humor.guidance_for
    assert not humor.banter_for
    assert "humor_guidance" not in result.response_modifiers


def test_social_evidence_is_read_off_the_loop_before_the_turn_consumes_it(monkeypatch):
    import threading

    phase = ConversationalDynamicsPhase(kernel=None)
    phase._engine = FakeDynamicsEngine()
    state = AuraState()
    state.cognition.current_partner = "person"
    calls = []

    def record(_state, _partner):
        assert threading.current_thread() is not threading.main_thread()
        calls.append("recorded")

    def read(derived, _message):
        assert threading.current_thread() is not threading.main_thread()
        calls.append("read")
        derived.world.known_entities = {"workshop": {"kind": "place"}}

    def witness(derived):
        assert threading.current_thread() is threading.main_thread()
        assert derived.world.known_entities["workshop"]["kind"] == "place"
        calls.append("consumed")

    monkeypatch.setattr(phase, "_read_register", read)
    monkeypatch.setattr(phase, "_read_witness", witness)
    monkeypatch.setattr(ConversationalDynamicsPhase, "_let_the_entity_record_see_this_turn", staticmethod(record))

    derived = asyncio.run(phase.execute(state, "Read this with me.", origin="user"))
    assert derived is not state and not state.world.known_entities
    assert calls == ["recorded", "read", "consumed"]


def test_the_phase_updates_discourse_without_asking_the_model(monkeypatch):
    from core.brain.discourse_tracker import DiscourseTracker
    from core.conversation.session_scope import conversation_session_scope, conversation_turn_var

    tracker = DiscourseTracker()

    class ForbiddenRouter:
        async def think(self, **kwargs):
            raise AssertionError("discourse must be projected from the turn's reading")

    router = ForbiddenRouter()
    services = {"discourse_tracker": tracker, "llm_router": router}
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: services.get(name, default)))
    phase = ConversationalDynamicsPhase(kernel=None)
    phase._engine = FakeDynamicsEngine()

    state = AuraState()
    state.cognition.current_origin = "user"
    with conversation_session_scope("release-review"):
        for index in range(1, 8):
            token = conversation_turn_var.set(f"release-review-{index}")
            try:
                state = asyncio.run(phase.execute(state, "Continue the release review", origin="user"))
            finally:
                conversation_turn_var.reset(token)
            assert state.cognition.discourse_topic == "launch_readiness"
            assert state.cognition.discourse_depth == index
            assert state.cognition.conversation_energy == 0.8
            assert state.cognition.user_emotional_trend == ""
    assert tracker.get_status()["turn_count"] == 7


def test_dynamics_keeps_rolling_threads_by_conversation_and_principal():
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversational.dynamics import ConversationalDynamicsEngine

    engine = ConversationalDynamicsEngine()
    question = "What is the new budget for the confidential supply contract?"
    original = SharedPastScope("same", "first", "owner")
    with bind_shared_past_scope(original):
        first = engine.update(question, "user", [])
        assert first.open_threads
        earlier_prompt = engine.get_prompt_injection()

    for scope in (
        SharedPastScope("same", "second", "owner"),
        SharedPastScope("another", "first", "owner"),
        SharedPastScope("same", "first", "guest"),
    ):
        with bind_shared_past_scope(scope):
            assert engine.get_current_state().open_threads == []
            engine.update("Hello.", "user", [])
            assert "confidential supply contract" not in engine.get_prompt_injection()
            assert not engine.get_current_state().open_threads

    with bind_shared_past_scope(original):
        assert engine.get_current_state() is first
        assert engine.get_prompt_injection() == earlier_prompt
        engine.update("Here is the answer.", "assistant", [])
        assert not engine.get_current_state().open_threads
    assert not engine.get_current_state().open_threads


def test_dynamics_limits_rolling_records_to_recent_conversations():
    from core.conversation.session_scope import conversation_session_scope
    from core.conversational.dynamics import ConversationalDynamicsEngine

    engine = ConversationalDynamicsEngine()
    for number in range(130):
        with conversation_session_scope(str(number)):
            engine.get_current_state()
    assert len(engine._conversations) == 128
    with conversation_session_scope("0"):
        assert not engine.get_current_state().open_threads
    assert len(engine._conversations) == 128
