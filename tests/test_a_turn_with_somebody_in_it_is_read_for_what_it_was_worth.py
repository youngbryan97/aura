"""A turn somebody was waiting on is read for what it was worth, like any other.

The learning phase is skipped on user-facing ticks, and the reading of a
turn's worth lived inside it, so no turn she spent with a person was read.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

from core.affect import what_it_was_worth
from core.conation import what_she_wants
from core.conation.engine import ConationEngine
from core.kernel import aura_kernel_lifecycle
from core.phases.learning_phase import LearningPhase, read_what_the_turn_was_worth
from core.runtime.pipeline_blueprint import BACKGROUND_ONLY_PHASES


def _state(valence: float, turn: int):
    """A turn with somebody in it, in which the two of them dwell on anemones."""
    return SimpleNamespace(
        affect=SimpleNamespace(
            valence=valence,
            arousal=0.5,
            emotions={},
            markers={"feelings_about": {"present": ["person:ines", "topic:times"]}},
        ),
        motivation=SimpleNamespace(budgets={}, forces={}),
        cognition=SimpleNamespace(
            active_goals=[],
            working_memory=[
                {"role": "user", "content": f"Visit {turn}: the anemone closed again. Does an anemone tire?"},
                {"role": "assistant", "content": "An anemone does not tire the way we do; the anemone resets."},
            ],
            last_response="",
        ),
        response_modifiers={},
    )


def test_reading_a_turn_puts_its_worth_on_the_state_and_its_things_on_her_record(tmp_path):
    what_it_was_worth.reset_for_test()
    record = what_she_wants.reset_for_test(tmp_path / "wants.json", engine=ConationEngine())
    record.talk.remember_talk(
        [("What do you think of the plan, and has the time come?", "I think the plan is fine, and the time has come.")] * 60
    )
    from tests.fixtures.things_her_library_names import NamesThese

    # What her library names of the turn: the anemone (core/conation/what_an_exchange_is_about.py).
    record.about = NamesThese("anemone")
    try:
        for turn, valence in enumerate([0.1, 0.4, -0.2, 0.5, -0.3, 0.6, 0.2, 0.7]):
            state = _state(valence, turn)
            asyncio.run(read_what_the_turn_was_worth(state))
            assert "worth" in state.response_modifiers, turn
        assert state.response_modifiers["worth"]["measured"] is True
        thing = record.thing("topic:anemone")
        assert thing is not None and thing.contacts >= 1 and thing.reachable
        assert record.thing("person:ines").contacts == thing.contacts
        assert record.thing("topic:times") is None
    finally:
        what_it_was_worth.reset_for_test()
        what_she_wants.reset_for_test(tmp_path / "after.json", engine=ConationEngine())


def test_bound_reply_does_not_credit_another_open_conversation_or_take_its_pending_action(tmp_path, monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from tests.fixtures.things_her_library_names import NamesThese

    what_it_was_worth.reset_for_test()
    record = what_she_wants.WhatSheWants(tmp_path / "wants.json", engine=ConationEngine())
    record.about = NamesThese("anemone")
    record.talk.remember_talk([("Previous conversation", "Previous reply")])
    unrelated = "game:unrelated"
    record.started("person:somebody else", "conversation")
    record.started(unrelated, "playing")
    record.went(unrelated, "continue")
    monkeypatch.setattr(what_she_wants, "_RECORD", record)
    try:
        for turn, valence in enumerate([0.1, 0.4, -0.2, 0.5, -0.3, 0.6, 0.2, 0.7]):
            scope = SharedPastScope("current", "ines", "owner", exchange_id=f"current-{turn}")
            state = _state(valence, turn)
            state.affect.markers["feelings_about"]["present"].append(unrelated)
            words = tuple(row["content"] for row in state.cognition.working_memory)
            with bind_shared_past_scope(scope):
                asyncio.run(read_what_the_turn_was_worth(state, sent_from="desktop_ui", exchange=words))
        assert record.thing("person:ines").contacts > 0
        assert record.thing("topic:anemone").contacts > 0
        assert record.thing(unrelated).contacts == 0
        assert record.thing("person:somebody else").contacts == 0
        record.met([], 0.5)
        assert record.thing(unrelated).ways["continue"].times == 1
    finally:
        what_it_was_worth.reset_for_test()


def test_foreground_conation_updates_before_disk_and_writes_one_fresh_snapshot(tmp_path, monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.phases import learning_phase
    from core.runtime import atomic_writer, executors
    from tests.fixtures.things_her_library_names import NamesThese

    target = tmp_path / "wants.json"
    record = what_she_wants.WhatSheWants(target, engine=ConationEngine())
    record.about = NamesThese("anemone")
    monkeypatch.setattr(what_she_wants, "_RECORD", record)
    monkeypatch.setattr(learning_phase, "_recall_her_talk", lambda: 0)
    real_submit = executors.submit_blocking_io
    parked = []

    def submit(run, *args, label="", **kwargs):
        if label == "write_behind:wants.json":
            parked.append((run, args))
            return None
        return real_submit(run, *args, label=label, **kwargs)

    monkeypatch.setattr(executors, "submit_blocking_io", submit)
    what_it_was_worth.reset_for_test()
    try:
        for turn, valence in enumerate((0.1, 0.4, -0.2, 0.5)):
            state = _state(valence, turn)
            words = tuple(row["content"] for row in state.cognition.working_memory)
            with bind_shared_past_scope(SharedPastScope("current", "ines", "owner", exchange_id=f"turn-{turn}")):
                asyncio.run(read_what_the_turn_was_worth(state, sent_from="desktop_ui", exchange=words))
        assert state.response_modifiers["worth"]["measured"] is True
        contacts = record.thing("person:ines").contacts
        assert contacts > 0
        assert record.talk.held()["exchanges"] == 4
        assert not target.exists()
        assert len(parked) == 1

        run, args = parked.pop()
        run(*args)
        reopened = what_she_wants.WhatSheWants(target, engine=ConationEngine())
        assert reopened.thing("person:ines").contacts == contacts
        assert reopened.talk.held()["exchanges"] == 4
    finally:
        atomic_writer.flush_writes_behind()
        what_it_was_worth.reset_for_test()


def test_the_phase_reads_the_turn_through_the_same_function():
    assert "read_what_the_turn_was_worth(state)" in inspect.getsource(LearningPhase.execute)


def test_a_tick_somebody_is_waiting_on_reads_the_turn_where_it_skips_the_learning():
    """The phase stays background-only; the reading is called in its place."""
    assert "LearningPhase" in BACKGROUND_ONLY_PHASES
    source = inspect.getsource(aura_kernel_lifecycle)
    skip = source.index("if self._should_skip_priority_phase(phase_name, priority=priority):")
    after = source[skip : source.index("continue", skip)]
    assert 'phase_name == "LearningPhase"' in after
    assert "await read_what_the_turn_was_worth(state)" in after


def test_her_stored_conversations_are_what_a_new_subject_stands_out_against(tmp_path, monkeypatch):
    from core.conversation import persistence
    from core.phases import learning_phase

    ordinary = [
        {"role": role, "session_id": "reference", "cid": f"{index}:{role}", "content": content}
        for index in range(40)
        for role, content in (
            ("user", "What do you think of the plan, and has the time for a second look come?"),
            ("aura", "I think the plan is fine. There has been time, and I would rather say so plainly."),
        )
    ]
    class Stored:
        def get_recent_history(self, limit=100, *, include_work_notices=True, for_recall=False):
            assert for_recall and not include_work_notices
            return ordinary[:limit]

    monkeypatch.setattr(persistence, "get_persistence", lambda: Stored())
    record = what_she_wants.reset_for_test(tmp_path / "wants.json", engine=ConationEngine())
    try:
        assert not record.talk.talked_before()
        assert learning_phase._recall_her_talk() == 40
        assert record.talk.talked_before() and record.thing("topic:plan") is None
        about = record.talk.about(
            "The anemone let go of a small shell. Does an anemone prefer anything?",
            "An anemone holds what smells alive, and that is most of what an anemone goes on.",
        )
        assert about == ["anemone"]
    finally:
        what_she_wants.reset_for_test(tmp_path / "after.json", engine=ConationEngine())


def test_what_was_said_is_the_newest_message_and_her_answer_after_it():
    from core.phases import learning_phase

    learning_phase._HANDED_OVER["exchange"] = None
    state = SimpleNamespace(
        cognition=SimpleNamespace(
            working_memory=[
                {"role": "user", "content": "an older question"},
                {"role": "assistant", "content": "an older answer"},
                {"role": "user", "content": "How does a limpet find its scar?"},
                {"role": "assistant", "content": "By fit. The scar is its own shape."},
                {"role": "tool", "content": "Raw unrelated output"},
                {"role": "thought", "content": "Private notes about the result"},
            ],
            last_response="an older answer",
        )
    )
    assert learning_phase._said_this_turn(state) == [
        "How does a limpet find its scar?",
        "By fit. The scar is its own shape.",
    ]
    assert learning_phase._said_this_turn(state) == []


def test_an_unanswered_exchange_does_not_teach_an_older_reply_and_a_repeat_counts():
    from core.phases import learning_phase

    question = {"role": "user", "content": "What is it made of?", "timestamp": 3}
    state = SimpleNamespace(cognition=SimpleNamespace(
        working_memory=[question, {"role": "system", "content": "Background evidence"}],
        last_response="An answer to a different question.",
    ))
    assert learning_phase._said_this_turn(state) == ["What is it made of?", ""]
    assert learning_phase._said_this_turn(state) == []
    state.cognition.working_memory.append({**question, "timestamp": 4})
    assert learning_phase._said_this_turn(state) == ["What is it made of?", ""]


def test_the_loop_that_serves_chat_reads_the_turn_once_she_has_answered():
    from core.brain import cognitive_engine_thinking_loop

    source = inspect.getsource(cognitive_engine_thinking_loop)
    assert "await read_what_the_turn_was_worth(" in source
    assert "sent_from=" in source and 'get("user_id")' in source


def test_a_turn_somebody_sent_has_that_person_in_it_named_or_not():
    from core.phases.learning_phase import _with_the_person

    about = ["self", "topic:times", "attended:deliberation"]
    assert _with_the_person(about, "bryan", "desktop_ui")[0] == "person:bryan"
    assert _with_the_person(about, "", "desktop_ui")[0] == "person:someone at desktop_ui"
    assert "self" not in _with_the_person(about, "", "desktop_ui")
    assert _with_the_person(about, "", "") == about



def test_reference_learning_pairs_only_the_exchange_that_owns_each_reply(monkeypatch):
    from types import SimpleNamespace

    from core.conversation import persistence
    from core.phases import learning_phase

    stored = [
        ("chat", "one:user", "user", "First question"),
        ("work", "one:user", "user", "Work question"),
        ("chat", "two:user", "user", "Second question"),
        ("chat", "one:aura", "aura", "First answer"),
        ("chat", "two:tool", "tool", "Second question evidence"),
        ("work", "one:aura", "aura", "Work answer"),
        ("chat", "", "aura", "Unsolicited report"),
        ("chat", "two:aura", "aura", "Second answer"),
        ("elsewhere", "three:user", "user", "Orphaned question"),
        ("chat", "three:aura", "aura", "Unrelated reply"),
    ]
    rows = [dict(zip(("session_id", "cid", "role", "content"), row, strict=True)) for row in stored]
    monkeypatch.setattr(
        persistence, "get_persistence", lambda: SimpleNamespace(get_recent_history=lambda **_: rows),
    )
    seen = []
    monkeypatch.setattr(
        what_she_wants, "get_what_she_wants",
        lambda: SimpleNamespace(talk=SimpleNamespace(
            talked_before=lambda: False,
            remember_talk=lambda pairs, **_: seen.extend(pairs) or len(pairs),
        )),
    )

    assert learning_phase._recall_her_talk() == 3
    assert seen == [("First question", "First answer"), ("Work question", "Work answer"),
                    ("Second question", "Second answer")]


def test_racing_first_turns_seed_the_same_reference_once(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from core.conversation import persistence
    from core.phases import learning_phase

    both_reading = Barrier(2, timeout=2)
    rows = [
        {"session_id": "one", "cid": "x:user", "role": "user", "content": "What lives near a kelp forest?"},
        {"session_id": "one", "cid": "x:aura", "role": "aura", "content": "Many animals use kelp forests."},
    ]

    def recent_history(**_kwargs):
        both_reading.wait()
        return rows

    monkeypatch.setattr(persistence, "get_persistence", lambda: SimpleNamespace(get_recent_history=recent_history))
    record = what_she_wants.WhatSheWants(tmp_path / "wants.json", engine=ConationEngine())
    monkeypatch.setattr(what_she_wants, "_RECORD", record)
    with ThreadPoolExecutor(max_workers=2) as workers:
        results = sorted(workers.map(lambda _: learning_phase._recall_her_talk(), range(2)))

    assert results == [0, 1]
    assert record.talk.held()["exchanges"] == 1


def test_delivered_appraisal_uses_the_served_revision_and_survives_outbox_replay(
    tmp_path, monkeypatch, service_container,
):
    from core.conversation import response_reliability
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.persistence import ConversationPersistence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.memory import chat_turn_logger
    from core.phases import learning_phase
    from core.runtime import conversation_support
    from core.together import taking_it_up
    from core.together.a_with import HER, THEM, Together
    from core.conversation.session_scope import current_conversation_session, current_conversation_turn
    from interface.routes import chat_preflight
    from tests.fixtures.things_her_library_names import NamesThese

    store = ConversationPersistence(tmp_path / "chat.sqlite3")
    service_container.register_instance("persistence", store)
    session = "lunchroom"
    user = "How should we place the plant on the sill?"
    answer = "I would place the anemone on the shaded side."
    replaced_answer = "I would check the light requirements before moving it."
    ledger = tmp_path / "wants.json"
    record = what_she_wants.WhatSheWants(ledger, engine=ConationEngine())
    subjects_read = []
    activities = Together()
    person = "person:ines"
    held = activities.begin(person, "gardening", session_id=session)
    other = activities.begin(person, "gardening", session_id="visitor")
    held.said(THEM, held.began, about=["topic:anemone"], until=held.began)
    other.said(THEM, other.began, about=["topic:anemone"], until=other.began)

    class Library:
        def read_soon(self, *words):
            assert current_conversation_session() == session
            assert not current_conversation_turn()
            return NamesThese("anemone", "light").read(*words)

        def read(self, *words):
            subjects_read.append(words)
            return NamesThese("anemone").read(*words)

    async def no_op(*args, **kwargs):
        pass

    async def episodic(*args, **kwargs):
        return True

    record.about = Library()
    monkeypatch.setattr(what_she_wants, "_RECORD", record)
    monkeypatch.setattr(learning_phase, "_recall_her_talk", lambda: 0)
    monkeypatch.setattr(learning_phase, "_how_they_are_reaches_her", no_op)
    taking = taking_it_up.TakingItUp(record=record, together=activities)
    monkeypatch.setattr(taking_it_up, "get_taking_it_up", lambda: taking)
    monkeypatch.setattr(what_it_was_worth, "disabled", lambda: False)
    monkeypatch.setattr(what_it_was_worth, "read_turn", lambda state: what_it_was_worth.Worth(
        payoff={"valence": 0.1}, worth=0.45, size=0.5, measured=True,
    ))
    monkeypatch.setattr(what_it_was_worth, "broadcast", lambda reading: "")
    monkeypatch.setattr(what_it_was_worth, "teach_connections", lambda reading: [])
    monkeypatch.setattr(response_reliability, "assess_conversation_learning_admission",
                        lambda *a, **kw: SimpleNamespace(ok=True, reasons=()))
    monkeypatch.setattr(chat_turn_logger, "local_chat_turn_learning_rejection_reason", lambda *a, **kw: "")
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", episodic)
    monkeypatch.setattr(conversation_support, "record_conversation_experience", no_op)
    monkeypatch.setattr(chat_preflight, "_keep_what_she_said_of_herself", lambda *args: None)

    async def deliver(turn_id, final_reply):
        capture, token = chat_preflight.bind_terminal_exchanges(session_id=session)
        principal = chat_preflight._CHAT_REQUEST_PRINCIPAL.set("ines")
        surface = chat_preflight._CHAT_REQUEST_SURFACE.set("owner")
        try:
            assert chat_preflight.admitted_transcript_owns_appraisal()
            exchange_id = await chat_preflight._begin_logged_exchange(user, session_id=session)
            scope = SharedPastScope(session, "ines", "owner", exchange_id=exchange_id, delivered_appraisal=True)
            with bind_turn_evidence_custody(session_id=session, turn_id=turn_id), bind_shared_past_scope(scope):
                state = _state(0.1, 1)
                observed_count = len(subjects_read)
                await read_what_the_turn_was_worth(state, sent_from="desktop_ui", exchange=(user, answer))
                assert state.response_modifiers["worth"]["measured"]
                assert len(subjects_read) == observed_count
                chat_preflight.capture_terminal_tool_receipts(exchange_id)
            assert await chat_preflight.finalize_terminal_exchanges(
                capture, {"response": final_reply, "turn_id": turn_id, "status": "cognitive_engine"},
            )
        finally:
            chat_preflight._CHAT_REQUEST_SURFACE.reset(surface)
            chat_preflight._CHAT_REQUEST_PRINCIPAL.reset(principal)
            chat_preflight.reset_terminal_exchanges(token)

    async def run():
        await deliver("one", answer)
        assert subjects_read == []
        work, = store.claim_memory_log_batch(limit=1)
        with bind_turn_evidence_custody(session_id="visitor", turn_id="new-request"):
            outcome, error = await chat_preflight._run_chat_turn_memory_log_item({**work, "consciousness_updated": True})
            assert (outcome, error) == ("completed", "")
            assert current_conversation_session() == "visitor" and current_conversation_turn() == "new-request"
        assert held.in_common("topic:anemone") and not other.in_common("topic:anemone")
        assert [turn.by for turn in other.turns] == [THEM]
        assert held.turns[-1].at < work["claimed_at"]
        assert subjects_read == [(user, answer)]
        assert record.thing("person:ines").contacts == 1
        assert record.thing("topic:anemone").contacts == 1

        reloaded = what_she_wants.WhatSheWants(ledger, engine=ConationEngine())
        reloaded.about = record.about
        monkeypatch.setattr(what_she_wants, "_RECORD", reloaded)
        # Replaying a claim that died before marking its stage is idempotent.
        outcome, error = await chat_preflight._run_chat_turn_memory_log_item({**work, "consciousness_updated": True})
        assert (outcome, error) == ("completed", "")
        assert subjects_read == [(user, answer)]
        assert reloaded.thing("person:ines").contacts == 1
        store.settle_memory_log_item(work["operation_id"], outcome="completed", claimed_at=work["claimed_at"])

        await deliver("two", replaced_answer)
        work, = store.claim_memory_log_batch(limit=1)
        outcome, error = await chat_preflight._run_chat_turn_memory_log_item({**work, "consciousness_updated": True})
        assert (outcome, error) == ("completed", "")
        assert subjects_read == [(user, answer), (user, replaced_answer)]
        assert reloaded.thing("person:ines").contacts == 1
        assert [turn.by for turn in held.turns] == [THEM, HER, HER]
        assert [turn.about for turn in held.turns] == [("topic:anemone",), ("topic:anemone",), ("topic:light",)]

    asyncio.run(run())
