"""Recover conversational observations without performing a past turn again."""
from hashlib import sha256
from types import SimpleNamespace

import pytest

from core.conversation.delivered_history import dialogue_binding
from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.persistence import ConversationPersistence
from core.conversation.rolling_dialogue import current_dialogue
from core.conversation.sitting import A_SITTING_BREAKS_AFTER_S
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, record_turn_transcript
from core.conversational.dynamics import ConversationalDynamicsEngine
from core.phases.conversational_dynamics_phase import ConversationalDynamicsPhase, _conversation
from core.utils.injected_blocks import stamp_runtime_payload
from interface.routes import chat_memory_state

NOW = 1_770_000_000.
SCOPE = SharedPastScope("visit", "visitor-a", "paired_device", admitted_at=NOW, exchange_id="current")
WORDS = "Honestly, I feel like the budget is a nightmare!"
REPLY = "Can we look at the budget together?"
NOTE = "Did you mean next quarter?"


def _record(*, index=1, scope=SCOPE, user=WORDS, incomplete=False, **changes):
    turn = f"t-{index}"
    digest = sha256(REPLY.encode()).hexdigest()
    return {**stamp_runtime_payload({
        "exchange_id": f"e-{index}", "delivery_turn_id": turn,
        "opened_at": NOW - 25 + index * 2, "timestamp": NOW - 24 + index * 2,
        "user": user, "aura": REPLY, "delivered_response_sha256": digest,
        "session_id": scope.session_id,
        "dialogue_binding": dialogue_binding(scope.session_id, scope.principal_id,
                                             scope.principal_surface, user, turn, digest, incomplete=incomplete),
        **({"answer_incomplete": True} if incomplete else {}),
    }), **changes}


def _turn():
    return bind_turn_evidence_custody(session_id="visit", turn_id="current-turn")


def _draft():
    row = dict(role="assistant", content="This was never delivered.", session_id="visit",
               principal_id="visitor-a", principal_surface="paired_device")
    return SimpleNamespace(cognition=SimpleNamespace(working_memory=[row]))


@pytest.mark.parametrize("changes", [
    {"session_id": "other"}, {"principal_id": "another"}, {"principal_surface": "owner"},
    {"exchange_id": "current"}, {"delivery_turn_id": "current-turn"}, {"delivery_turn_id": ""},
    {"aura": "Changed retrospectively."}, {"aura_runtime_stamp": "untrusted"},
    {"timestamp": float("nan")}, {"timestamp": NOW + 1}, {"timestamp": "bad"},
    {"opened_at": 10 ** 1000}, {"dialogue_binding": ""}, {"identified_dialogue": (("note", NOW - 4, NOTE),)},
    {"said_after": [NOTE]}, {"opened_at": NOW}, {"status": "cancelled"}, {"user": " "}, {"user": "a" * 4097},
    {"opened_at": NOW - 3000, "timestamp": NOW - A_SITTING_BREAKS_AFTER_S - 1},
])
def test_a_gap_does_not_resurrect_an_older_turn_or_a_local_draft(changes):
    with bind_shared_past_scope(SCOPE), _turn():
        engine = ConversationalDynamicsEngine()
        engine.update("My private question?", "user", [])
        record_turn_transcript([_record(), _record(index=2, **changes)])
        assert not _conversation(_draft())
        assert not engine.get_current_state().open_threads
        assert not engine.get_current_state().topic_anchors


def test_a_later_remark_is_a_distinct_assistant_message_and_the_window_is_frozen():
    item = _record(identified_dialogue=(("note", NOW - 4, NOTE),), said_after=[NOTE])
    with bind_shared_past_scope(SCOPE), _turn() as custody:
        assert record_turn_transcript([item])
        first = current_dialogue()
        item["user"] = "Some other person's words."
        assert not record_turn_transcript([item])
        assert [(m["role"], m["content"]) for m in _conversation(_draft())] == [
            ("user", WORDS), ("assistant", REPLY), ("assistant", NOTE),
        ]
        assert ConversationalDynamicsPhase._last_said_by_her(_draft()) == NOTE
        engine = ConversationalDynamicsEngine()
        prior = engine.get_current_state()
        assert prior.turns_since_user_spoke == 2 and not prior.conditional_relevance_open
        assert prior.partner_frame == "dread"
        with bind_shared_past_scope(SharedPastScope("visit", "visitor-b", "paired_device")):
            assert current_dialogue() is None and not _conversation(_draft())
            assert not engine.get_current_state().topic_anchors
        assert current_dialogue() is first and engine.get_current_state() is prior
    assert custody.closed and custody.dialogue() is None and current_dialogue() is None


def test_a_rolling_window_never_begins_in_the_middle_of_an_exchange():
    with bind_shared_past_scope(SCOPE), _turn():
        record_turn_transcript([_record(index=i, user=f"Topic {i}") for i in range(8)])
        messages = current_dialogue().messages
        assert len(messages) == 8 and messages[0][:2] == ("user", "Topic 4")
        assert messages[-1][:2] == ("assistant", REPLY)


def test_reopen_the_actual_database_before_the_first_new_message(tmp_path):
    path = tmp_path / "chat.sqlite3"
    scope = dict(session_id="visit", principal_id="visitor-a", principal_surface="paired_device")
    writer = ConversationPersistence(path)
    writer.record_exchange(WORDS, REPLY, cid="previous", **scope, exchange_metadata={
        "delivery_turn_id": "previous-turn", "delivered_response_sha256": sha256(REPLY.encode()).hexdigest(),
    })
    del writer
    reader = ConversationPersistence(path)
    normal = ConversationalDynamicsEngine(scoped=True)
    normal.update(WORDS, "user", [])
    normal.update(REPLY, "assistant", [])
    expected = normal.update("And?", "user", [])
    engine = ConversationalDynamicsEngine()
    with bind_shared_past_scope(SharedPastScope(**scope)), _turn():
        exchanges = chat_memory_state._load_durable_conversation_exchanges_sync(
            persistence=reader, session_id="visit", allow_cross_session=False, limit=4,
        )
        assert record_turn_transcript(exchanges)
        assert ConversationalDynamicsPhase._last_said_by_her(_draft()) == REPLY
        prior = engine.get_current_state()
        assert prior.current_topic == "budget" and prior.turns_since_user_spoke == 1
        assert prior.topic_anchors[0].timestamp == current_dialogue().messages[0][2]
        resumed = engine.update("And?", "user", [])
        assert resumed.current_topic == expected.current_topic and resumed.partner_trajectory == expected.partner_trajectory
        assert engine.get_current_state() is resumed
        assert engine.get_prompt_injection() == normal.get_prompt_injection()
        assert len(resumed.topic_anchors) == 1
    assert len(reader.get_session_history(**scope)) == 2


def test_the_desktop_sees_the_last_remark_before_generation_without_restoring_trimmed_words():
    from core.brain.cognitive_engine import _desktop_history_messages_from_context
    from core.conversation.rolling_dialogue import separate_last_remarks

    item = _record(identified_dialogue=(("note", NOW - 4, NOTE),), said_after=[NOTE])
    with bind_shared_past_scope(SCOPE), _turn():
        record_turn_transcript([item])
        messages, _ = _desktop_history_messages_from_context({
            "recent_completed_exchanges": [item], "visible_user_message": "Yes, why?",
        })
        assert [(m["role"], m["content"]) for m in messages] == [
            ("user", WORDS), ("assistant", REPLY), ("assistant", NOTE),
        ]
        assert messages[-1].get("completed_utc")
        trimmed = messages[:2]
        assert separate_last_remarks(trimmed) is trimmed
        assert not separate_last_remarks([])


def test_overlapping_turns_leave_the_other_turns_rolling_state_unchanged():
    engine = ConversationalDynamicsEngine()
    with bind_shared_past_scope(SCOPE), _turn():
        record_turn_transcript([_record()])
        earlier = engine.update("Can we make it work?", "user", [])
        with bind_turn_evidence_custody(session_id="visit", turn_id="other-turn"):
            record_turn_transcript([])
            assert not engine.get_current_state().topic_anchors
            engine.update("Another subject.", "user", [])
        assert engine.get_current_state() is earlier and earlier.pending_question

@pytest.mark.parametrize("surface,destination,principal,retains", [
    ("owner", "127.0.0.1:bbbbbbbb:12345678", "visitor-a", True),
    ("owner", "127.0.0.2:bbbbbbbb:12345678", "visitor-a", False),
    ("paired_device", "127.0.0.1:bbbbbbbb:12345678", "visitor-a", False),
    ("owner", "127.0.0.1:bbbbbbbb:12345678", "visitor-b", False),
    ("owner", "explicit-session", "visitor-a", False),
])
def test_reopen_different_desktop_epochs(tmp_path, surface, destination, principal, retains):
    source = "127.0.0.1:aaaaaaaa:12345678"
    path = tmp_path / "chat.sqlite3"
    ConversationPersistence(path).record_exchange(
        WORDS, REPLY, cid="previous", session_id=source, principal_id="visitor-a",
        principal_surface=surface, exchange_metadata={
            "delivery_turn_id": "previous-turn", "delivered_response_sha256": sha256(REPLY.encode()).hexdigest(),
        },
    )
    scope = SharedPastScope(destination, principal, surface, desktop_continuity=True)
    with bind_shared_past_scope(scope), bind_turn_evidence_custody(session_id=destination, turn_id="current-turn"):
        exchanges = chat_memory_state._load_durable_conversation_exchanges_sync(
            persistence=ConversationPersistence(path), session_id=destination, allow_cross_session=True,
            desktop_host=scope.desktop_host, before=scope.admitted_at, limit=4,
        )
        assert bool(exchanges) is retains
        assert record_turn_transcript(exchanges)
        assert bool(current_dialogue().messages) is retains
        if retains:
            assert current_dialogue().history()[-1]["session_id"] == destination


@pytest.mark.parametrize("last_note", [
    ("note", NOW - 3, "Another remark."),
    ("later", NOW - 6, "Another remark."),
    ("later", NOW + 3, "Another remark."),
    ("later", NOW - 3, "Different text."),
])
def test_invalid_last_remark_cannot_make_an_earlier_remark_the_last(last_note):
    item = _record(identified_dialogue=(("note", NOW - 4, NOTE), last_note),
                   said_after=[NOTE, "Another remark."])
    with bind_shared_past_scope(SCOPE), _turn():
        assert record_turn_transcript([item])
        assert not current_dialogue().messages


@pytest.mark.asyncio
async def test_fallback_and_repair_keep_the_remark_with_its_own_speaker_boundary():
    from core.conversation.discourse_repair_pursuit import _fingerprint, apply_repair_pursuit_to_history
    from interface.routes.chat_foreground_lane import _fallback_conversation_messages

    item = _record(identified_dialogue=(("note", NOW - 4, NOTE),), said_after=[NOTE])
    with bind_shared_past_scope(SCOPE), _turn():
        assert record_turn_transcript([item])
        history = await _fallback_conversation_messages("And what about next quarter?")
        assert [row["content"] for row in history] == [WORDS, REPLY, NOTE]
        repaired = apply_repair_pursuit_to_history(history, {
            "active": True, "prior_reply_fingerprint": _fingerprint(REPLY),
        })
        assert [row["content"] for row in repaired] == [WORDS, NOTE]
        assert _conversation(_draft(), "And what about next quarter?")[-1]["role"] == "user"


def test_a_bare_question_can_use_the_last_delivered_question_in_its_own_conversation():
    import json

    from core.conversation.fragment_readings import conversation_readings

    question = "Do you consider yourself to be a mind?"
    fragment = "An individual?"
    item = _record(user=question)
    with bind_shared_past_scope(SCOPE), _turn():
        record_turn_transcript([item])
        reading = json.loads(conversation_readings(fragment))
        assert reading["authority"] == "interpretation_only"
        [link] = reading["alternatives"]
        assert link["possible_reading"] == "Do you consider yourself to be an individual?"
        assert question[slice(*link["replaced"])] == "a mind"
        assert fragment[slice(*link["fragment"])] == fragment
        assert not conversation_readings("Can you send the invoice?")
        assert not conversation_readings("“An individual?”")
        with bind_shared_past_scope(SharedPastScope("visit", "visitor-b", "paired_device")):
            assert not conversation_readings(fragment)
    assert not conversation_readings(fragment)


@pytest.mark.parametrize("interruption", ["none", "unrelated", "quoted", "partial", "remark"])
def test_several_fragments_can_share_an_earlier_delivered_question(interruption):
    import json

    from core.conversation.fragment_readings import conversation_readings

    earlier = "Are you a writer?"
    intervening = "A painter?"
    if interruption == "unrelated":
        intervening = "Did you sleep?"
    elif interruption == "quoted":
        intervening = "He asked “A painter?”"
    modifications = ({"said_after": [NOTE], "identified_dialogue": (("note", NOW - 4, NOTE),)}
                     if interruption == "remark" else {})
    rows = [_record(user=earlier),
            _record(index=2, user=intervening, incomplete=interruption == "partial", **modifications)]
    question = "A poet? A sculptor? Is it too hot? Too cold?"
    with bind_shared_past_scope(SCOPE), _turn():
        assert record_turn_transcript(rows)
        readings = json.loads(conversation_readings(question))
    links = readings["alternatives"]
    assert links[-1]["possible_reading"] == "Is it too cold?"
    if interruption == "none":
        assert [link["possible_reading"] for link in links[:2]] == ["Are you a poet?", "Are you a sculptor?"]
        assert [link["prior_exchange_distance"] for link in links[:2]] == [2, 2]
        assert all(earlier[slice(*link["replaced"])] == "a writer" for link in links[:2])
        assert [question[slice(*link["fragment"])] for link in links] == ["A poet?", "A sculptor?", "Too cold?"]
        assert links[-1]["antecedent_source"] == "current_user_message"
    else:
        assert len(links) == 1


@pytest.mark.parametrize("changes", [
    {"user": "Do you consider yourself to be a mind? Do you make rules?"},
    {"user": "Do you consider yourself to be a mind or a process?"},
    {"user": "I heard someone say “Do you consider yourself to be a mind?”"},
    {"said_after": [NOTE], "identified_dialogue": (("note", NOW - 4, NOTE),)},
])
def test_the_last_question_must_be_unambiguous_and_uninterrupted(changes):
    from core.conversation.fragment_readings import conversation_readings

    row = _record(**({"user": "Do you consider yourself to be a mind?"} | changes))
    with bind_shared_past_scope(SCOPE), _turn():
        record_turn_transcript([row])
        assert not conversation_readings("An individual?")

@pytest.mark.parametrize("contract", [
    {"semantic_completion_contract_expected": True, "semantic_completion_satisfied": False},
    {"inquiry_coverage": {"complete": False}},
])
@pytest.mark.asyncio
async def test_a_partial_delivery_reopens_with_its_question_still_pending(tmp_path, monkeypatch, contract):
    from interface.routes import chat_preflight

    path = tmp_path / "unfinished.sqlite3"
    request = "What did the two reports find?"
    answer = "The first report came back. The second is still outstanding."
    scope = dict(session_id="visit", principal_id="visitor-a", principal_surface="paired_device")
    capture = chat_preflight.TerminalExchangeCapture({
        "earlier": {"session": "visit", "principal": "visitor-a", "surface": "paired_device", "user": request}
    })

    async def complete(exchange, asked, reply, *, exchange_metadata, **_):
        ConversationPersistence(path).record_exchange(
            asked, reply, cid=exchange, exchange_metadata=exchange_metadata, **scope,
        )
        return "committed"

    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", complete)
    monkeypatch.setattr(chat_preflight, "_keep_what_she_said_of_herself", lambda *_: None)
    assert await chat_preflight.finalize_terminal_exchanges(capture, {
        "turn_id": "earlier-turn", "response": answer, "status": "complete",
        "live_turn_contract": contract,
    })
    with bind_shared_past_scope(SharedPastScope(**scope)), _turn():
        exchanges = chat_memory_state._load_durable_conversation_exchanges_sync(
            persistence=ConversationPersistence(path), session_id="visit", limit=4,
        )
        assert exchanges[0]["answer_incomplete"] is True
        record_turn_transcript(exchanges)
        prior = ConversationalDynamicsEngine().get_current_state()
        assert prior.pending_question == request and prior.conditional_relevance_open
        assert [thread.content for thread in prior.open_threads] == [request]
        assert prior.open_threads[0].waiting_for_completion


def test_a_side_remark_and_a_reply_to_another_question_cannot_close_the_waiting_thread():
    request = "What did the two reports find?"
    first = _record(user=request, incomplete=True, said_after=[NOTE],
                    identified_dialogue=(("note", NOW - 21, NOTE),))
    other = _record(index=3, user="How many shelves do we need?")
    with bind_shared_past_scope(SCOPE), _turn():
        record_turn_transcript([first, other])
        prior = ConversationalDynamicsEngine().get_current_state()
        assert not prior.conditional_relevance_open
        assert [thread.content for thread in prior.open_threads] == [request]
        assert prior.open_threads[0].waiting_for_completion
