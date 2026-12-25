"""What she says in the chat without being asked is in the conversation she keeps, under the exchange it followed.

LIVE 7 November 2026, dress rehearsal at 22:44: twenty remarks and three last words were in the chat window and not
in her store, and asked "So what did you think of all three?", she chose Salad Fingers' Spoons a second time.
"""

import asyncio
import json

import pytest

from core.container import ServiceContainer
from core.conversation import said_unasked
from core.conversation.delivered_history import (
    delivered_exchange_messages,
    reached_exchange_messages,
)
from core.conversation.persistence import ConversationPersistence
from core.runtime.shared_read import SharedRead
from core.utils.injected_blocks import stamp_runtime_payload
from interface.routes import chat_memory_state
from interface.routes.chat_common import _CHAT_REQUEST_PRINCIPAL, _CHAT_REQUEST_SURFACE


@pytest.fixture
def store(monkeypatch, tmp_path):
    kept = ConversationPersistence(tmp_path / "history.db")
    original = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda key, default=None: kept if key == "persistence" else original(key, default=default)
    ))
    monkeypatch.setattr(chat_memory_state, "_conversation_log", [])
    monkeypatch.setattr(chat_memory_state, "_durable_history_reads", SharedRead())
    return kept


def _exchange(exchange_id, user, aura, status="complete"):
    return {"id": exchange_id, "user": user, "aura": aura, "status": status, "session_id": "127.0.0.1:deadbeef:deadbeef",
            "principal_id": "owner-a", "principal_surface": "owner"}


def test_her_model_reads_what_she_said_after_her_reply_as_part_of_that_exchange():
    exchanges = [
        stamp_runtime_payload({"user": "Now Salad Fingers. Pick whichever episode you want.",
                               "aura": "I'm picking Spoons. I expect it to be quiet.",
                               "said_after": ["Oh, caress this rusty kettle.", "It's over. That door stayed with me."]}),
    ]
    messages = delivered_exchange_messages(exchanges)
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["content"] == ("I'm picking Spoons. I expect it to be quiet.\n\nOh, caress this rusty kettle."
                                      "\n\nIt's over. That door stayed with me.")


def test_retained_remarks_keep_their_list_and_equation_layout_in_dialogue():
    words = "I found two readings.\n\n- Start at 4.\n- End at 9.\n\n\\[9 - 4 = 5\\]"
    history = [stamp_runtime_payload({"user": "Watch the gauge.", "aura": "I am watching.", "said_after": [words]})]
    assert delivered_exchange_messages(history)[1]["content"] == f"I am watching.\n\n{words}"


def test_the_last_exchange_a_request_answers_into_carries_what_followed_it():
    exchanges = [
        stamp_runtime_payload({"user": f"question {n}", "aura": f"answer {n}"}) for n in range(3)
    ] + [stamp_runtime_payload({"user": "Pick one.", "aura": "This one.", "said_after": ["I watched it."]})]
    reached = reached_exchange_messages(exchanges, request="So what did you think of all three?")
    assert reached.messages[-1] == {"role": "assistant", "content": "This one.\n\nI watched it."}


@pytest.mark.asyncio
async def test_a_remark_is_kept_with_the_last_complete_exchange_in_memory_and_on_disk(store):
    chat_memory_state._conversation_log.extend([
        _exchange("e1", "Let's watch this together.", "I think it'll be about luck."),
        _exchange("e2", "Pending question", "", status="pending"),
    ])
    assert await said_unasked.she_said_unasked("  The hockey birthdays.  ", origin="desktop_watching_along")
    assert await said_unasked.she_said_unasked("It's over.", origin="desktop_watching_along")
    said_after = chat_memory_state._conversation_log[0]["said_after"]
    assert [item["words"] for item in said_after] == ["The hockey birthdays.", "It's over."]
    assert "said_after" not in chat_memory_state._conversation_log[1]
    rows = await asyncio.to_thread(store.get_recent_history, limit=10)
    assert [(row["role"], row["cid"], row["content"]) for row in rows] == [
        ("aura", "e1:after:1", "The hockey birthdays."),
        ("aura", "e1:after:2", "It's over."),
    ]


@pytest.mark.asyncio
async def test_recent_exchanges_carry_what_she_said_after_each(store):
    chat_memory_state._conversation_log.append(_exchange("e1", "Let's watch this.", "Before it plays: luck."))
    await said_unasked.she_said_unasked("Remark one.", origin="desktop_watching_along")
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        exchanges = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="So what did you think?", limit=1)
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
    assert exchanges[-1]["said_after"] == ["Remark one."]


def test_after_a_restart_what_she_said_after_an_exchange_is_read_back_with_it_in_order(store):
    store.record_exchange("Let's watch this.", "Before it plays: luck.", session_id="before-reboot", cid="e1",
                          principal_id="owner-a", principal_surface="owner")
    for nth, words in ((2, "Second remark."), (1, "First remark.")):
        store.record_turn("aura", words, origin="desktop_watching_along", cid=f"e1:after:{nth}",
                          session_id="before-reboot", metadata={"unasked": True},
                          principal_id="owner-a", principal_surface="owner")
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        exchanges = chat_memory_state._load_durable_conversation_exchanges_sync(limit=5)
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
    assert [(e["user"], e["aura"], e["said_after"]) for e in exchanges] == [
        ("Let's watch this.", "Before it plays: luck.", ["First remark.", "Second remark."]),
    ]


@pytest.mark.asyncio
async def test_nothing_said_is_nothing_kept_and_a_failing_keeper_is_recorded(monkeypatch):
    calls = []

    async def failing(words, origin, at):
        calls.append(words)
        raise RuntimeError("store gone")

    monkeypatch.setattr(said_unasked, "_KEEPERS", [failing])
    monkeypatch.setattr(said_unasked, "_IDENTIFIED_KEEPERS", [])
    assert not await said_unasked.she_said_unasked("   ", origin="x")
    assert calls == []
    assert not await said_unasked.she_said_unasked("Said.", origin="x")
    assert calls == ["Said."]


@pytest.mark.asyncio
async def test_durable_replay_keeps_distinct_occurrences_with_identical_words(store):
    row = _exchange("e1", "What are you doing?", "Checking the result.")
    session = row["session_id"]
    store.record_exchange(row["user"], row["aura"], cid="e1", session_id=session,
                          principal_id="owner-a", principal_surface="owner")
    chat_memory_state._conversation_log.append(row)

    first = said_unasked.new_remark_id()
    second = said_unasked.new_remark_id()
    for remark_id in (first, first, second):
        assert await said_unasked.she_said_unasked("Still waiting.", origin="work", remark_id=remark_id)
    assert [entry["id"] for entry in row["said_after"]] == [first, second]
    chat_memory_state._conversation_log.clear()
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        exchanges = chat_memory_state._load_durable_conversation_exchanges_sync(limit=5, session_id=session)
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
    assert exchanges[-1]["said_after"] == ["Still waiting.", "Still waiting."]
    assert exchanges[-1]["said_after_ids"] == [first, second]


@pytest.mark.asyncio
async def test_dialogue_read_merges_persisted_occurrences_into_the_same_live_exchange(store):
    import time

    from core.runtime.work_somebody_asked_for import WORK_ORIGIN

    row = _exchange("e1", "What are you doing?", "Checking the result.")
    session = row["session_id"]
    store.record_exchange(row["user"], row["aura"], cid="e1", session_id=session,
                          principal_id="owner-a", principal_surface="owner")
    live, persisted, notice, other = (said_unasked.new_remark_id() for _ in range(4))
    now = time.time()
    row["said_after"] = [{"id": live, "words": "Still waiting.", "origin": "her_own_time", "at": now - 2}]
    chat_memory_state._conversation_log.append(row)
    for remark_id, words, origin, at, session_id in (
        (live, "Still waiting.", "her_own_time", now - 2, session),
        (persisted, "Still waiting.", "her_own_time", now - 1, session),
        (notice, "A private work notice.", WORK_ORIGIN, now, session),
        (other, "Another conversation.", "her_own_time", now, f"{session}-other"),
    ):
        store.record_turn("aura", words, origin=origin, cid=f"e1:after:{remark_id}", session_id=session_id,
                          metadata={"unasked": True, "remark_at": at},
                          principal_id="owner-a", principal_surface="owner")
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        exchanges = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="Are you still waiting?", session_id=session, limit=5, allow_cross_session=False,
        )
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
    exchange, = exchanges
    assert exchange["said_after"] == ["Still waiting.", "Still waiting."]
    assert [entry[0] for entry in exchange["identified_dialogue"]] == [live, persisted]
    assert delivered_exchange_messages(exchanges)[1]["content"] == (
        "Checking the result.\n\nStill waiting.\n\nStill waiting."
    )


@pytest.mark.asyncio
async def test_scoped_followup_keeps_its_exchange_before_publishing_and_survives_retry(store, monkeypatch):
    import time
    from dataclasses import replace
    from types import SimpleNamespace

    from core.conversation import sitting
    from core.runtime.receipts import digest_principal_binding
    from core.utils.output_gate import AutonomousOutputGate
    from interface import event_bridge

    row = _exchange("e1", "Why is the night sky dark?", "I haven't checked that yet.")
    desk = sitting.DeskConversation(row["session_id"], "owner-a", "e1", time.time(), user_message=row["user"])
    store.record_exchange(row["user"], row["aura"], cid="e1", session_id=desk.session_id,
                          principal_id=desk.principal, principal_surface="owner")
    chat_memory_state._conversation_log.append(row)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", desk)
    monkeypatch.setattr(said_unasked, "foreground_activity_reason", lambda: "")
    gate = AutonomousOutputGate(SimpleNamespace(reply_queue=asyncio.Queue(), conversation_history=[]))
    remark = said_unasked.new_remark_id()
    metadata = {"transcript_exchange_id": "e1", "transcript_remark_id": remark}
    finished = "Finite light travel time limits how far we can see."
    words = f"{finished} And"
    events = []

    def publish(topic, event):
        assert topic == "aura_message"
        retained = store.get_session_history(desk.session_id)[-1]
        assert retained["cid"] == f"e1:after:{remark}"
        assert retained["content"] == event["message"] == finished
        if not events:
            assert retained["metadata"]["remark_at"] == event["metadata"]["timestamp"]
        event_bridge._complete_spoken_tail(event)
        assert not event_bridge._suppress_internal_leak(event)
        assert not event_bridge._take_out_false_denials(event)
        assert event_bridge._shape_user_facing_ws_message(event)["message"] == finished
        events.append(event)

    async def receipt(content, *, origin, target, metadata, desktop_remark):
        assert content == finished
        assert metadata["recipient_principal_digest"] == digest_principal_binding(desk.principal)
        assert desktop_remark == {"exchange_id": "e1", "occurrence_id": remark,
                                  "recorded_at": events[-1]["metadata"]["timestamp"]}
        return "receipt"

    monkeypatch.setattr("core.event_bus.get_event_bus", lambda: SimpleNamespace(
        publish_threadsafe=lambda topic, event: publish(topic, event) if topic == "aura_message" else None,
    ))
    monkeypatch.setattr(gate, "_emit_output_receipt", receipt)
    monkeypatch.setattr("core.brain.personality_engine.get_personality_engine", lambda: SimpleNamespace(
        filter_response=lambda words, **kwargs: f"Altered: {words}",
    ))
    assert await gate._send_to_primary(words, "her_own_time", metadata) is None
    assert not events
    with sitting.bind_desk_conversation(desk):
        assert await gate._send_to_primary("ROUTER_ERROR: unknown (at all_failed)", "her_own_time", metadata) is None
        assert not events
        assert await gate._send_to_primary(words, "her_own_time", metadata) == "receipt"
        chat_memory_state._conversation_log.clear()
        assert await gate._send_to_primary(words, "her_own_time", metadata) == "receipt"
        monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", replace(desk, exchange_id="e2"))
        assert await gate._send_to_primary(words, "her_own_time", metadata) is None

    assert [event["metadata"]["transcript_exchange_id"] for event in events] == ["e1", "e1"]
    assert gate.orchestrator.reply_queue.empty() and not gate.orchestrator.conversation_history
    assert sum(turn["cid"] == f"e1:after:{remark}" for turn in store.get_session_history(desk.session_id)) == 1


@pytest.mark.asyncio
async def test_spontaneous_conversation_uses_the_desktop_receipt_on_the_next_turn(store, monkeypatch):
    import time
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.conversation import sitting
    from core.orchestrator.mixins.autonomy import AutonomyMixin
    from core.utils.output_gate import AutonomousOutputGate
    from interface.routes.chat_what_is_asked import _beside

    row = _exchange("last-reply", "How is the kiln trial going?", "The first pass is done.")
    desk = sitting.DeskConversation(row["session_id"], row["principal_id"], row["id"], time.time())
    store.record_exchange(row["user"], row["aura"], cid=desk.exchange_id, session_id=desk.session_id,
                          principal_id=desk.principal, principal_surface="owner")
    events = []
    gate = AutonomousOutputGate(SimpleNamespace(reply_queue=asyncio.Queue(), conversation_history=[]))
    monkeypatch.setattr(gate, "_emit_output_receipt", AsyncMock(return_value="receipt"))
    monkeypatch.setattr(said_unasked, "foreground_activity_reason", lambda: "")
    monkeypatch.setattr("core.event_bus.get_event_bus", lambda: SimpleNamespace(
        publish_threadsafe=lambda topic, event: events.append(event) if topic == "aura_message" else None,
    ))
    monkeypatch.setattr("core.agency_bus.AgencyBus.get", lambda: SimpleNamespace(submit=lambda _payload: True))
    monkeypatch.setattr("core.will.get_will", lambda: SimpleNamespace(
        decide=lambda **_kwargs: SimpleNamespace(is_approved=lambda: True),
    ))
    monkeypatch.setattr("core.constitution.get_constitutional_core", lambda _orch: SimpleNamespace(
        approve_expression=AsyncMock(return_value=(True, "", None)),
    ))

    async def release(words, *, source, urgency, metadata):
        receipt = await gate._send_to_primary(words, source, metadata)
        return {"action": "released", "target": "primary", "output_receipt_id": receipt}

    monkeypatch.setattr("core.consciousness.executive_authority.get_executive_authority", lambda _orch: SimpleNamespace(
        release_expression=release,
    ))

    words = "The test piece started rattling when it cooled."
    metadata = {"keep_in_transcript": True, "visible_presence": True}
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", None)
    decision = await AutonomyMixin.emit_spontaneous_message(SimpleNamespace(), words, origin="presence", metadata=metadata)
    assert decision["reason"] == "no_current_desk_exchange" and not events

    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", desk)
    decision = await AutonomyMixin.emit_spontaneous_message(SimpleNamespace(), words, origin="presence", metadata=metadata)
    assert said_unasked.primary_remark_delivered(decision)
    (event,) = events
    assert event["message"] == words and event["metadata"]["transcript_exchange_id"] == desk.exchange_id
    assert gate.orchestrator.reply_queue.empty()

    surface = _CHAT_REQUEST_SURFACE.set("owner")
    principal = _CHAT_REQUEST_PRINCIPAL.set(desk.principal)
    try:
        turns = await _beside("What did it sound like?", desk.session_id)
    finally:
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
        _CHAT_REQUEST_SURFACE.reset(surface)
    assert turns[-1].role == "assistant" and turns[-1].said == f"{row['aura']}\n\n{words}"


@pytest.mark.asyncio
async def test_rendered_remark_keeps_original_owner_exchange_after_new_turn_and_restart(store):
    import time
    from dataclasses import replace

    from core.conversation.sitting import DeskConversation, bind_desk_conversation

    session = _exchange("started-here", "First question?", "First reply.")["session_id"]
    for exchange in ("started-here", "already-moved-on"):
        store.record_exchange(
            "Question about " + exchange, "Answer for " + exchange,
            cid=exchange, session_id=session, principal_id="owner-a", principal_surface="owner",
        )
    chat_memory_state._conversation_log.clear()
    displayed_at = time.time()
    desk = DeskConversation(session, "owner-a", "started-here", displayed_at)
    receipt = said_unasked.new_remark_id()
    keep = chat_memory_state._keep_what_she_said_unasked

    for inaccessible in (replace(desk, principal="other-owner"), replace(desk, exchange_id="missing")):
        with bind_desk_conversation(inaccessible):
            assert not await keep("The remark.", "ambient_remark", displayed_at, receipt)
    with bind_desk_conversation(desk):
        assert await keep("The remark.", "ambient_remark", displayed_at, receipt)
        assert await keep("The remark.", "ambient_remark", displayed_at + 1.0, receipt)
        assert not await keep("Other words.", "ambient_remark", displayed_at, receipt)

    remarks = [row for row in store.get_session_history(session) if ":after:" in row["cid"]]
    assert len(remarks) == 1
    assert remarks[0]["cid"] == f"started-here:after:{receipt}"
    assert remarks[0]["content"] == "The remark."
    assert remarks[0]["metadata"]["remark_at"] == displayed_at


@pytest.mark.asyncio
async def test_work_delivery_uses_the_same_occurrence_on_socket_and_disk(store, monkeypatch):
    import time
    from types import SimpleNamespace

    from core.conversation import sitting
    from core.runtime import foreground_guard, service_access
    from core.understanding.requests_of_her import MET, Request, Step, Try, line_of
    from core.understanding.steps_of_a_promise import DONE, OPEN
    from interface.routes import chat_carrying_out

    events = []
    monkeypatch.setattr(service_access, "resolve_orchestrator",
                        lambda: SimpleNamespace(_publish_telemetry=events.append))
    original = _exchange("e1", "Check my file.", "I will.")
    original["metadata"] = {"work_subject_id": "report"}
    unrelated = _exchange("e2", "Where do tides come from?", "Gravity.")
    chat_memory_state._conversation_log.extend([original, unrelated])
    desk = sitting.DeskConversation(original["session_id"], "owner-a", "e2", time.time())
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", desk)
    request = Request(id="report", conversation=line_of(desk.session_id), said="Check my file.",
                      effect="on_machine", stands=MET, his=True,
                      tries=[Try(time.time(), "file operation checked")],
                      steps=[Step("read the file", stands=DONE, says="Return value: ```"),
                             Step("unrelated stale record", stands=OPEN, says="Not a checked result")])
    await chat_carrying_out.tell_what_it_came_to(request)
    assert not events and not store.get_recent_history(limit=10)

    sitting.record_desk_conversation(sitting.DeskConversation(
        desk.session_id, "owner-a", "e1", desk.delivered_at + 0.01, work_subject_id=request.id,
    ))
    monkeypatch.setattr(foreground_guard, "_ACTIVE", {})
    monkeypatch.setattr(foreground_guard, "_SET_ASIDE", {})
    monkeypatch.setattr(foreground_guard, "_QUIET_UNTIL", time.time() + 120)
    monkeypatch.setattr(foreground_guard, "_LAST_USER_AT", 0.0)
    with foreground_guard.begin_foreground_turn():
        await chat_carrying_out.tell_what_it_came_to(request)
        saved, = store.get_recent_history(limit=10)
        assert not events
        assert saved["metadata"]["work_subject_id"] == request.id
    await chat_carrying_out.tell_what_it_came_to(request)

    remark_id = events[0]["metadata"]["transcript_remark_id"]
    assert events[0]["message"].endswith("\n\n````text\nReturn value: ```\n````")
    assert said_unasked.is_remark_id(remark_id)
    assert store.get_recent_history(limit=10)[-1]["cid"] == f"e1:after:{remark_id}"
    assert len(store.get_recent_history(limit=10)) == 1
    assert store.get_recent_history(limit=10)[-1]["metadata"]["work_subject_id"] == request.id
    assert chat_memory_state._conversation_log[0]["said_after"][0]["id"] == remark_id
    assert "said_after" not in unrelated


@pytest.mark.asyncio
async def test_delayed_work_result_stays_under_its_owner_acknowledgement(store, monkeypatch, tmp_path):
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.conversation import sitting
    from core.runtime import service_access
    from core.understanding import carrying_out
    from core.understanding.requests_of_her import MET, Request, RequestsOfHer, Try, WorkChatAnchor, line_of
    from interface.routes import chat_carrying_out, work

    initial = _exchange("e1", "Check the invoice.", "Queued in Work.")
    later = _exchange("e2", "What drives the tides?", "Gravity.")
    session = initial["session_id"]
    metadata = {"work_subject_id": "invoice-work"}
    store.record_exchange(initial["user"], initial["aura"], cid="e1", session_id=session,
                          principal_id="owner-a", principal_surface="owner", exchange_metadata=metadata)
    store.record_exchange(later["user"], later["aura"], cid="e2", session_id=session,
                          principal_id="owner-a", principal_surface="owner")
    owner = sha256(b"owner-a").hexdigest()
    for candidate in (
        {"exchange_id": "e2", "principal_digest": owner, "work_id": "invoice-work"},
        {"exchange_id": "e1", "principal_digest": sha256(b"other-owner").hexdigest(), "work_id": "invoice-work"},
        {"exchange_id": "e1", "principal_digest": owner, "work_id": "different-work"},
    ):
        assert not store.record_work_notice(
            session_id=session, occurrence_id="a" * 32, text="Wrong target", **candidate,
        )

    ledger = RequestsOfHer(tmp_path / "work.json")
    request = Request(id="invoice-work", said=initial["user"], conversation=line_of(session), effect="document_read",
                      his=True, stands=MET, tries=[Try(1.0, "read and checked")], made={"told": "The invoice was paid."},
                      chat_anchor=WorkChatAnchor(session, owner, "e1"))
    ledger._held[request.id], ledger._loaded = request, True
    await ledger.keep()
    events = []
    monkeypatch.setattr(service_access, "resolve_orchestrator",
                        lambda: SimpleNamespace(_publish_telemetry=events.append))
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", None)
    monkeypatch.setattr(work, "get_requests_of_her", lambda: RequestsOfHer(ledger._where()))
    monkeypatch.setattr(work, "get_workbench", lambda: None)
    monkeypatch.setattr(carrying_out, "take_up_what_was_left", AsyncMock(return_value=[]))
    await work.restore_owner_work()

    chat_memory_state._conversation_log.extend([{**initial, "metadata": metadata}, later])
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION",
                        sitting.DeskConversation(session, "owner-a", "e2", sitting.time.time()))
    await chat_carrying_out.tell_what_it_came_to(request)
    notices = [row for row in store.get_session_history(session) if ":after:" in row["cid"]]
    assert len(notices) == 1 and notices[0]["cid"].startswith("e1:after:")
    assert notices[0]["content"].endswith("The invoice was paid.")
    assert chat_memory_state._conversation_log[0]["said_after"][0]["words"] == notices[0]["content"]
    assert not events and "said_after" not in later


@pytest.mark.asyncio
async def test_generated_work_picture_reaches_only_its_acknowledgement_after_restart(store, monkeypatch, tmp_path):
    from hashlib import sha256
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.cognition import invoking_herself
    from core.conversation import sitting
    from core.runtime import foreground_guard, service_access
    from core.understanding import her_model_between_turns
    from core.understanding.carriers import turning_to_herself as carrier
    from core.understanding.requests_of_her import MET, RequestsOfHer, Step, Try, WorkChatAnchor
    from core.understanding.steps_of_a_promise import DONE, OPEN
    from interface.routes import chat_carrying_out

    entry = _exchange("e1", "Illustrate the garden.", "Queued in Work.")
    url = "/data/generated_images/gen_garden.png"
    session = entry["session_id"]
    ledger = RequestsOfHer(tmp_path / "work.json")
    request = ledger.asked(entry["user"], effect="on_machine", conversation=session)
    request.his = True
    request.chat_anchor = WorkChatAnchor(session, sha256(b"owner-a").hexdigest(), "e1")
    request.tries = [Try(1.0, "render")]
    step = Step("")
    request.steps = [step]
    entry["metadata"] = {"work_subject_id": request.id}
    store.record_exchange(entry["user"], entry["aura"], cid="e1", session_id=session,
                          principal_id="owner-a", principal_surface="owner", exchange_metadata=entry["metadata"])
    chat_memory_state._conversation_log.append(entry)
    monkeypatch.setattr(carrier, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(her_model_between_turns, "nobody_waiting", AsyncMock())
    monkeypatch.setattr(invoking_herself, "came_of", lambda *_: None)

    async def invoke(concern, **_kwargs):
        await concern.begins("image_gen", "read_write_artifacts")
        return SimpleNamespace(way="image_gen", deferral=None, found={
            "ok": True, "type": "image", "effect_verified": True, "url": url,
            "summary": "Illustration saved", "path": "/private/owner/output.png",
        })

    monkeypatch.setattr(invoking_herself, "invoked", invoke)
    await carrier._take(request, step)
    assert step.stands == DONE and step.generated_image == url and url not in step.says
    request.steps.extend([
        Step("retry", stands=OPEN, way="image_gen", generated_image="/data/generated_images/gen_stale.png"),
        Step("read", stands=DONE, way="read", generated_image="/data/generated_images/gen_wrong.png"),
        Step("blocked", stands=DONE, way="image_gen", goes_on_from=[1], says="Invalid dependency",
             generated_image="/data/generated_images/gen_blocked.png"),
    ])
    await ledger.changed(request, stands=MET)
    restored = RequestsOfHer(ledger._where()).get(request.id)
    assert restored.steps[0].generated_image == url
    events = []
    monkeypatch.setattr(service_access, "resolve_orchestrator", lambda: SimpleNamespace(_publish_telemetry=events.append))
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", None)
    await chat_carrying_out.tell_what_it_came_to(restored)
    assert not events
    remark, = entry["said_after"]
    assert remark["generated_images"] == [url]
    monkeypatch.setattr(foreground_guard, "_ACTIVE", {})
    monkeypatch.setattr(foreground_guard, "_SET_ASIDE", {})
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION",
                        sitting.DeskConversation(session, "owner-a", "e1", sitting.time.time(), work_subject_id=request.id))
    await chat_carrying_out.tell_what_it_came_to(restored)
    assert events[0]["metadata"]["generated_images"] == [url]
    assert events[0]["metadata"]["transcript_remark_id"] == remark["id"]
    assert "/private/" not in json.dumps(events)
    assert "Invalid dependency" not in json.dumps(events)
    chat_memory_state._conversation_log.clear()
    store.record_exchange("Another picture", f"![Generated image]({url})", cid="e2", session_id=session,
                          principal_id="owner-a", principal_surface="owner", exchange_metadata={"generated_images": [url]})
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    try:
        first, second = chat_memory_state._load_durable_conversation_exchanges_sync(limit=5, include_terminal_notices=True)
        assert first["said_after_images"] == {remark["id"]: [url]} and "generated_images" not in first
        assert first["said_after_ids"] == [remark["id"]]
        assert second["generated_images"] == [url] and "said_after_images" not in second
        assert url not in str(chat_memory_state._load_durable_conversation_exchanges_sync(limit=5)[0])
    finally:
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
        _CHAT_REQUEST_SURFACE.reset(surface)


@pytest.mark.asyncio
async def test_work_restore_survives_one_notice_write_failure(store, monkeypatch, tmp_path):
    from hashlib import sha256
    from sqlite3 import OperationalError
    from unittest.mock import AsyncMock

    from core.understanding import carrying_out
    from core.understanding.requests_of_her import MET, RequestsOfHer, Try, WorkChatAnchor
    from interface.routes import work

    ledger = RequestsOfHer(tmp_path / "work.json")
    session = _exchange("original", "", "")["session_id"]
    owner = "owner-a"
    digest = sha256(owner.encode()).hexdigest()
    requests = []
    for exchange in ("first", "second"):
        request = ledger.asked(f"Check {exchange}.", effect="document_read", conversation=session)
        request.tries = [Try(1.0, "read and checked")]
        request.stands = MET
        request.chat_anchor = WorkChatAnchor(session, digest, exchange)
        store.record_exchange(request.said, "Queued in Work.", cid=exchange, session_id=session,
                              principal_id=owner, principal_surface="owner",
                              exchange_metadata={"work_subject_id": request.id})
        requests.append(request)
    await ledger.keep()
    monkeypatch.setattr(work, "get_requests_of_her", lambda: RequestsOfHer(ledger._where()))
    monkeypatch.setattr(work, "get_workbench", lambda: None)
    resume = AsyncMock(return_value=[])
    monkeypatch.setattr(carrying_out, "take_up_what_was_left", resume)

    write = store.record_work_notice
    failed = False

    def fail_once(**kwargs):
        nonlocal failed
        if kwargs["work_id"] == requests[0].id and not failed:
            failed = True
            raise OperationalError("database is locked")
        return write(**kwargs)

    def has_result(request):
        anchor = request.chat_anchor
        return store.has_work_result(
            session_id=anchor.session_id, exchange_id=anchor.exchange_id, principal_digest=anchor.principal_digest,
            work_id=request.id,
        )

    monkeypatch.setattr(store, "record_work_notice", fail_once)
    await work.restore_owner_work()
    resume.assert_awaited_once()
    assert not has_result(requests[0])
    assert has_result(requests[1])

    await work.restore_owner_work()
    assert all(has_result(request) for request in requests)
    assert len([row for row in store.get_session_history(session) if ":after:" in row["cid"]]) == 2


def test_exact_work_result_replay_marks_a_legacy_notice(store):
    from hashlib import sha256

    from core.runtime.work_somebody_asked_for import WORK_ORIGIN

    owner = "owner-a"
    digest = sha256(owner.encode()).hexdigest()
    session = _exchange("original", "", "")["session_id"]
    target = {"session_id": session, "exchange_id": "original", "principal_digest": digest, "work_id": "check"}
    store.record_exchange("Check it.", "Queued in Work.", session_id=session, cid="original",
                          principal_id=owner, principal_surface="owner", exchange_metadata={"work_subject_id": "check"})
    occurrence = "a" * 32
    store.record_turn("aura", "Checked.", WORK_ORIGIN, f"original:after:{occurrence}", session,
                      metadata={"work_subject_id": "check", "unasked": True})
    assert not store.has_work_result(**target)
    with pytest.raises(ValueError, match="cid conflict"):
        store.record_work_notice(**target, occurrence_id=occurrence, text="A different result.")
    assert store.record_work_notice(**target, occurrence_id=occurrence, text="Checked.")
    assert store.has_work_result(**target)
    assert not store.has_work_result(**{**target, "principal_digest": sha256(b"other").hexdigest()})
    assert not store.has_work_result(**{**target, "work_id": "another-check"})
    assert len([row for row in store.get_session_history(session) if ":after:" in row["cid"]]) == 1


@pytest.mark.asyncio
async def test_work_notice_remains_visible_without_becoming_dialogue_after_restart(store):
    from core.understanding.her_model_between_turns import ORIGIN

    row = _exchange("e1", "Why are the tides changing?", "The Moon is moving relative to Earth.")
    session = row["session_id"]
    store.record_exchange(row["user"], row["aura"], cid="e1", session_id=session,
                          principal_id="owner-a", principal_surface="owner")
    chat_memory_state._conversation_log.append(row)
    assert await said_unasked.she_said_unasked("An unrelated Work completion.", origin=ORIGIN,
                                              remark_id=said_unasked.new_remark_id())
    assert await said_unasked.she_said_unasked("The Sun also contributes.", origin="ambient",
                                              remark_id=said_unasked.new_remark_id())
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        for restored in (False, True):
            if restored:
                chat_memory_state._conversation_log.clear()
            exchanges = await chat_memory_state._recent_completed_conversation_exchanges(
                current_user_message="Does the Sun matter?", session_id=session, allow_cross_session=False,
            )
            assert exchanges[-1]["said_after"] == ["The Sun also contributes."]
            assert "unrelated Work" not in delivered_exchange_messages(exchanges)[-1]["content"]
        full = chat_memory_state._load_durable_conversation_exchanges_sync(limit=5, session_id=session)
        assert full[-1]["said_after"] == ["An unrelated Work completion.", "The Sun also contributes."]
        assert not full[-1]["work_notices"]
        assert [row["content"] for row in store.get_session_history(session, include_work_notices=False)] == [
            "Why are the tides changing?", "The Moon is moving relative to Earth.", "The Sun also contributes.",
        ]
        assert not store.get_recent_history(limit=1, include_work_notices=False)[0]["origin"] == ORIGIN
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)


@pytest.mark.asyncio
async def test_screen_completion_is_idempotent_under_the_original_work_exchange(store, monkeypatch):
    from core.conversation import sitting
    from core.conversation.action_episode import ActionEpisode
    from core.conversation.our_shared_past import SharedPastScope
    from interface.routes.chat_work_beside import _said

    initial = _exchange("screen-ask", "Read the instrument.", "The reading is in progress.")
    work_id = "desktop:instrument"
    session_id = initial["session_id"]
    principal = initial["principal_id"]
    metadata = {"work_subject_id": work_id}
    store.record_exchange(initial["user"], initial["aura"], cid=initial["id"], session_id=session_id,
                          principal_id=principal, principal_surface="owner", exchange_metadata=metadata)
    monkeypatch.setattr(sitting, "current_desk_conversation", lambda: None)
    scope = SharedPastScope(session_id, principal, "owner", desktop_continuity=True, exchange_id=initial["id"])
    episode = ActionEpisode(
        objective=initial["user"], capability="desktop_task", status="desktop_objective_completed", succeeded=True,
        summary="The gauge settled at 4.", authority_kind="governed_action_episode", authority_proven=True,
    )
    chat_memory_state._conversation_log.append({**initial, "metadata": metadata})
    for _ in range(2):
        assert await _said("The gauge settled at 4.", scope, work_id, action_episode=episode.to_dict())

    notices = [row for row in store.get_session_history(session_id) if ":after:" in row["cid"]]
    assert len(notices) == 1 and notices[0]["cid"].startswith("screen-ask:after:")
    assert notices[0]["content"] == "The gauge settled at 4."
    assert len(store.get_session_history(session_id, include_work_notices=False)) == 2

    principal_token = _CHAT_REQUEST_PRINCIPAL.set(principal)
    surface_token = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        for restored in (False, True):
            if restored:
                chat_memory_state._conversation_log.clear()
            exchanges = await chat_memory_state._recent_completed_conversation_exchanges(
                current_user_message="What was the reading?", session_id=session_id, allow_cross_session=False,
            )
            assert ActionEpisode.from_dict(exchanges[-1]["action_episode"]) == episode
            assert "The gauge settled at 4." not in delivered_exchange_messages(exchanges)[-1]["content"]
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface_token)
        _CHAT_REQUEST_PRINCIPAL.reset(principal_token)


@pytest.mark.asyncio
async def test_delayed_screen_completion_is_restored_after_a_terminal_notice(store, monkeypatch):
    from hashlib import sha256

    from core.conversation import sitting
    from core.conversation.action_episode import ActionEpisode
    from core.conversation.our_shared_past import SharedPastScope
    from core.runtime.chat_delivery_journal import DeliveryState
    from interface.routes import (
        chat_delivery,
        chat_lane_bookkeeping,
        chat_no_reply,
        chat_preflight,
        chat_unasked,
        chat_work_beside,
    )

    initial = _exchange("screen-notice", "Read the instrument.", "", status="pending")
    exchange_id, session = initial["id"], initial["session_id"]
    principal = initial["principal_id"]
    work_id = "desktop:abc123def456"
    identity = {"session_id": session, "principal_id": principal, "principal_surface": "owner"}
    store.record_turn("user", initial["user"], cid=f"{exchange_id}:user", **identity)
    monkeypatch.setattr(chat_preflight, "_conversation_log", chat_memory_state._conversation_log)
    chat_memory_state._conversation_log.append({**initial, "user_persisted": True})
    capture = chat_preflight.TerminalExchangeCapture(exchanges={
        exchange_id: {"session": session, "principal": principal, "surface": "owner", "user": initial["user"]},
    })
    notice = "Screen work is in progress."
    data = {"desktop_result": {"status": chat_work_beside.UNDER_WAY, "work_id": work_id, "ok": True}}
    response = chat_no_reply.no_reply_payload(
        why=notice, status=chat_work_beside.UNDER_WAY, history_exchange_id=exchange_id, data=data,
        live_turn_contract={"semantic_completion_satisfied": False},
    )
    payload = json.loads(response.body)
    assert payload["response_confidence"] == "observed"
    assert payload["response"] == "" and payload["live_turn_contract"]["semantic_completion_satisfied"] is False
    assert chat_delivery._chat_delivery_state_for_response(payload, 200) == DeliveryState.COMPLETED
    assert chat_delivery._chat_delivery_state_for_response(payload, 503) == DeliveryState.FAILED
    assert chat_delivery._chat_delivery_state_for_response({**payload, "data": {}}, 200) == DeliveryState.FAILED
    store.record_turn("user", "A different request.", cid="other:user", **identity)
    store.record_terminal_notice(exchange_id="other", user="A different request.", notice=notice, **identity)
    for turn_id, wrong_work, owner in (
        ("other", work_id, principal), (exchange_id, "desktop:123456abc789", principal),
        (exchange_id, work_id, "another owner"),
    ):
        assert not store.record_work_notice(
            session_id=session, exchange_id=turn_id,
            principal_digest=sha256(owner.encode()).hexdigest(),
            work_id=wrong_work, occurrence_id=said_unasked.new_remark_id(), text="Wrong result.",
        )

    monkeypatch.setattr(sitting, "current_desk_conversation", lambda: None)
    scope = SharedPastScope(session, principal, "owner", desktop_continuity=True, exchange_id=exchange_id)
    episode = ActionEpisode(
        objective=initial["user"], capability="desktop_task", status="desktop_objective_completed",
        succeeded=True, summary="The gauge settled at 4.", authority_kind="governed_action_episode",
        authority_proven=True,
    )
    waiting = asyncio.Event()
    committed = asyncio.Event()
    monkeypatch.setitem(chat_work_beside._WORK_HISTORY_WAITERS, (session, principal, exchange_id, work_id), committed)
    original_keep = chat_unasked.keep_work_result

    async def observe_uncommitted(*args, **kwargs):
        stored = await original_keep(*args, **kwargs)
        if not stored:
            waiting.set()
        return stored

    monkeypatch.setattr(chat_unasked, "keep_work_result", observe_uncommitted)
    async with asyncio.TaskGroup() as tasks:
        result = tasks.create_task(chat_work_beside._said(
            "The gauge settled at 4.", scope, work_id, action_episode=episode.to_dict(),
        ))
        await asyncio.wait_for(waiting.wait(), timeout=3)
        chat_work_beside.note_work_history_committed(session, "another owner", exchange_id, work_id)
        chat_work_beside.note_work_history_committed(session, principal, "other", work_id)
        assert not committed.is_set() and not result.done()
        assert await chat_preflight.finalize_terminal_exchanges(capture, payload)
        assert committed.is_set() and await result
    assert await chat_work_beside._said("The gauge settled at 4.", scope, work_id, action_episode=episode.to_dict())
    live = chat_memory_state._conversation_log[0]
    assert live["unanswered"] and live["aura"] == ""
    assert [remark["words"] for remark in live["said_after"]] == ["The gauge settled at 4."]
    chat_memory_state._conversation_log.clear()
    principal_token = _CHAT_REQUEST_PRINCIPAL.set(principal)
    surface_token = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        restored = chat_memory_state._load_durable_conversation_exchanges_sync(
            limit=5, session_id=session, include_terminal_notices=True,
        )
        result = next(entry for entry in restored if entry["exchange_id"] == exchange_id)
        assert result["unanswered"] and result["notice"] == notice and result["aura"] == ""
        assert result["said_after"] == ["The gauge settled at 4."]
        assert result["said_after_ids"] == [live["said_after"][0]["id"]]
        assert not delivered_exchange_messages(restored)
        evidence = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="What did you observe?", session_id=session, allow_cross_session=False,
            include_unanswered_work=True,
        )
        assert [ActionEpisode.from_dict(entry["action_episode"]) for entry in evidence] == [episode]
        assert not delivered_exchange_messages(evidence)
        assert "notice" not in evidence[0]
        assert await chat_lane_bookkeeping._resolve_action_episode("Did it work?", session_id=session) == episode
        other = _CHAT_REQUEST_PRINCIPAL.set("another owner")
        try:
            outside = await chat_memory_state._recent_completed_conversation_exchanges(
                current_user_message="What did you observe?", session_id=session, allow_cross_session=False,
                include_unanswered_work=True,
            )
            assert outside == []
        finally:
            _CHAT_REQUEST_PRINCIPAL.reset(other)
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface_token)
        _CHAT_REQUEST_PRINCIPAL.reset(principal_token)
