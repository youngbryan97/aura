"""Every terminal route owns the same transcript and its exact public bytes."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import threading
from contextlib import closing, nullcontext

import pytest
from fastapi.responses import JSONResponse

from core.runtime.chat_delivery_journal import ChatDeliveryJournal
from interface.routes import chat, chat_delivery, chat_no_reply, chat_preflight
from tests.test_chat_delivery_journal import _patch_route_identity, _payload, _request


@pytest.mark.asyncio
async def test_desktop_receipt_keeps_its_transcript_epoch_across_replay(custody, monkeypatch):
    journal, writes = custody
    epoch = "epoch-one"
    monkeypatch.setattr(chat_preflight, "_conversation_session_id", lambda host: f"{host}:boot:{epoch}")

    @chat_delivery._paired_chat_response_boundary
    async def handler(*, body, request):
        nonlocal epoch
        principal = chat_preflight._CHAT_REQUEST_PRINCIPAL.set("owner:bryan")
        surface = chat_preflight._CHAT_REQUEST_SURFACE.set("owner")
        try:
            await chat_preflight._begin_logged_exchange(
                body.message, session_id=chat_preflight.admitted_transcript_session(),
            )
        finally:
            chat_preflight._CHAT_REQUEST_SURFACE.reset(surface)
            chat_preflight._CHAT_REQUEST_PRINCIPAL.reset(principal)
        epoch = "epoch-two"
        assert chat_preflight.the_turns_session(body, request) == "127.0.0.1:boot:epoch-one"
        return JSONResponse({"response": "The observed answer.", "status": "ok"})

    body = chat.ChatRequest(message="Keep the original exchange.")
    request = _request("desktop-history-epoch")
    first = _payload(await handler(body=body, request=request))
    replay = _payload(await handler(body=body, request=request))
    write, = writes
    assert first["history_exchange_id"] == replay["history_exchange_id"] == write["exchange_id"]
    assert write["session_id"] == "127.0.0.1:boot:epoch-one"
    identity, _, _ = chat_delivery._chat_delivery_request_contract(request, body, exact_principal="owner:bryan")
    assert identity.session_id == "127.0.0.1"
    assert (await journal.get(identity)).response["history_exchange_id"] == write["exchange_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True])
async def test_committed_exchange_recovers_failed_pending_user_turn(tmp_path, monkeypatch, late):
    from core.conversation.persistence import ConversationPersistence

    path = tmp_path / "conversation.sqlite3"
    persistence = ConversationPersistence(path)
    original = persistence.record_exchange
    release = threading.Event()

    def fail_pending(*args, **kwargs):
        raise sqlite3.OperationalError("pending write unavailable")

    def commit_exchange(*args, **kwargs):
        if late and not release.wait(5):
            raise TimeoutError("the test did not release its writer")
        return original(*args, **kwargs)

    def resolve(name, default=None):
        return persistence if name == "persistence" else default

    monkeypatch.setattr(persistence, "record_turn", fail_pending)
    monkeypatch.setattr(persistence, "record_exchange", commit_exchange)
    monkeypatch.setattr(chat_preflight.ServiceContainer, "get", staticmethod(resolve))
    monkeypatch.setattr(chat_preflight, "_conversation_log", [])
    monkeypatch.setattr(chat_preflight, "_record_unified_transcript_exchange", lambda *args, **kwargs: None)
    exchange_id = await chat_preflight._begin_logged_exchange("Keep the original turn.", session_id="original")
    entry, = chat_preflight._conversation_log
    assert not entry["user_persisted"]
    if late:
        monkeypatch.setattr(chat_preflight, "_DURABLE_CONVERSATION_WRITE_TIMEOUT_S", 0.02)
    try:
        state = await chat_preflight._complete_logged_exchange(
            exchange_id, "Keep the original turn.", "Kept.", record_experience=False,
        )
        assert state == ("pending" if late else "committed")
        assert entry["user_persisted"] is not late
    finally:
        release.set()
        await chat_preflight._drain_durable_conversation_writes()
    assert entry["durability_state"] == entry["user_persistence_state"] == "committed"
    assert entry["user_persisted"] is True
    receipt = chat_preflight._durable_conversation_write_snapshot(f"{exchange_id}:user")
    assert receipt["state"] == "superseded"
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("SELECT role, content FROM turns ORDER BY created_at, rowid").fetchall() == [
            ("user", "Keep the original turn."), ("aura", "Kept."),
        ]


@pytest.mark.asyncio
async def test_late_user_write_failure_cannot_undo_a_committed_exchange(monkeypatch):
    pending = asyncio.get_running_loop().create_future()
    complete = asyncio.get_running_loop().create_future()
    complete.set_result(None)
    entry = {"id": "original", "user_persistence_state": "pending", "user_persisted": False}
    payload = {"content": "already durable"}
    digest = chat_preflight._durable_conversation_payload_sha256(payload)
    user = chat_preflight._DurableConversationWrite("original:user", digest, task=pending)
    exchange = chat_preflight._DurableConversationWrite(
        "original:exchange", "answer-digest", task=complete, covers_user_turn=True,
    )
    monkeypatch.setattr(chat_preflight, "_DURABLE_CONVERSATION_WRITES", {
        record.operation_id: record for record in (user, exchange)
    })
    monkeypatch.setattr(chat_preflight, "_conversation_log", [entry])
    monkeypatch.setattr(chat_preflight, "_schedule_chat_turn_memory_log", lambda: None)

    chat_preflight._settle_durable_conversation_write(exchange.operation_id, complete)
    pending.set_exception(sqlite3.OperationalError("the original write failed after the completed exchange"))
    chat_preflight._settle_durable_conversation_write(user.operation_id, pending)

    assert user.state == "superseded"
    assert entry["user_persistence_state"] == "committed"
    assert entry["user_persisted"] is True
    retry = chat_preflight._start_durable_conversation_write(
        operation_id=user.operation_id, payload=payload, operation=lambda: pytest.fail("duplicate write"),
    )
    assert retry is user and retry.task is None


@pytest.fixture
def custody(tmp_path, monkeypatch):
    journal = ChatDeliveryJournal(tmp_path / "deliveries.sqlite3", poll_interval_s=0.01)
    _patch_route_identity(monkeypatch, journal)
    writes = []

    async def pending(**_kwargs):
        return "committed"

    async def complete(**kwargs):
        writes.append(kwargs)
        return "committed"

    monkeypatch.setattr(chat_preflight, "_persist_pending_conversation_user", pending)
    monkeypatch.setattr(chat_preflight, "_persist_completed_conversation_exchange", complete)
    monkeypatch.setattr(chat_preflight, "_conversation_memory_outbox_available", lambda: True)
    monkeypatch.setattr(chat_preflight, "_record_unified_transcript_exchange", lambda *args, **kwargs: None)
    monkeypatch.setattr(chat_preflight, "_durable_conversation_write_snapshot", lambda _key: None)
    monkeypatch.setattr(chat_preflight, "_conversation_log", [])
    return journal, writes


@pytest.mark.asyncio
@pytest.mark.parametrize("early_return", [False, True])
async def test_only_sealed_bytes_enter_history_even_after_an_early_return(custody, early_return):
    _journal, writes = custody
    exchange_ids = []

    @chat_delivery._paired_chat_response_boundary
    async def handler(*, body, request):
        principal = chat_preflight._CHAT_REQUEST_PRINCIPAL.set("owner:bryan")
        surface = chat_preflight._CHAT_REQUEST_SURFACE.set("owner")
        try:
            exchange_id = await chat_preflight._begin_logged_exchange(body.message, session_id=body.session_id)
        finally:
            chat_preflight._CHAT_REQUEST_SURFACE.reset(surface)
            chat_preflight._CHAT_REQUEST_PRINCIPAL.reset(principal)
        exchange_ids.append(exchange_id)
        if not early_return:
            result = await chat_preflight._complete_logged_exchange(exchange_id, body.message, "The discarded draft.")
            assert result == "pending_terminal_delivery"
        assert writes == []
        return JSONResponse({"response": "The complete public reply.", "status": "full_mind_contract_unproven_served"})

    body = chat.ChatRequest(message="Explain this", session_id="session-1")
    request = _request("terminal-history")
    response = _payload(await handler(body=body, request=request))
    assert len(writes) == 1
    assert writes[0]["aura_response"] == response["response"]
    assert writes[0]["exchange_id"] == response["history_exchange_id"] == exchange_ids[0]
    assert response["history_exchange_id"] != response["turn_id"]
    entry = chat_preflight._conversation_log[0]
    assert entry["status"] == "complete"
    assert entry["aura"] == response["response"]
    assert entry["metadata"]["delivered_response_sha256"] == hashlib.sha256(response["response"].encode()).hexdigest()
    replay = _payload(await handler(body=body, request=request))
    assert replay["history_exchange_id"] == response["history_exchange_id"]
    assert len(writes) == 1
    assert len(chat_preflight._conversation_log) == 1
    assert chat_preflight._TERMINAL_EXCHANGES.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["user", "transport"])
async def test_an_interrupted_turn_keeps_a_runtime_notice_without_learning_it(custody, monkeypatch, stop):
    journal, writes = custody
    entered = asyncio.Event()
    notices = []

    async def persist_notice(exchange_id, session, user, notice, *, binding_reply_to=""):
        notices.append((exchange_id, session, user, notice))
        return "committed"

    monkeypatch.setattr(chat_no_reply, "_persist_terminal_notice", persist_notice)

    @chat_delivery._paired_chat_response_boundary
    async def handler(*, body, request):
        await chat_preflight._begin_logged_exchange(body.message, session_id=body.session_id)
        entered.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            from core.runtime.what_stops_it import current

            if stop == "user":
                assert current().stopping.stopped
                assert current().stopping.why == chat_delivery.USER_CANCEL_REASON
            raise

    body = chat.ChatRequest(message="Think", session_id="session-1")
    request = _request("cancel-history")
    task = asyncio.create_task(handler(body=body, request=request))
    await asyncio.wait_for(entered.wait(), 2)
    identity = next(iter(chat_delivery._executing_deliveries))
    if stop == "user":
        chat_delivery.request_delivery_cancellation(await journal.get(identity))
        response = _payload(await task)
        assert response["status"] == "cancelled_by_user"
    else:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        response = _payload(await handler(body=body, request=request))
        assert response["status"] == "delivery_ambiguous"
        await chat_preflight.reconcile_terminal_history(journal)
    assert response["response"] == "" and response["said_by"] == "runtime"
    assert not writes
    entry, = chat_preflight._conversation_log
    assert entry["status"] == "complete" and entry["unanswered"]
    assert notices == [(entry["id"], "session-1", "Think", response["notice"])]


@pytest.mark.asyncio
async def test_rerouting_reuses_the_admitted_exchange_and_preserves_wire_text(custody):
    _journal, writes = custody

    @chat_delivery._paired_chat_response_boundary
    async def handler(*, body, request):
        first = await chat_preflight._begin_logged_exchange(body.message, session_id=body.session_id)
        second = await chat_preflight._begin_logged_exchange("semantic rewrite", session_id=body.session_id)
        assert first == second
        await chat_preflight._log_exchange("recovery question", "draft", session_id=body.session_id)
        assert len(chat_preflight._conversation_log) == 1
        return JSONResponse({"response": "One public answer."})

    await handler(body=chat.ChatRequest(message="The original question", session_id="session-1"),
                  request=_request("rerouting"))
    assert len(writes) == 1
    assert writes[0]["user_message"] == "The original question"


@pytest.mark.asyncio
async def test_api_ingress_opens_history_before_any_answer_route(custody, monkeypatch):
    _journal, writes = custody
    capture, token = chat_preflight.bind_terminal_exchanges()

    async def answer(body, request):
        assert len(capture.exchanges) == 1
        pending = chat_preflight._conversation_log[0]
        assert pending["user"] == body.message
        assert pending["aura"] == ""
        assert pending["status"] == "pending"
        return JSONResponse({"response": "Early answer."})

    async def unchanged(message, response):
        return response

    monkeypatch.setattr(chat, "_api_chat_turn", answer)
    monkeypatch.setattr(chat, "_apply_recorded_answer", unchanged)
    monkeypatch.setattr(chat, "_bound_http_turn", lambda _: nullcontext(None))
    monkeypatch.setattr(chat, "_mark_http_turn_served", lambda *_, said="": None)
    monkeypatch.setattr(chat._chat_desktop_repair, "_runtime_tool_governance_available", lambda: False)
    try:
        await chat.api_chat.__wrapped__(
            body=chat.ChatRequest(message="An early recovery question", session_id="session-1"),
            request=_request("early-recovery"),
        )
        assert len(capture.exchanges) == 1
        assert writes == []
    finally:
        chat_preflight.reset_terminal_exchanges(token)
