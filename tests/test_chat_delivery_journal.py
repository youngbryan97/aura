from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import stat
from pathlib import Path

import pytest
from fastapi.responses import JSONResponse
from starlette.requests import Request

from core.runtime.chat_delivery_journal import (
    AdmissionKind,
    ChatDeliveryFenceLost,
    ChatDeliveryJournal,
    ChatDeliveryJournalCorruption,
    ChatDeliveryJournalUnavailable,
    DeliveryIdentity,
    DeliveryState,
    canonical_request_hash,
)
import interface.routes.chat_delivery as _chat_delivery
from tests.chat_lane_support import patch_chat_lane


def _identity(
    key: str = "turn-1",
    *,
    principal: str = "owner:bryan",
    session_id: str = "session-1",
) -> DeliveryIdentity:
    return DeliveryIdentity.create(
        principal=principal,
        session_id=session_id,
        idempotency_key=key,
    )


def _request_hash(message: str = "hello") -> str:
    return canonical_request_hash({"message": message})


def _request(
    key: str,
    *,
    path: str = "/api/chat",
    method: str = "POST",
    benchmark: bool = False,
) -> Request:
    headers = [(b"x-idempotency-key", key.encode("ascii"))]
    if benchmark:
        headers.append((b"x-aura-benchmark", b"true"))
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 50123),
            "server": ("127.0.0.1", 8000),
        }
    )


def _payload(response: JSONResponse) -> dict[str, object]:
    decoded = json.loads(bytes(response.body))
    assert isinstance(decoded, dict)
    return decoded


@pytest.fixture
def journal(tmp_path: Path) -> ChatDeliveryJournal:
    return ChatDeliveryJournal(
        tmp_path / "runtime" / "chat.sqlite3",
        stale_after_s=2.0,
        retention_s=60.0,
        abandon_after_s=30.0,
        poll_interval_s=0.01,
    )


def test_initialization_uses_private_filesystem_permissions(tmp_path: Path) -> None:
    path = tmp_path / "private" / "chat.sqlite3"

    ChatDeliveryJournal(path)

    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_existing_malformed_database_fails_closed_without_overwrite(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chat.sqlite3"
    original = b"not-a-sqlite-database"
    path.write_bytes(original)

    with pytest.raises(ChatDeliveryJournalCorruption):
        ChatDeliveryJournal(path)

    assert path.read_bytes() == original


def test_cached_factory_does_not_resolve_away_symlink_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.runtime import chat_delivery_journal as journal_module

    target = tmp_path / "target.sqlite3"
    target.write_bytes(b"")
    link = tmp_path / "chat.sqlite3"
    link.symlink_to(target)
    monkeypatch.setenv("AURA_CHAT_DELIVERY_DB", str(link))
    journal_module.reset_chat_delivery_journals_for_test()

    with pytest.raises(ChatDeliveryJournalCorruption):
        journal_module.get_chat_delivery_journal()


@pytest.mark.parametrize(
    ("principal", "session_id"),
    (
        ("p" * 241, "session"),
        ("principal", "s" * 241),
        ("principal", "session\x00collision"),
    ),
)
def test_identity_rejects_values_that_could_alias_or_poison_storage(
    principal: str,
    session_id: str,
) -> None:
    with pytest.raises(ValueError):
        DeliveryIdentity.create(
            principal=principal,
            session_id=session_id,
            idempotency_key="safe-key",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("stale_after_s", float("nan")),
        ("retention_s", float("inf")),
        ("poll_interval_s", 0.0),
        ("busy_timeout_s", -1.0),
        ("max_rows", True),
    ),
)
def test_invalid_configuration_is_rejected(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    kwargs = {field: value}
    with pytest.raises(ValueError):
        ChatDeliveryJournal(tmp_path / f"{field}.sqlite3", **kwargs)


@pytest.mark.asyncio
async def test_concurrent_same_request_executes_once_then_replays(
    journal: ChatDeliveryJournal,
) -> None:
    identity = _identity()
    digest = _request_hash()
    owner = await journal.reserve(identity, digest, wait_timeout_s=0)
    assert owner.kind is AdmissionKind.EXECUTE

    waiter = asyncio.create_task(journal.reserve(identity, digest, wait_timeout_s=1.0))
    await asyncio.sleep(0.03)
    assert not waiter.done()

    terminal = await journal.finalize(
        owner,
        state=DeliveryState.COMPLETED,
        http_status=200,
        response={"response": "hello", "status": "ok"},
    )
    replay = await waiter

    assert replay.kind is AdmissionKind.REPLAY
    assert replay.record.turn_id == owner.record.turn_id == terminal.turn_id
    assert replay.record.response == {"response": "hello", "status": "ok"}


@pytest.mark.asyncio
async def test_same_key_different_payload_is_rejected_without_wait(
    journal: ChatDeliveryJournal,
) -> None:
    identity = _identity()
    owner = await journal.reserve(identity, _request_hash("first"), wait_timeout_s=0)

    mismatch = await journal.reserve(
        identity,
        _request_hash("different"),
        wait_timeout_s=5.0,
    )

    assert owner.kind is AdmissionKind.EXECUTE
    assert mismatch.kind is AdmissionKind.MISMATCH
    assert mismatch.record.turn_id == owner.record.turn_id


@pytest.mark.asyncio
async def test_same_key_isolated_by_principal_and_session(
    journal: ChatDeliveryJournal,
) -> None:
    digest = _request_hash()
    owner = await journal.reserve(_identity(), digest, wait_timeout_s=0)
    other_principal = await journal.reserve(
        _identity(principal="paired:device-2"),
        digest,
        wait_timeout_s=0,
    )
    other_session = await journal.reserve(
        _identity(session_id="session-2"),
        digest,
        wait_timeout_s=0,
    )

    assert owner.kind is AdmissionKind.EXECUTE
    assert other_principal.kind is AdmissionKind.EXECUTE
    assert other_session.kind is AdmissionKind.EXECUTE
    assert (
        len(
            {
                owner.record.turn_id,
                other_principal.record.turn_id,
                other_session.record.turn_id,
            }
        )
        == 3
    )


@pytest.mark.asyncio
async def test_expired_running_owner_becomes_ambiguous_not_reexecuted(
    tmp_path: Path,
) -> None:
    short = ChatDeliveryJournal(
        tmp_path / "chat.sqlite3",
        stale_after_s=0.05,
        poll_interval_s=0.01,
    )
    identity = _identity()
    digest = _request_hash()
    owner = await short.reserve(identity, digest, wait_timeout_s=0)
    await asyncio.sleep(0.07)

    recovered = await short.reserve(identity, digest, wait_timeout_s=0)

    assert recovered.kind is AdmissionKind.REPLAY
    assert recovered.record.state is DeliveryState.AMBIGUOUS
    assert recovered.record.http_status == 409
    assert recovered.record.response is not None
    assert recovered.record.response["status"] == "delivery_ambiguous"
    with pytest.raises(ChatDeliveryFenceLost):
        await short.finalize(
            owner,
            state=DeliveryState.COMPLETED,
            http_status=200,
            response={"response": "late"},
        )


@pytest.mark.asyncio
async def test_status_read_reconciles_expired_running_owner(
    tmp_path: Path,
) -> None:
    short = ChatDeliveryJournal(
        tmp_path / "chat.sqlite3",
        stale_after_s=0.05,
        poll_interval_s=0.01,
    )
    identity = _identity()
    owner = await short.reserve(identity, _request_hash(), wait_timeout_s=0)
    await asyncio.sleep(0.07)

    status = await short.get(identity)

    assert status is not None
    assert status.state is DeliveryState.AMBIGUOUS
    assert status.turn_id == owner.record.turn_id
    assert status.http_status == 409
    assert "delivery lease" in status.response["notice"]


@pytest.mark.asyncio
async def test_lease_timeout_keeps_retrying_until_the_journal_confirms_ownership_loss(journal, monkeypatch):
    admission = await journal.reserve(_identity(), _request_hash(), wait_timeout_s=0)
    now = admission.record.updated_at
    assert journal._renew_sync(admission, now + 1)
    assert journal._renew_sync(admission, now)
    assert (await journal.get(admission.record.identity)).lease_expires_at == now + 1 + journal.stale_after_s

    journal.stale_after_s = 0.06
    fence_lost = asyncio.Event()
    observations = []

    async def renew(_admission):
        observations.append(fence_lost.is_set())
        if len(observations) == 1:
            raise ChatDeliveryJournalUnavailable("test journal lane timeout")
        return len(observations) == 2

    monkeypatch.setattr(journal, "renew", renew)
    await asyncio.wait_for(_chat_delivery._chat_delivery_heartbeat(journal, admission, fence_lost), timeout=2)
    assert observations == [False, False, False]
    assert fence_lost.is_set()


@pytest.mark.asyncio
async def test_compaction_fences_expired_owner_from_another_turn(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chat.sqlite3"
    short = ChatDeliveryJournal(
        path,
        stale_after_s=0.05,
        abandon_after_s=30.0,
        poll_interval_s=0.01,
    )
    abandoned_identity = _identity("abandoned-turn")
    owner = await short.reserve(
        abandoned_identity,
        _request_hash("abandoned"),
        wait_timeout_s=0,
    )
    await asyncio.sleep(0.07)

    # Make the next unrelated reservation run compaction. The expired running
    # row must be fenced by its lease, not left active until abandon_after_s.
    with contextlib.closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(
                "UPDATE chat_delivery_meta SET value='0' WHERE key='last_compaction_at'"
            )
    unrelated = await short.reserve(
        _identity("unrelated-turn"),
        _request_hash("new request"),
        wait_timeout_s=0,
    )
    recovered = await short.get(abandoned_identity)

    assert unrelated.kind is AdmissionKind.EXECUTE
    assert recovered is not None
    assert recovered.state is DeliveryState.AMBIGUOUS
    assert recovered.http_status == 409
    assert recovered.response is not None
    assert recovered.response["status"] == "delivery_ambiguous"
    with pytest.raises(ChatDeliveryFenceLost):
        await short.finalize(
            owner,
            state=DeliveryState.COMPLETED,
            http_status=200,
            response={"response": "late"},
        )


@pytest.mark.asyncio
async def test_terminal_receipt_survives_journal_recreation(tmp_path: Path) -> None:
    path = tmp_path / "chat.sqlite3"
    first = ChatDeliveryJournal(path)
    identity = _identity()
    digest = _request_hash()
    owner = await first.reserve(identity, digest, wait_timeout_s=0)
    await first.finalize(
        owner,
        state=DeliveryState.COMPLETED,
        http_status=200,
        response={"response": "durable", "status": "ok"},
    )

    second = ChatDeliveryJournal(path)
    replay = await second.reserve(identity, digest, wait_timeout_s=0)

    assert replay.kind is AdmissionKind.REPLAY
    assert replay.record.turn_id == owner.record.turn_id
    assert replay.record.response == {"response": "durable", "status": "ok"}


@pytest.mark.asyncio
async def test_running_progress_is_durable_fenced_and_public(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chat.sqlite3"
    first = ChatDeliveryJournal(path)
    identity = _identity("progress-turn")
    owner = await first.reserve(identity, _request_hash(), wait_timeout_s=0)

    updated = await first.publish_progress(
        owner,
        phase="executing",
        message="Completed the first verified step.",
        details={"steps_completed": 1, "steps_total": 3, "tool": "desktop_task"},
    )

    assert updated.progress_sequence == 1
    assert updated.progress is not None
    assert updated.progress["phase"] == "executing"
    assert updated.progress["details"]["steps_completed"] == 1
    public = updated.public_status()
    assert public["progress"]["message"] == "Completed the first verified step."

    reopened = ChatDeliveryJournal(path)
    durable = await reopened.get(identity)
    assert durable is not None
    assert durable.progress == updated.progress

    await reopened.finalize(
        owner,
        state=DeliveryState.COMPLETED,
        http_status=200,
        response={"response": "done", "status": "ok"},
    )
    with pytest.raises(ChatDeliveryFenceLost):
        await reopened.publish_progress(
            owner,
            phase="executing",
            message="This stale owner must not publish.",
        )


@pytest.mark.asyncio
async def test_generation_progress_keeps_owner_across_callback_contexts(journal) -> None:
    from core.runtime.chat_delivery_progress import (
        bind_chat_delivery_progress,
        capture_generation_progress,
    )

    owner = await journal.reserve(_identity("generation-progress"), _request_hash(), wait_timeout_s=0)
    with bind_chat_delivery_progress(journal, owner):
        report = capture_generation_progress()
    assert report is not None
    assert capture_generation_progress() is None
    await asyncio.to_thread(report, phase="prefill", completed=128, total=256)
    for _ in range(100):
        record = await journal.get(owner.record.identity)
        if record.progress_sequence:
            break
        await asyncio.sleep(0.01)
    assert record.progress["phase"] == "prefill"
    assert record.progress["details"]["completed_tokens"] == 128
    for count in range(129, 256):
        report(phase="prefill", completed=count, total=256)
    await asyncio.sleep(0.05)
    record = await journal.get(owner.record.identity)
    assert record.progress_sequence == 1
    await journal.finalize(owner, state=DeliveryState.COMPLETED, http_status=200,
                           response={"response": "done"})
    report(phase="generating", completed=1)
    await asyncio.sleep(0.05)
    record = await journal.get(owner.record.identity)
    assert record.response == {"response": "done"}
    assert record.progress_sequence == 1


def test_version_one_journal_migrates_progress_columns(tmp_path: Path) -> None:
    path = tmp_path / "chat.sqlite3"
    ChatDeliveryJournal(path)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        with conn:
            conn.execute(
                "UPDATE chat_delivery_meta SET value='1' WHERE key='schema_version'"
            )
            # Simulate the v1 table shape rather than merely relabeling v2.
            conn.execute("ALTER TABLE chat_deliveries DROP COLUMN progress_hash")
            conn.execute("ALTER TABLE chat_deliveries DROP COLUMN progress_json")
            conn.execute("ALTER TABLE chat_deliveries DROP COLUMN progress_at")
            conn.execute("ALTER TABLE chat_deliveries DROP COLUMN progress_sequence")

    migrated = ChatDeliveryJournal(path)
    with contextlib.closing(sqlite3.connect(migrated.db_path)) as conn:
        version = conn.execute(
            "SELECT value FROM chat_delivery_meta WHERE key='schema_version'"
        ).fetchone()
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(chat_deliveries)").fetchall()
        }

    assert version == ("2",)
    assert {
        "progress_sequence",
        "progress_at",
        "progress_json",
        "progress_hash",
    } <= columns


@pytest.mark.asyncio
async def test_tampered_terminal_receipt_fails_closed(
    journal: ChatDeliveryJournal,
) -> None:
    identity = _identity()
    owner = await journal.reserve(identity, _request_hash(), wait_timeout_s=0)
    await journal.finalize(
        owner,
        state=DeliveryState.COMPLETED,
        http_status=200,
        response={"response": "sealed"},
    )
    with contextlib.closing(sqlite3.connect(journal.db_path)) as conn:
        with conn:
            conn.execute(
                "UPDATE chat_deliveries SET response_hash=? WHERE turn_id=?",
                ("0" * 64, owner.record.turn_id),
            )

    with pytest.raises(ChatDeliveryJournalCorruption):
        await journal.get(identity)


@pytest.mark.asyncio
async def test_active_capacity_fails_closed_instead_of_growing_unbounded(
    tmp_path: Path,
) -> None:
    bounded = ChatDeliveryJournal(tmp_path / "chat.sqlite3", max_rows=10)
    digest = _request_hash()
    for index in range(10):
        admission = await bounded.reserve(
            _identity(f"turn-{index}"),
            digest,
            wait_timeout_s=0,
        )
        assert admission.kind is AdmissionKind.EXECUTE

    with pytest.raises(ChatDeliveryJournalUnavailable):
        await bounded.reserve(_identity("turn-overflow"), digest, wait_timeout_s=0)


@pytest.mark.asyncio
async def test_capacity_evicts_oldest_terminal_receipt_before_rejecting_new_work(
    tmp_path: Path,
) -> None:
    bounded = ChatDeliveryJournal(tmp_path / "chat.sqlite3", max_rows=10)
    digest = _request_hash()
    first_identity = _identity("turn-0")
    for index in range(10):
        identity = _identity(f"turn-{index}")
        admission = await bounded.reserve(identity, digest, wait_timeout_s=0)
        await bounded.finalize(
            admission,
            state=DeliveryState.COMPLETED,
            http_status=200,
            response={"response": str(index)},
        )

    replacement = await bounded.reserve(
        _identity("turn-replacement"),
        digest,
        wait_timeout_s=0,
    )

    assert replacement.kind is AdmissionKind.EXECUTE
    assert await bounded.get(first_identity) is None
    with contextlib.closing(sqlite3.connect(bounded.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chat_deliveries").fetchone()[0] == 10


def _patch_route_identity(monkeypatch: pytest.MonkeyPatch, journal: ChatDeliveryJournal) -> None:
    from interface.routes import chat as chat_mod

    patch_chat_lane(monkeypatch, "get_chat_delivery_journal", lambda: journal)
    patch_chat_lane(monkeypatch, "request_access_profile",
        lambda _request: {"surface": "owner", "conversation_only": False},
    )
    monkeypatch.setattr(
        _chat_delivery,
        "_authenticated_chat_principal",
        lambda _request: "owner:bryan",
    )
    monkeypatch.setattr(
        _chat_delivery,
        "_observe_authenticated_chat_turn",
        lambda _request, _body: "owner:bryan",
    )
    monkeypatch.setattr(
        _chat_delivery,
        "_attach_http_chat_delivery_receipt",
        lambda *_args, **_kwargs: None,
    )


@pytest.mark.asyncio
async def test_pending_answer_ack_follows_rendered_terminal_receipt(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.conversation import chat_preflight
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    events: list[str] = []
    monkeypatch.setattr(
        _chat_delivery,
        "_attach_http_chat_delivery_receipt",
        lambda *_args, **_kwargs: events.append("receipt-attached"),
    )
    monkeypatch.setattr(
        chat_preflight,
        "acknowledge_delivery",
        lambda ids, *, delivery_owner, **_kwargs: (
            events.append(f"ack:{delivery_owner}:{','.join(ids)}") or len(ids)
        ),
    )
    monkeypatch.setattr(
        chat_preflight,
        "release_delivery_claims",
        lambda *_args, **_kwargs: events.append("released") or 1,
    )

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        chat_mod._CHAT_PENDING_DELIVERY_CLAIM.set(("turn-owner", ("pending-1",)))
        return JSONResponse({"response": "late answer delivered", "status": "ok"})

    response = await handler(
        body=chat_mod.ChatRequest(message="next", session_id="session-1"),
        request=_request("pending-ack-order"),
    )

    assert response.status_code == 200
    assert events == ["receipt-attached", "ack:turn-owner:pending-1"]


@pytest.mark.asyncio
async def test_pending_answer_claim_released_when_response_receipt_cannot_attach(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.conversation import chat_preflight
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    events: list[str] = []

    def fail_receipt(*_args, **_kwargs) -> None:
        events.append("receipt-failed")
        raise RuntimeError("receipt attachment failed")

    monkeypatch.setattr(_chat_delivery, "_attach_http_chat_delivery_receipt", fail_receipt)
    monkeypatch.setattr(
        chat_preflight,
        "acknowledge_delivery",
        lambda *_args, **_kwargs: events.append("acked") or 1,
    )
    monkeypatch.setattr(
        chat_preflight,
        "release_delivery_claims",
        lambda ids, *, delivery_owner, **_kwargs: (
            events.append(f"released:{delivery_owner}:{','.join(ids)}") or len(ids)
        ),
    )

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        chat_mod._CHAT_PENDING_DELIVERY_CLAIM.set(("turn-owner", ("pending-1",)))
        return JSONResponse({"response": "late answer", "status": "ok"})

    with pytest.raises(RuntimeError, match="receipt attachment failed"):
        await handler(
            body=chat_mod.ChatRequest(message="next", session_id="session-1"),
            request=_request("pending-release-on-failure"),
        )

    assert events == ["receipt-failed", "released:turn-owner:pending-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("surface, committed", [("owner", True), ("paired_device", True), ("owner", False)])
@pytest.mark.parametrize("finished", [True, False])
async def test_desk_context_changes_only_after_local_owner_delivery(monkeypatch, journal, surface, committed, finished):
    from core.conversation import sitting
    from interface.routes import chat as chat_mod, chat_preflight

    patch_chat_lane(monkeypatch, "get_chat_delivery_journal", lambda: journal)
    monkeypatch.setattr(_chat_delivery, "_authenticated_chat_principal", lambda _request: "bryan")
    monkeypatch.setattr(_chat_delivery, "_observe_authenticated_chat_turn", lambda *_args: "bryan")
    monkeypatch.setattr(_chat_delivery, "request_access_profile",
                        lambda _request: {"surface": surface, "conversation_only": surface != "owner"})
    monkeypatch.setattr(_chat_delivery, "request_has_allowed_local_browser_origin", lambda _request: True)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", None)

    async def settle(*_args, **_kwargs):
        return committed

    receipts = []

    async def record(text, **_kwargs):
        receipts.append(text)

    monkeypatch.setattr(chat_preflight, "finalize_terminal_exchanges", settle)
    monkeypatch.setattr(chat_preflight, "_schedule_chat_turn_memory_log", lambda **_kwargs: None)
    monkeypatch.setattr(_chat_delivery, "_record_http_chat_delivery", record)

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        capture = chat_preflight._TERMINAL_EXCHANGES.get()
        capture.primary_exchange_id = "exchange"
        capture.exchanges["exchange"] = {
            "session": body.session_id, "principal": "bryan", "surface": surface, "user": body.message,
        }
        if finished:
            return JSONResponse({"response": "Sent from this conversation.", "status": "ok"})
        return JSONResponse({"response": "", "notice": "No reply formed.", "status": "conversation_unavailable",
                             "said_by": "runtime", "response_confidence": "failed"})

    scope = dict(_request("desk-context").scope)
    scope["headers"] = [*scope["headers"], (b"x-aura-surface", b"desktop-ui")]
    response = await handler(
        body=chat_mod.ChatRequest(message="Next", session_id="desk-session"),
        request=Request(scope),
    )
    assert sitting.current_desk_conversation() is None
    if response.background is not None:
        await response.background()
    active = sitting.current_desk_conversation()
    if surface == "owner" and committed:
        assert active is not None
        assert (active.session_id, active.principal, active.exchange_id) == ("desk-session", "bryan", "exchange")
        assert active.user_message == "Next"
    else:
        assert active is None
    assert receipts == (["Sent from this conversation."] if finished else [])


@pytest.mark.asyncio
async def test_an_older_completion_cannot_replace_a_newer_admitted_desk_turn(monkeypatch, journal):
    from core.conversation import sitting
    from interface.routes import chat as chat_mod, chat_preflight

    patch_chat_lane(monkeypatch, "get_chat_delivery_journal", lambda: journal)
    monkeypatch.setattr(_chat_delivery, "request_access_profile", lambda _: {"surface": "owner", "conversation_only": False})
    monkeypatch.setattr(_chat_delivery, "_authenticated_chat_principal", lambda _request: "bryan")
    monkeypatch.setattr(_chat_delivery, "_observe_authenticated_chat_turn", lambda *_args: "bryan")
    monkeypatch.setattr(_chat_delivery, "request_has_allowed_local_browser_origin", lambda _request: True)
    monkeypatch.setattr(sitting, "_LAST_DESK_CONVERSATION", None)

    async def settle(*_args, **_kwargs):
        return True

    async def record(*_args, **_kwargs):
        return None

    monkeypatch.setattr(chat_preflight, "finalize_terminal_exchanges", settle)
    monkeypatch.setattr(_chat_delivery, "_record_http_chat_delivery", record)
    entered = asyncio.Event()
    release = asyncio.Event()

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        capture = chat_preflight._TERMINAL_EXCHANGES.get()
        capture.primary_exchange_id = body.message
        capture.exchanges[body.message] = {
            "session": body.session_id, "principal": "bryan", "surface": "owner", "user": body.message,
        }
        if body.message == "Older":
            entered.set()
            await release.wait()
            return JSONResponse({"response": "Late answer.", "status": "ok"})
        return JSONResponse({"response": "", "notice": "What topic?", "status": "inquiry_arguments_open",
                             "said_by": "runtime", "awaiting_input": True})

    async def submit(message):
        scope = dict(_request(message).scope)
        scope["headers"] = [*scope["headers"], (b"x-aura-surface", b"desktop-ui")]
        return await handler(body=chat_mod.ChatRequest(message=message, session_id="desk-session"), request=Request(scope))

    first = asyncio.create_task(submit("Older"))
    await asyncio.wait_for(entered.wait(), 2)
    second = await submit("Newer")
    await second.background()
    release.set()
    late = await first
    await late.background()
    assert sitting.current_desk_conversation().exchange_id == "Newer"


@pytest.mark.asyncio
async def test_route_concurrent_duplicate_runs_handler_once(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return JSONResponse({"response": "one", "status": "ok"})

    request = _request("route-race")
    body = chat_mod.ChatRequest(message="hello", session_id="session-1")
    first_task = asyncio.create_task(handler(body=body, request=request))
    await entered.wait()
    second_task = asyncio.create_task(handler(body=body, request=request))
    await asyncio.sleep(0.03)
    assert calls == 1
    release.set()

    first, second = await asyncio.gather(first_task, second_task)
    first_payload = _payload(first)
    second_payload = _payload(second)
    assert calls == 1
    assert first_payload["turn_id"] == second_payload["turn_id"]
    assert first_payload["delivery_replayed"] is False
    assert second_payload["delivery_replayed"] is True


@pytest.mark.asyncio
async def test_route_binds_and_seals_durable_progress(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.runtime.chat_delivery_progress import report_chat_delivery_progress
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        published = await report_chat_delivery_progress(
            phase="executing",
            message="Reading the requested source.",
            details={"source_count": 1},
        )
        assert published is True
        return JSONResponse({"response": "done", "status": "ok"})

    body = chat_mod.ChatRequest(message="read it", session_id="session-1")
    response = await handler(body=body, request=_request("route-progress"))
    record = await journal.get(_identity("route-progress"))

    assert response.status_code == 200
    assert record is not None
    assert record.terminal is True
    assert record.progress_sequence == 3
    assert record.progress is not None
    assert record.progress["phase"] == "finalizing"
    assert record.progress["message"] == "Checking the result and its evidence before replying."


@pytest.mark.asyncio
async def test_route_cancellation_seals_ambiguous_terminal_state(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    entered = asyncio.Event()
    calls = 0

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        nonlocal calls
        calls += 1
        entered.set()
        await asyncio.Event().wait()
        return JSONResponse({"response": "unreachable"})

    request = _request("route-cancel")
    body = chat_mod.ChatRequest(message="act", session_id="session-1")
    task = asyncio.create_task(handler(body=body, request=request))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    replay = await handler(body=body, request=request)
    payload = _payload(replay)
    assert calls == 1
    assert replay.status_code == 409
    assert payload["status"] == "delivery_ambiguous"
    assert payload["delivery_replayed"] is True


@pytest.mark.asyncio
async def test_route_same_key_different_message_returns_409_without_side_effect(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    calls = 0

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        nonlocal calls
        calls += 1
        return JSONResponse({"response": body.message, "status": "ok"})

    request = _request("route-mismatch")
    first = chat_mod.ChatRequest(message="first", session_id="session-1")
    second = chat_mod.ChatRequest(message="second", session_id="session-1")
    assert (await handler(body=first, request=request)).status_code == 200

    mismatch = await handler(body=second, request=request)

    assert mismatch.status_code == 409
    assert _payload(mismatch)["status"] == "idempotency_payload_mismatch"
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second"), [
    ({"attachments": ["document-a"]}, {"attachments": ["document-b"]}),
    ({"pasted": []}, {"pasted": [(0, 4)]}),
    ({}, {"pasted": []}),
])
async def test_retry_key_covers_observed_request_material(monkeypatch, journal, first, second):
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    calls = []

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        calls.append(body)
        return JSONResponse({"response": "Read the request.", "status": "ok"})

    request = _request("material-mismatch")
    base = {"message": "Read this.", "session_id": "session-1"}
    original = chat_mod.ChatRequest(**base, **first)
    changed = chat_mod.ChatRequest(**base, **second)

    assert (await handler(body=original, request=request)).status_code == 200
    replay = await handler(body=original.model_copy(), request=request)
    assert _payload(replay)["delivery_replayed"] is True
    mismatch = await handler(body=changed, request=request)
    assert mismatch.status_code == 409
    assert _payload(mismatch)["status"] == "idempotency_payload_mismatch"
    assert calls == [original]


@pytest.mark.asyncio
async def test_route_delivers_unusable_output_shape_in_band_for_real_chat(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return None

    response = await handler(
        body=chat_mod.ChatRequest(message="hello", session_id="session-1"),
        request=_request("route-invalid-shape"),
    )
    payload = _payload(response)

    assert response.status_code == 200
    assert payload["status"] == "chat_response_format_rejected"
    assert payload["response_confidence"] == "failed"
    assert payload["delivery_state"] == DeliveryState.FAILED.value


@pytest.mark.asyncio
async def test_route_keeps_strict_http_failure_for_benchmark_output_shape(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return None

    response = await handler(
        body=chat_mod.ChatRequest(message="hello", session_id="session-1"),
        request=_request("route-invalid-shape-benchmark", benchmark=True),
    )
    payload = _payload(response)

    assert response.status_code == 500
    assert payload["status"] == "chat_response_format_rejected"
    assert payload["delivery_state"] == DeliveryState.FAILED.value


@pytest.mark.asyncio
async def test_route_strips_malformed_affordance_control_before_journaling(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return JSONResponse(
            {
                "response": (
                    'I can show that. ⟦affordance:show_sketch prompt="an orca" Done.'
                ),
                "status": "ok",
                "response_confidence": "high",
                "live_turn_contract": {
                    "answer_delivery_proven": True,
                    "certification_complete": True,
                    "authentic_cognitive_reply": True,
                    "authored_generation_source_proven": True,
                    "authored_answer_completion_proven": True,
                    "final_requested_output_contract_evaluated": True,
                    "final_requested_output_contract_satisfied": True,
                    "final_requested_output_contract_proven": True,
                    "model_native_output": True,
                    "final_text_authorship": "model_native",
                    "post_generation_repair_applied": False,
                    "deterministic_repair_applied": False,
                    "authorship_replacement_applied": False,
                    "unreceipted_runtime_replacement": False,
                    "full_mind_missing_proofs": [],
                },
            }
        )

    body = chat_mod.ChatRequest(message="show me", session_id="session-1")
    request = _request("route-malformed-affordance")
    response = await handler(body=body, request=request)
    payload = _payload(response)

    assert response.status_code == 200
    assert payload["response"] == "I can show that. Done."
    assert payload["status"] == "chat_affordance_control_sanitized"
    assert payload["response_confidence"] == "degraded"
    contract = payload["live_turn_contract"]
    assert contract["answer_delivery_proven"] is False
    assert contract["certification_complete"] is False
    assert contract["authored_generation_source_proven"] is False
    assert contract["final_requested_output_contract_proven"] is False
    assert contract["model_native_output"] is False
    assert contract["final_text_authorship"] == "delivery_boundary_rewrite"
    assert contract["authorship_replacement_applied"] is True
    assert contract["unreceipted_runtime_replacement"] is True
    assert contract["delivery_payload_mutated_after_proof"] is True
    assert "delivery_bytes_changed_after_proof" in contract["full_mind_missing_proofs"]
    assert contract["pre_mutation_response_sha256"] != contract[
        "delivered_response_sha256"
    ]

    replay = await handler(body=body, request=request)
    replay_payload = _payload(replay)
    assert replay_payload["response"] == "I can show that. Done."
    assert "affordance:" not in str(replay_payload).lower()


@pytest.mark.asyncio
async def test_route_fails_in_band_when_affordance_visibility_cannot_be_verified(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.cognition import expressive_affordances
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)

    def fail_sanitization(_text: str):
        raise RuntimeError("sanitizer unavailable")

    monkeypatch.setattr(
        expressive_affordances,
        "sanitize_affordance_control_syntax",
        fail_sanitization,
    )

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return JSONResponse(
            {
                "response": "Draft ⟦affordance:show_sketch prompt=orca⟧",
                "status": "ok",
                "response_confidence": "high",
            }
        )

    response = await handler(
        body=chat_mod.ChatRequest(message="show me", session_id="session-1"),
        request=_request("route-affordance-sanitizer-failed"),
    )
    payload = _payload(response)

    assert response.status_code == 200
    assert payload["status"] == "chat_affordance_visibility_unavailable"
    assert payload["response_confidence"] == "failed"
    assert "affordance:" not in str(payload).lower()
    assert payload["delivery_state"] == DeliveryState.FAILED.value


@pytest.mark.asyncio
async def test_route_settles_surface_with_the_actual_sanitized_payload(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.conversation import surface_delivery
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    delivered: list[str] = []
    monkeypatch.setattr(
        surface_delivery,
        "note_route_delivered",
        lambda text, **_identity: delivered.append(text),
    )

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return JSONResponse(
            {
                "response": "Visible ⟦affordance:unknown target=private⟧ answer",
                "status": "ok",
            }
        )

    response = await handler(
        body=chat_mod.ChatRequest(message="show me", session_id="session-1"),
        request=_request("route-surface-settled"),
    )
    payload = _payload(response)

    assert payload["response"] == "Visible answer"
    assert delivered == [payload["response"]]


@pytest.mark.asyncio
async def test_a_sealed_no_reply_releases_the_wait_but_fences_that_turn(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.conversation import surface_delivery
    from core.conversation.runtime_notice import no_reply_fields
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    scope = {}

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        scope.update(conversation_id=body.session_id, turn_id=chat_mod._CHAT_DELIVERY_TURN_ID.get())
        surface_delivery.note_turn_started(**scope)
        assert surface_delivery.route_answer_supersedes("Independent speech.")
        return JSONResponse({"status": "stopped", **no_reply_fields("A draft was unavailable.")})

    response = await handler(
        body=chat_mod.ChatRequest(message="hello", session_id="session-1"),
        request=_request("route-unanswered-settled"),
    )

    assert _payload(response)["delivery_state"] == DeliveryState.FAILED.value
    assert not surface_delivery.route_answer_supersedes("Independent speech.")
    assert not surface_delivery.route_answer_supersedes("Independent speech.", conversation_id=scope["conversation_id"])
    assert surface_delivery.route_answer_supersedes("Late draft.", **scope)
    assert not surface_delivery.route_answer_supersedes("Late draft.", answering=False, **scope)


def test_a_pending_notice_cannot_settle_an_open_turn():
    from core.conversation import surface_delivery
    from interface.routes.chat import ChatRequest

    turn_id = "pending-test"
    session_id = "session-1"
    surface_delivery.note_turn_started(conversation_id=session_id, turn_id=turn_id)
    response = JSONResponse(
        {"response": "Still waiting for the active turn.", "delivery_state": DeliveryState.RUNNING.value},
        status_code=202,
        headers={"X-Aura-Turn-ID": turn_id},
    )
    _chat_delivery._note_chat_surface_delivery_response(
        response, request=None, body=ChatRequest(message="hello", session_id=session_id),
    )
    assert surface_delivery.route_answer_supersedes("Independent speech.")


@pytest.mark.asyncio
async def test_session_health_counts_sealed_replies_and_no_replies_without_counting_replays(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.container import ServiceContainer
    from core.conversation.runtime_notice import no_reply_fields
    from core.session.session_guardian import SessionGuardian
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    guardian = SessionGuardian()
    peek = ServiceContainer.peek
    monkeypatch.setattr(
        ServiceContainer, "peek",
        staticmethod(lambda name, default=None: guardian if name == "session_guardian" else peek(name, default)),
    )
    receipts = iter([
        JSONResponse({"status": "ok", "response": "An answer."}),
        JSONResponse({"status": "stopped", **no_reply_fields("No supported draft.")}),
        _chat_delivery._user_cancelled_response(),
    ])

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return next(receipts)

    body = chat_mod.ChatRequest(message="hello", session_id="session-1")
    assert guardian.observe_health().score is None
    await handler(body=body, request=_request("health-reply"))
    observed = guardian.observe_health()
    assert observed.score == 1.0 and observed.sampled_at is not None
    await handler(body=body, request=_request("health-reply"))
    assert guardian.observe_health() is observed
    await handler(body=body, request=_request("health-no-reply"))
    observed = guardian.observe_health()
    assert observed.score == 0.5
    await handler(body=body, request=_request("health-cancelled"))
    assert guardian.observe_health() is observed
    assert guardian.get_status()["sealed_delivery_health"]["sample_count"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_paired_chat_keeps_terminal_notices_out_of_auras_voice(monkeypatch, journal, raises):
    from core.conversation.runtime_notice import no_reply_fields
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    patch_chat_lane(monkeypatch, "request_access_profile",
                    lambda _request: {"surface": "paired_device", "conversation_only": True})
    notice = no_reply_fields("A draft was held back.", held="A result is available.")

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        if raises:
            raise RuntimeError("private exception detail")
        return JSONResponse({"status": "stopped", "internal_evidence": "private", **notice})

    body = chat_mod.ChatRequest(message="hello", session_id="session-1")
    first = _payload(await handler(body=body, request=_request("paired-health")))
    replay = _payload(await handler(body=body, request=_request("paired-health")))
    for payload in (first, replay):
        assert payload["response"] == ""
        assert payload["said_by"] == "runtime"
        assert payload["delivery_state"] == DeliveryState.FAILED.value
        assert payload["notice"] == (
            "The chat execution failed before an answer formed." if raises else notice["notice"]
        )
        assert "internal_evidence" not in payload and "error_type" not in payload


@pytest.mark.asyncio
async def test_a_runtime_notice_without_an_explicit_exchange_id_reuses_the_sealed_turn(
    monkeypatch, journal, tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat, chat_no_reply, chat_preflight
    from interface.routes.chat_common import _CHAT_REQUEST_PRINCIPAL, _CHAT_REQUEST_SURFACE

    _patch_route_identity(monkeypatch, journal)
    transcript = ConversationPersistence(tmp_path / "notice-custody.db")
    monkeypatch.setattr(
        chat_preflight.ServiceContainer, "get",
        lambda name, default=None: transcript if name == "persistence" else default,
    )

    async def emit(*_args, **_kwargs):
        return None

    monkeypatch.setattr(chat, "_emit_chat_output_receipt", emit)
    user = "Estimate the test's duration."
    notice = "What interval should Aura use?"
    key = "notice-custody"

    @chat._paired_chat_response_boundary
    async def handler(*, body, request):
        principal = _CHAT_REQUEST_PRINCIPAL.set("owner:bryan")
        surface = _CHAT_REQUEST_SURFACE.set("owner")
        session = chat_preflight._CHAT_REQUEST_SESSION.set(body.session_id)
        try:
            await chat_preflight._begin_logged_exchange(body.message, session_id=body.session_id)
            return await chat_no_reply.no_reply_response(
                user_message=body.message, status="operation_arguments_open", why=notice,
                awaiting_input=True, binding_continuation={"missing": ["interval"]},
            )
        finally:
            chat_preflight._CHAT_REQUEST_SESSION.reset(session)
            _CHAT_REQUEST_SURFACE.reset(surface)
            _CHAT_REQUEST_PRINCIPAL.reset(principal)

    body = chat.ChatRequest(message=user, session_id="session-1")
    first = _payload(await handler(body=body, request=_request(key)))
    replay = _payload(await handler(body=body, request=_request(key)))
    assert first["history_exchange_id"] == replay["history_exchange_id"]
    assert first["notice"] == replay["notice"] == notice
    assert first["response"] == replay["response"] == ""
    [stored] = transcript.get_session_history(
        "session-1", principal_id="owner:bryan", principal_surface="owner", include_terminal_notices=True,
    )
    assert stored["role"] == "user" and stored["content"] == user
    assert stored["cid"] == f"{first['history_exchange_id']}:user"
    assert stored["terminal_notice"] == notice and stored["binding_reply_to"] == key


@pytest.mark.asyncio
async def test_route_settles_surface_after_terminal_receipt_substitution(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from core.conversation import surface_delivery
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    delivered: list[str] = []
    monkeypatch.setattr(
        surface_delivery,
        "note_route_delivered",
        lambda text, **_identity: delivered.append(text),
    )

    async def fail_terminal_receipt(*_args, **_kwargs):
        raise ChatDeliveryJournalUnavailable("terminal receipt unavailable")

    monkeypatch.setattr(_chat_delivery, "_finalize_chat_delivery", fail_terminal_receipt)

    @chat_mod._paired_chat_response_boundary
    async def handler(*, body, request):
        return JSONResponse({"response": "draft that must be withheld", "status": "ok"})

    response = await handler(
        body=chat_mod.ChatRequest(message="hello", session_id="session-1"),
        request=_request("route-terminal-substitution"),
    )
    payload = _payload(response)

    assert response.status_code == 503
    assert payload["status"] == "chat_delivery_terminal_unsealed"
    assert delivered == [payload["response"]]
    assert delivered != ["draft that must be withheld"]


def test_request_contract_binds_method_and_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from interface.routes import chat as chat_mod

    patch_chat_lane(monkeypatch, "request_access_profile",
        lambda _request: {"surface": "owner", "conversation_only": False},
    )
    body = chat_mod.ChatRequest(message="hello", session_id="session-1")
    _, chat_hash, _ = chat_mod._chat_delivery_request_contract(
        _request("same-key", path="/api/chat"),
        body,
        exact_principal="owner:bryan",
    )
    _, regenerate_hash, _ = chat_mod._chat_delivery_request_contract(
        _request("same-key", path="/api/chat/regenerate"),
        body,
        exact_principal="owner:bryan",
    )

    assert chat_hash != regenerate_hash


@pytest.mark.asyncio
async def test_authenticated_status_endpoint_returns_terminal_result(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    identity = _identity("status-key")
    owner = await journal.reserve(identity, _request_hash(), wait_timeout_s=0)
    terminal = await journal.finalize(
        owner,
        state=DeliveryState.COMPLETED,
        http_status=200,
        response={"response": "recovered", "status": "ok"},
    )

    response = await chat_mod.api_chat_delivery_status(
        "status-key",
        _request("ignored", method="GET"),
        session_id="session-1",
    )
    payload = _payload(response)

    assert response.status_code == 200
    assert payload["turn_id"] == terminal.turn_id
    assert payload["result"] == {"response": "recovered", "status": "ok"}


@pytest.mark.asyncio
async def test_authenticated_status_endpoint_returns_live_progress(
    monkeypatch: pytest.MonkeyPatch,
    journal: ChatDeliveryJournal,
) -> None:
    from interface.routes import chat as chat_mod

    _patch_route_identity(monkeypatch, journal)
    identity = _identity("status-progress")
    owner = await journal.reserve(identity, _request_hash(), wait_timeout_s=0)
    await journal.publish_progress(
        owner,
        phase="verifying",
        message="Checking two effect receipts.",
        details={"receipts": 2},
    )

    response = await chat_mod.api_chat_delivery_status(
        "status-progress",
        _request("ignored", method="GET"),
        session_id="session-1",
    )
    payload = _payload(response)

    assert response.status_code == 202
    assert payload["terminal"] is False
    assert payload["progress"]["phase"] == "verifying"
    assert payload["progress"]["details"] == {"receipts": 2}


@pytest.mark.asyncio
async def test_a_turn_left_running_by_a_process_that_is_gone_is_settled_without_waiting_out_its_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LIVE 2026-10-09 after a restart the chat said "reconciling the current turn" for the three minutes of the dead
    process's last lease, and nothing typed in that time was sent."""
    import core.runtime.chat_delivery_journal as journal_module

    journal = ChatDeliveryJournal(tmp_path / "runtime" / "chat.sqlite3", stale_after_s=180.0)
    owner = await journal.reserve(_identity(), _request_hash(), wait_timeout_s=0)
    assert owner.may_execute
    began = owner.record.updated_at
    # Heard from after this process began: a live owner, whose lease stands.
    monkeypatch.setattr(journal_module, "_THIS_PROCESS_BEGAN", began - 1.0)
    monkeypatch.setattr(journal_module.time, "time", lambda: began + 30.0)
    assert (await journal.get(_identity())).state is DeliveryState.RUNNING
    # Last heard from before this process began, and unheard for longer than a live owner goes between heartbeats.
    monkeypatch.setattr(journal_module, "_THIS_PROCESS_BEGAN", began + 1.0)
    monkeypatch.setattr(journal_module.time, "time", lambda: began + 10.0)
    assert (await journal.get(_identity())).state is DeliveryState.RUNNING
    monkeypatch.setattr(journal_module.time, "time", lambda: began + 30.0)
    settled = await journal.get(_identity())
    assert settled.state is DeliveryState.AMBIGUOUS and settled.terminal
    assert settled.response["response"] == "" and settled.response["said_by"] == "runtime"
    assert "restarted" in settled.response["notice"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, surface, running",
    [
        ({"X-Aura-Ephemeral-Memory": "true"}, "owner", None),
        ({"X-Aura-Benchmark-Instance": "bench-prior"}, "owner", "bench-current"),
        ({"X-Aura-Benchmark-Instance": "bench-current"}, "paired_device", "bench-current"),
    ],
)
async def test_probe_mismatch_is_refused_before_reserving_any_live_delivery(monkeypatch, headers, surface, running):
    from types import SimpleNamespace

    from core.runtime import state_ownership
    from interface.routes import chat as chat_mod

    monkeypatch.setattr(
        _chat_delivery, "request_access_profile",
        lambda _: {"surface": surface, "conversation_only": surface != "owner"},
    )
    monkeypatch.setattr(state_ownership, "sandboxed_benchmark_instance", lambda: running)

    def unexpected_journal():
        raise AssertionError("a mismatched probe reached the delivery journal")

    monkeypatch.setattr(_chat_delivery, "get_chat_delivery_journal", unexpected_journal)

    @_chat_delivery._paired_chat_response_boundary
    async def handler(*, body, request):
        raise AssertionError("a mismatched probe entered thinking")

    response = await handler(
        body=chat_mod.ChatRequest(message="A benchmark fixture"),
        request=SimpleNamespace(headers=headers),
    )
    assert response.status_code == 409
    assert b"isolated_benchmark_required" in response.body


@pytest.mark.asyncio
async def test_effect_continuation_is_consumed_once_and_survives_reopen(journal):
    original_admission = await journal.reserve(_identity("open"), _request_hash("request"))
    original = await journal.finalize(
        original_admission,
        state=DeliveryState.COMPLETED,
        http_status=200,
        response={"awaiting_input": True},
    )
    first = await journal.reserve(_identity("first"), _request_hash("answer"))
    second = await journal.reserve(_identity("second"), _request_hash("another answer"))
    isolated = await journal.reserve(
        _identity("third", session_id="other-session"), _request_hash("answer"),
    )
    effect = _request_hash("validated effect")
    contenders = [first, second]
    results = await asyncio.gather(*(journal.claim_continued_effect(original, reply, effect) for reply in contenders))
    assert sum(results) == 1
    accepted = contenders[results.index(True)]
    assert not await journal.claim_continued_effect(original, isolated, effect)

    reopened = ChatDeliveryJournal(journal.db_path)
    assert not await reopened.claim_continued_effect(original, accepted, effect)
    assert not await reopened.claim_continued_effect(original, contenders[results.index(False)], effect)
    await reopened.finalize(
        accepted, state=DeliveryState.AWAITING_APPROVAL, http_status=200,
        response={"approval": {"required": True}},
    )
    new = await reopened.reserve(
        accepted.record.identity, accepted.record.request_hash, approval_resume_token=accepted.record.turn_id,
    )
    assert new.record.generation > accepted.record.generation
    assert not await reopened.claim_continued_effect(original, new, _request_hash("changed effect"))
    assert await reopened.claim_continued_effect(original, new, effect)
    assert not await reopened.claim_continued_effect(original, new, effect)


@pytest.mark.asyncio
async def test_private_control_only_draft_keeps_the_checked_owner_reply_in_the_journal(monkeypatch, journal):
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, record_complete_runtime_answer
    from interface.routes import chat as chat_mod, chat_preflight

    _patch_route_identity(monkeypatch, journal)
    calls = []

    async def observed_body(body, _request):
        calls.append(body.message)
        record_complete_runtime_answer(CompleteRuntimeAnswer(
            body.message, "2343", "native_integer_math", "computed",
        ))
        return JSONResponse({"response": "⟦affordance:show_sketch prompt=orca⟧", "status": "ok"})

    async def committed(*_args, **_kwargs):
        return "committed"

    async def no_receipt(*_args, **_kwargs):
        pass

    monkeypatch.setattr(chat_mod, "_api_chat_turn", observed_body)
    monkeypatch.setattr(chat_mod, "_emit_chat_output_receipt", no_receipt)
    monkeypatch.setattr(chat_mod, "read_ahead_of_the_next_turn", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(chat_preflight, "_persist_pending_conversation_user", committed)
    monkeypatch.setattr(chat_preflight, "_persist_completed_conversation_exchange", committed)
    request = _request("route-private-control-recovery")
    body = chat_mod.ChatRequest(message="What is 71 times 33?", session_id="session-1")

    delivered = _payload(await chat_mod.api_chat(body=body, request=request))
    replayed = _payload(await chat_mod.api_chat(body=body, request=request))
    assert delivered["response"] == replayed["response"] == "2343"
    assert delivered["delivery_state"] == replayed["delivery_state"] == "completed"
    assert delivered["turn_id"] == replayed["turn_id"]
    assert replayed["delivery_replayed"] and calls == [body.message]
