import asyncio
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from starlette.requests import Request

from core.container import ServiceContainer
from core.conversation.persistence import ConversationPersistence
from core.runtime.shared_read import SharedRead
from interface.routes import chat_history, chat_memory_state
from interface.routes.chat_common import _CHAT_REQUEST_PRINCIPAL, _CHAT_REQUEST_SURFACE


@pytest.fixture
def history_store(monkeypatch, tmp_path):
    store = ConversationPersistence(tmp_path / "history.db")
    original = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda key, default=None: store if key == "persistence" else original(key, default=default)
    ))
    monkeypatch.setattr(chat_memory_state, "_conversation_log", [])
    monkeypatch.setattr(chat_memory_state, "_durable_history_reads", SharedRead())
    monkeypatch.setattr(chat_history.chat_delivery, "_authenticated_chat_principal", lambda request: "owner-a")
    return store


def owner_request():
    return Request({"type": "http", "scheme": "http", "path": "/api/ui/bootstrap",
                    "query_string": b"", "client": ("127.0.0.1", 1234),
                    "server": ("127.0.0.1", 8000), "headers": [(b"host", b"127.0.0.1:8000")]})


DESKTOP = "127.0.0.1:deadbeef:deadbeef"


def record(store, cid, user="same question", answer="same answer", *, principal="owner-a", surface="owner", session=DESKTOP):
    store.record_exchange(user, answer, session_id=session, cid=cid,
                          principal_id=principal, principal_surface=surface)


async def test_previous_reply_survives_restart_and_excludes_replies_completed_after_admission(history_store):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.language.what_a_word_names import noun_senses_of_kind
    from interface.routes import chat_preflight

    if noun_senses_of_kind("answer", "reply") is None:
        pytest.skip("local WordNet ontology unavailable")
    new_session = "127.0.0.1:deadbeef:cafebabe"
    question = "What answer did you give me immediately before this message?"
    record(history_store, "earlier-epoch", answer="The reply that was already visible.")
    record(history_store, "different-owner", principal="owner-b", session="127.0.0.1:abcdef01:aaaa5555",
           answer="Another owner's reply.")
    cutoff = time.time()
    record(history_store, "too-late", session=new_session, answer="A reply after the question was admitted.")
    chat_memory_state._conversation_log.append({
        "id": "late-in-memory", "session_id": new_session, "status": "complete",
        "timestamp": str(cutoff - 1), "completed_at": str(cutoff + 1), "user": "still working",
        "aura": "Another reply completed after admission.", "principal_id": "owner-a", "principal_surface": "owner",
    })
    principal_token = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface_token = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        with bind_shared_past_scope(SharedPastScope(new_session, "owner-a", "owner", True, cutoff)):
            answer = await chat_preflight._read_previous_transcript_reply(question)
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface_token)
        _CHAT_REQUEST_PRINCIPAL.reset(principal_token)
    assert answer is not None
    assert answer.text == "My previous reply was:\n\nThe reply that was already visible."


async def test_transcript_as_of_admission_keeps_the_reply_revision_visible_then(history_store):
    original = "Earlier wording"
    replacement = "Replacement after admission"
    digest = hashlib.sha256(original.encode()).hexdigest()
    record(history_store, "revision-as-of", answer=original)
    cutoff = time.time()
    history_store.replace_aura_turn(
        exchange_id="revision-as-of", replacement_content=replacement, session_id=DESKTOP,
        expected_revision=1, expected_content_sha256=digest, principal_id="owner-a", principal_surface="owner",
    )
    chat_memory_state._conversation_log.append({
        "id": "revision-as-of", "session_id": DESKTOP, "status": "complete", "revision": 2,
        "timestamp": str(cutoff - 2), "completed_at": str(cutoff - 1), "regenerated": True,
        "regenerated_at": str(cutoff + 1), "user": "same question", "aura": replacement,
        "principal_id": "owner-a", "principal_surface": "owner",
    })
    for read in (history_store.get_recent_history, lambda **kwargs: history_store.get_session_history(DESKTOP, **kwargs)):
        [past] = [row for row in read(before=cutoff) if row["role"] == "aura"]
        [now] = [row for row in read() if row["role"] == "aura"]
        assert (past["content"], past["revision"], past["content_sha256"]) == (original, 1, digest)
        assert (now["content"], now["revision"]) == (replacement, 2)

    [answer] = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message="What did you say?", session_id=DESKTOP, limit=1, allow_cross_session=False, before=cutoff,
    )
    assert answer["exchange_id"] == "revision-as-of"
    assert answer["aura"] == original


async def test_recent_exchange_read_uses_the_admitted_principal_time_and_conversation(history_store):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    record(history_store, "visible")
    record(history_store, "different-principal", principal="owner-b", session="127.0.0.1:deadbeef:cafebabe")
    record(history_store, "another-transcript", session="another-transcript")
    admitted = time.time()
    record(history_store, "after-admission")
    scope = SharedPastScope(DESKTOP, "owner-a", "owner", desktop_continuity=False, admitted_at=admitted)
    with bind_shared_past_scope(scope):
        assert await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="What did you say?", session_id="another-transcript",
        ) == []
        assert await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="What did you say?", desktop_host="127.0.0.1",
        ) == []
        [exchange] = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="What did you say?", before=time.time(),
        )
        assert exchange["exchange_id"] == "visible"


@pytest.mark.asyncio
async def test_bootstrap_restores_full_exchange_and_original_identity(history_store):
    answer = "A complete answer.\n\n" + "Still part of the answer. " * 100
    record(history_store, "saved", answer=answer)
    record(history_store, "other-owner", principal="owner-b", session="other-owner-session")
    previous = (_CHAT_REQUEST_PRINCIPAL.get(), _CHAT_REQUEST_SURFACE.get())
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert len(rows) == 1
    assert rows[0]["id"] == "saved"
    assert rows[0]["aura"] == answer.strip()
    assert rows[0]["timestamp"]
    assert rows[0]["status"] == "complete"
    assert "aura_runtime_stamp" not in rows[0]
    assert "action_episode" not in rows[0]
    assert (_CHAT_REQUEST_PRINCIPAL.get(), _CHAT_REQUEST_SURFACE.get()) == previous


@pytest.mark.asyncio
@pytest.mark.parametrize("resumable", (False, True))
async def test_a_replayed_terminal_notice_restores_the_original_user_message(history_store, monkeypatch, resumable):
    from interface.routes import chat_preflight

    exchange_id = "held-operation" if resumable else "unanswered"
    history_store.record_turn("user", "What did you try?", session_id=DESKTOP, cid=f"{exchange_id}:user",
                              principal_id="owner-a", principal_surface="owner")
    history_store.record_turn("user", "A pending follow-up", session_id=DESKTOP, cid="pending:user",
                              principal_id="owner-a", principal_surface="owner")
    monkeypatch.setattr(chat_preflight, "_conversation_log", chat_memory_state._conversation_log)
    capture = chat_preflight.TerminalExchangeCapture({exchange_id: {
        "session": DESKTOP, "principal": "owner-a", "surface": "owner", "user": "What did you try?",
    }})
    payload = {"response": "", "notice": "No reply formed for that message.", "said_by": "runtime"}
    if resumable:
        payload.update(awaiting_input=True, binding_continuation={"operation": "estimate"}, idempotency_key="reply-key")
    wrong_principal = _CHAT_REQUEST_PRINCIPAL.set("owner-b")
    try:
        assert await chat_preflight.finalize_terminal_exchanges(capture, payload)
        assert _CHAT_REQUEST_PRINCIPAL.get() == "owner-b"
    finally:
        _CHAT_REQUEST_PRINCIPAL.reset(wrong_principal)
    chat_memory_state._conversation_log.clear()

    row, = await chat_history.recent_ui_conversation(owner_request())
    assert row["id"] == exchange_id and row["user"] == "What did you try?"
    assert row["aura"] == "" and row["unanswered"] is True and row["notice"] == payload["notice"]
    assert row.get("binding_reply_to") == ("reply-key" if resumable else None)
    assert await chat_memory_state._load_durable_conversation_exchanges(limit=10, session_id=DESKTOP) == []


@pytest.mark.asyncio
async def test_identical_text_in_distinct_turns_survives_but_live_ids_do_not_duplicate(history_store):
    record(history_store, "first")
    record(history_store, "second")
    chat_memory_state._conversation_log.extend([
        {"id": "second", "session_id": DESKTOP, "user": "same question", "aura": "same answer", "status": "complete"},
        {"id": "third", "session_id": DESKTOP, "user": "pending question", "aura": "", "status": "running"},
    ])
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert [row["id"] for row in rows] == ["first", "second", "third"]
    assert rows[-1]["status"] == "running"
    again = await chat_history.recent_ui_conversation(owner_request())
    assert again == rows


@pytest.mark.asyncio
async def test_a_durable_reply_newer_than_a_live_exchange_survives_the_visible_window(history_store):
    for number in range(3):
        record(history_store, f"saved-{number}", user=f"Question {number}", answer=f"Reply {number}")
    chat_memory_state._conversation_log.append({
        "id": "older-running", "session_id": DESKTOP, "user": "Still running",
        "timestamp": "2000-01-01T00:00:00Z", "status": "running",
    })
    rows = await chat_history.recent_ui_conversation(owner_request(), limit=3)
    assert [row["id"] for row in rows] == ["saved-0", "saved-1", "saved-2"], rows
    assert [(row["id"], row["aura"]) for row in rows] == [
        (f"saved-{number}", f"Reply {number}") for number in range(3)
    ]
    assert not any("opened_at" in row for row in rows)


@pytest.mark.asyncio
async def test_recent_recall_merges_live_and_durable_exchanges_by_opening_time(history_store):
    for number in range(3):
        record(history_store, f"saved-{number}", user=f"Question {number}", answer=f"Reply {number}")
    chat_memory_state._conversation_log.append({
        "id": "older-recovery", "session_id": DESKTOP, "user": "Earlier question", "aura": "Later recovery",
        "timestamp": "2000-01-01T00:00:00Z", "completed_at": "2090-01-01T00:00:00Z",
        "status": "complete", "principal_id": "owner-a", "principal_surface": "owner",
    })
    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        recalled = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="Explain your last reply.", session_id=DESKTOP, limit=3,
            allow_cross_session=False,
        )
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
    assert [item["exchange_id"] for item in recalled] == ["saved-0", "saved-1", "saved-2"]


@pytest.mark.asyncio
async def test_paired_restore_never_reads_another_principal_or_session(history_store, monkeypatch):
    monkeypatch.setattr(chat_history, "request_access_profile", lambda request: {
        "surface": "paired_device", "conversation_only": True,
    })
    monkeypatch.setattr(chat_history, "paired_device_session_id", lambda request: "paired-a")
    for cid, principal, surface, session in [
        ("allowed", "owner-a", "paired_device", "paired-a"),
        ("different-principal", "owner-b", "paired_device", "other-principal-session"),
        ("owner-surface", "owner-a", "owner", "owner-session"),
        ("different-session", "owner-a", "paired_device", "paired-b"),
    ]:
        record(history_store, cid, principal=principal, surface=surface, session=session)
    chat_memory_state._conversation_log.extend([
        {"id": "wrong-live-principal", "session_id": "paired-a", "principal_id": "owner-b", "principal_surface": "paired_device", "user": "private"},
        {"id": "wrong-live-surface", "session_id": "paired-a", "principal_id": "owner-a", "principal_surface": "owner", "user": "private"},
    ])
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert [row["id"] for row in rows] == ["allowed"]


@pytest.mark.asyncio
async def test_completion_during_disk_read_uses_newest_live_state(history_store, monkeypatch):
    chat_memory_state._conversation_log.append({"id": "active", "session_id": DESKTOP, "user": "question", "aura": "", "status": "running"})

    async def read(**kwargs):
        await asyncio.sleep(0)
        chat_memory_state._conversation_log[0].update(aura="complete answer", status="complete")
        return chat_memory_state.ConversationHistorySnapshot(
            [{"exchange_id": "active", "user": "question", "aura": "old answer"}], "ready",
        )

    monkeypatch.setattr(chat_memory_state, "_read_durable_conversation_history", read)
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert len(rows) == 1
    assert rows[0]["aura"] == "complete answer"


@pytest.mark.asyncio
@pytest.mark.parametrize("unanswered", [False, True])
async def test_a_stale_live_bubble_cannot_hide_a_durable_terminal_turn(history_store, unanswered):
    current = {"id": "recovered", "session_id": DESKTOP, "user": "Original question", "status": "pending"}
    principal = {"principal_id": "owner-a", "principal_surface": "owner"}
    chat_memory_state._conversation_log.append(current)
    if unanswered:
        history_store.record_turn(
            "user", current["user"], session_id=DESKTOP, cid="recovered:user", **principal,
        )
        history_store.record_terminal_notice(
            session_id=DESKTOP, exchange_id="recovered", user=current["user"],
            notice="Which interval should Aura use?", binding_reply_to="continue-recovered", **principal,
        )
    else:
        record(history_store, "recovered", user=current["user"], answer="It took four seconds.")

    [recovered] = await chat_history.recent_ui_conversation(owner_request(), limit=1)
    assert recovered["id"] == "recovered" and recovered["status"] == "complete"
    if unanswered:
        assert recovered["notice"] == "Which interval should Aura use?"
        assert recovered["binding_reply_to"] == "continue-recovered"
    else:
        assert recovered["aura"] == "It took four seconds."
    assert current["status"] == "pending"


@pytest.mark.asyncio
async def test_full_live_window_needs_no_disk_read(history_store, monkeypatch):
    count = chat_history.UI_CONVERSATION_EXCHANGES + 5
    chat_memory_state._conversation_log.extend(
        {"id": str(i), "session_id": DESKTOP, "user": "question", "aura": "answer", "status": "complete"}
        for i in range(count)
    )

    async def forbidden(**kwargs):
        pytest.fail("a full live window should not read older disk history")

    monkeypatch.setattr(chat_memory_state, "_read_durable_conversation_history", forbidden)
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert [row["id"] for row in rows] == [str(i) for i in range(5, count)]


@pytest.mark.asyncio
async def test_display_restores_one_hundred_exchanges_across_session_boundaries(history_store):
    for i in range(105):
        record(history_store, str(i), session=f"127.0.0.1:deadbeef:{i:08x}")
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert [row["id"] for row in rows] == [str(i) for i in range(5, 105)]
    # Display history must not enlarge the model's admission window.
    from core.conversation.delivered_history import VISIBLE_CONVERSATION_EXCHANGES
    assert VISIBLE_CONVERSATION_EXCHANGES == 40


@pytest.mark.asyncio
async def test_cancellation_restores_request_identity(history_store, monkeypatch):
    previous = (_CHAT_REQUEST_PRINCIPAL.get(), _CHAT_REQUEST_SURFACE.get())

    async def interrupted(**kwargs):
        assert _CHAT_REQUEST_PRINCIPAL.get() == "owner-a"
        raise asyncio.CancelledError

    monkeypatch.setattr(chat_memory_state, "_read_durable_conversation_history", interrupted)
    with pytest.raises(asyncio.CancelledError):
        await chat_history.recent_ui_conversation(owner_request())
    assert (_CHAT_REQUEST_PRINCIPAL.get(), _CHAT_REQUEST_SURFACE.get()) == previous


@pytest.mark.asyncio
async def test_real_bootstrap_route_uses_the_durable_reader(history_store, service_container):
    from interface.routes.system import api_ui_bootstrap

    record(history_store, "route-saved", user="before restart", answer="still here")
    response = await api_ui_bootstrap(request=owner_request())
    conversation = json.loads(response.body)["conversation"]
    assert conversation["history_status"] == "ready"
    rows = conversation["recent"]
    assert [(row["id"], row["aura"]) for row in rows] == [("route-saved", "still here")]


@pytest.mark.asyncio
@pytest.mark.parametrize("paired", [False, True])
async def test_history_restores_scoped_rows_while_default_executor_is_occupied(
    history_store, monkeypatch, paired,
):
    surface = "paired_device" if paired else "owner"
    session = "paired-a" if paired else DESKTOP
    if paired:
        monkeypatch.setattr(chat_history, "request_access_profile", lambda request: {
            "surface": surface, "conversation_only": True,
        })
        monkeypatch.setattr(chat_history, "paired_device_session_id", lambda request: session)
    record(history_store, "visible", surface=surface, session=session)
    record(history_store, "private", principal="owner-b", session="private-session")
    loop = asyncio.get_running_loop()
    original_pool = loop._default_executor
    pool = ThreadPoolExecutor(max_workers=1)
    release = threading.Event()
    started = threading.Event()

    def occupy_default_worker():
        started.set()
        release.wait(5)

    loop.set_default_executor(pool)
    pending = loop.run_in_executor(None, occupy_default_worker)
    try:
        while not started.is_set():
            await asyncio.sleep(0)
        rows = await chat_history.recent_ui_conversation(owner_request())
        assert [row["id"] for row in rows] == ["visible"]
        assert not release.is_set()
    finally:
        release.set()
        await pending
        loop._default_executor = original_pool
        pool.shutdown(wait=True, cancel_futures=True)


@pytest.mark.asyncio
async def test_timed_out_history_read_is_delivered_on_the_next_poll(history_store, monkeypatch):
    record(history_store, "saved", user="before reboot", answer="still here")
    record(history_store, "private", principal="owner-b", session="private-session")
    chat_memory_state._conversation_log.append({
        "id": "live", "session_id": DESKTOP, "user": "question", "aura": "answer",
        "principal_id": "owner-a", "principal_surface": "owner",
    })
    original = chat_memory_state._load_durable_conversation_exchanges_sync
    release = threading.Event()
    finished = threading.Event()
    calls = []

    def slow_read(**kwargs):
        calls.append((_CHAT_REQUEST_PRINCIPAL.get(), _CHAT_REQUEST_SURFACE.get()))
        assert release.wait(5)
        try:
            return original(**kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(chat_memory_state, "_load_durable_conversation_exchanges_sync", slow_read)
    monkeypatch.setattr(chat_memory_state, "_DURABLE_CONVERSATION_CONTEXT_TIMEOUT_S", 0.01)
    try:
        for _ in range(2):
            partial = await chat_history.ui_conversation_snapshot(owner_request())
            assert partial.status == "loading"
            assert [row["id"] for row in partial.exchanges] == ["live"]
        assert calls == [("owner-a", "owner")]
    finally:
        release.set()
    async with asyncio.timeout(5):
        while not finished.is_set():
            await asyncio.sleep(0.001)
    snapshot = await chat_history.ui_conversation_snapshot(owner_request())
    assert snapshot.status == "ready"
    assert [(row["id"], row["aura"]) for row in snapshot.exchanges] == [
        ("saved", "still here"), ("live", "answer"),
    ]
    assert calls == [("owner-a", "owner")]


@pytest.mark.asyncio
async def test_history_cache_updates_after_a_new_exchange_and_regeneration(history_store):
    record(history_store, "first", answer="first answer")
    assert [row["id"] for row in await chat_history.recent_ui_conversation(owner_request())] == ["first"]
    record(history_store, "second", answer="superseded answer")
    rows = await chat_history.recent_ui_conversation(owner_request())
    assert {row["id"] for row in rows} == {"first", "second"}

    receipt = history_store.replace_aura_turn(
        exchange_id="second", replacement_content="updated answer",
        expected_revision=1, expected_content_sha256=hashlib.sha256(b"superseded answer").hexdigest(),
        session_id=DESKTOP, principal_id="owner-a", principal_surface="owner",
    )
    rows = await chat_history.recent_ui_conversation(owner_request())
    newest = next(row for row in rows if row["id"] == "second")
    assert newest["aura"] == "updated answer"
    assert receipt["revision"] == 2


@pytest.mark.asyncio
async def test_a_commit_during_history_read_requires_a_current_snapshot(history_store, monkeypatch):
    record(history_store, "first")
    original = chat_memory_state._load_durable_conversation_exchanges_sync
    loop = asyncio.get_running_loop()
    snapshot_taken = asyncio.Event()
    release = threading.Event()
    calls = 0

    def snapshot(**kwargs):
        nonlocal calls
        rows = original(**kwargs)
        calls += 1
        if calls == 1:
            loop.call_soon_threadsafe(snapshot_taken.set)
            assert release.wait(3)
        return rows

    monkeypatch.setattr(chat_memory_state, "_load_durable_conversation_exchanges_sync", snapshot)
    pending = asyncio.create_task(chat_history.recent_ui_conversation(owner_request()))
    try:
        await asyncio.wait_for(snapshot_taken.wait(), timeout=1.0)
        record(history_store, "second", user="next question")
        release.set()
        rows = await pending
        assert {row["id"] for row in rows} == {"first", "second"}
        assert calls == 2
    finally:
        release.set()
        await pending


@pytest.mark.asyncio
async def test_same_owner_automation_session_stays_out_of_desktop_transcript_and_context(history_store):
    record(history_store, "desktop", user="human")
    record(history_store, "voice", user="spoken", session="127.0.0.1")
    record(history_store, "probe", user="automation", session="probe-run")
    chat_memory_state._conversation_log.append({
        "id": "live-probe", "session_id": "probe-run", "user": "automation", "status": "complete",
    })
    assert [row["id"] for row in await chat_history.recent_ui_conversation(owner_request())] == ["desktop", "voice"]

    principal = _CHAT_REQUEST_PRINCIPAL.set("owner-a")
    surface = _CHAT_REQUEST_SURFACE.set("owner")
    try:
        desktop = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="next", session_id=DESKTOP,
        )
        explicit = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message="next", session_id="probe-run",
        )
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface)
        _CHAT_REQUEST_PRINCIPAL.reset(principal)
    assert [row["exchange_id"] for row in desktop] == ["desktop", "voice"]
    assert {row["exchange_id"] for row in explicit} == {"probe", "live-probe"}


@pytest.mark.asyncio
async def test_memory_recall_preserves_the_same_transcript_boundary(monkeypatch):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    class Memory:
        async def search(self, _query, **scope):
            assert scope["conversation_session_id"] == DESKTOP
            assert scope["desktop_transcript_host"] == "127.0.0.1"
            assert scope["principal_id"] == "owner-a"
            return [
                {"content": "probe result", "metadata": {"session_id": "another-chat"}},
                {"content": "unknown transcript", "metadata": {"conversation_lane": True}},
                {"content": "recorded earlier chat", "metadata": {"session_id": "127.0.0.1:aaaaaaaa:bbbbbbbb"}},
                {"content": "shared fact", "metadata": {"source": "reference"}},
            ]

    original = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda key, default=None: Memory() if key == "memory_facade" else original(key, default=default)
    ))
    scope = SharedPastScope(DESKTOP, "owner-a", "owner", desktop_continuity=True)
    with bind_shared_past_scope(scope):
        assert await chat_memory_state._recall_durable_conversation_snippets("what did we talk about?") == [
            "recorded earlier chat", "shared fact",
        ]
        assert await chat_memory_state._recall_durable_conversation_snippets(
            "what happened?", session_id="another-chat",
        ) == []
