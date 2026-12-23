"""Work at the screen outlives the turn that asked for it (interface/routes/chat_work_beside.py).

LIVE 19 December 2026 a second message in the chat ended a game ninety seconds in, before her first move. Nothing here
touches a screen or a model: the work is a coroutine that waits to be told it is done.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.language.what_she_is_asked_to_do import asks_to_end
from core.runtime import work_somebody_asked_for
from core.runtime.a_word_in import a_word_in, the_work_here
from interface.routes import chat_work_beside as beside
from interface.routes.chat_delivery import FOREGROUND_PREEMPT_REASON

ASKED = "Play a game of chess against Stockfish in En Croissant, as White."
SAY_COMPLETION = beside._said
OWNER_SCOPE = SharedPastScope("screen-conversation", "owner:one", "owner", exchange_id="first-exchange")


@pytest.fixture(autouse=True)
def told(monkeypatch):
    """What was said in the conversation after the turn; her words are the record she was handed."""
    said: list[str] = []

    async def say(words, scope, work_id, *, action_episode=None):
        said.append(words)
        return True

    monkeypatch.setattr(beside, "_said", say)
    beside._NOW.clear()
    with bind_shared_past_scope(OWNER_SCOPE):
        yield said
    beside._NOW.clear()


async def _as_it_is(result):
    return {"ok": True, "status": "desktop_objective_completed", "response": result,
            "result": {"ok": True, "steps_requested": 1, "steps_completed": 1,
                       "receipts": [{"action": "read_screen_text", "ok": True, "effect_verified": True,
                                     "effect_evidence": f"observed={result}", "result": {"text": result}}]}}


async def _until(so, *, within_s=5.0):
    async with asyncio.timeout(within_s):
        while not so():
            await asyncio.sleep(0.01)


async def test_what_ends_while_the_turn_waits_is_answered_in_the_turn(told):
    async def short():
        return "The note is written."

    answer = await beside.carried_out("Write a note", short, _as_it_is, waits_s=5)
    assert answer["response"] == "The note is written."
    assert beside.under_way() is None and told == []
    assert not work_somebody_asked_for.under_way()


async def test_work_that_outlives_the_turn_goes_on_and_what_it_came_to_is_told(told):
    ends, kept = asyncio.Event(), []

    async def game():
        the_work_here().says("I go first.")
        await ends.wait()
        return "It was a draw."

    async def came_to(answer):
        kept.append(answer["response"])

    answer = await beside.carried_out(ASKED, game, _as_it_is, came_to=came_to, waits_s=0.05)
    assert answer["status"] == beside.UNDER_WAY and answer["response"] == "I go first."
    assert beside.under_way() is not None and work_somebody_asked_for.under_way()
    assert "I go first." in beside.what_i_am_in_the_middle_of("How's it going?")
    assert told == []

    ends.set()
    await _until(lambda: told)
    assert told == ["It was a draw."] == kept
    assert beside.under_way() is None and beside.what_i_am_in_the_middle_of() == ""
    assert not work_somebody_asked_for.under_way()


async def test_screen_progress_uses_only_the_undertaking_that_owns_it(told, monkeypatch):
    from core.agency import what_she_is_doing as doing

    monkeypatch.setattr(doing, "_current", None)
    monkeypatch.setattr(doing, "_last", None)
    monkeypatch.setattr(doing, "_publish", lambda *args, **kwargs: None)
    ends = asyncio.Event()

    async def game():
        doing.taking_on(ASKED, where="owner's game")
        doing.getting_somewhere("the first move was confirmed")
        await ends.wait()
        return "It was a draw."

    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)
    try:
        assert "the first move was confirmed" in beside.what_i_am_in_the_middle_of()
        doing.taking_on("unrelated work", where="another surface")
        doing.getting_somewhere("this observation belongs elsewhere")
        assert "this observation belongs elsewhere" not in beside.what_i_am_in_the_middle_of()
    finally:
        ends.set()
        await _until(lambda: told)


async def test_a_newer_message_takes_the_turn_and_not_the_work(told):
    ends = asyncio.Event()

    async def game():
        await ends.wait()
        return "It was a draw."

    turn = asyncio.create_task(beside.carried_out(ASKED, game, _as_it_is, waits_s=60))
    await _until(lambda: beside._NOW)
    turn.cancel(FOREGROUND_PREEMPT_REASON)
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert beside.under_way() is not None
    ends.set()
    await _until(lambda: told)
    assert told == ["It was a draw."]


async def test_cancelling_the_turn_that_still_waits_ends_the_work(told):
    ended = asyncio.Event()

    async def game():
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    turn = asyncio.create_task(beside.carried_out(ASKED, game, _as_it_is, waits_s=60))
    await _until(lambda: beside._NOW)
    turn.cancel("chat_delivery_cancelled_by_user")
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert ended.is_set() and beside.under_way() is None and told == []


async def test_asked_to_stop_she_stops_at_her_next_step_and_talk_leaves_her_to_it(told):
    steps = []

    async def game():
        while not (await a_word_in(hears=False)).stopped:
            steps.append(1)
            await asyncio.sleep(0.01)
        return "stopped"

    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)
    assert await beside.end_if_asked("How's the game going?") == ""
    assert beside.under_way() is not None
    assert await beside.end_if_asked("You can stop playing now.")
    assert beside.under_way() is None and steps
    await asyncio.sleep(0.05)
    assert told == []  # the turn that stopped it says so


async def test_work_that_reaches_no_step_is_ended_where_it_is(told, monkeypatch):
    monkeypatch.setattr(beside, "ENDS_ITSELF_S", 0.05)

    async def game():
        await asyncio.Event().wait()

    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)
    assert await beside.end_if_asked("stop")
    assert beside.under_way() is None


async def test_told_to_stop_she_has_stopped_before_the_turn_is_made_ready(told, monkeypatch):
    """LIVE 21 December 2026: "Stop the game." was read 16 s after it was typed, and she had played another move."""
    put_away = asyncio.Event()

    async def game():
        the_work_here().ends_where_it_is = True
        try:
            await asyncio.Event().wait()
        finally:
            await put_away.wait()

    monkeypatch.setattr(beside, "ENDS_ITSELF_S", 0.2)
    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)
    began = time.monotonic()
    await beside.end_at_once_if_asked("How's the game going?")
    assert beside.under_way() is not None
    await beside.end_at_once_if_asked("Stop the game.")
    assert beside.under_way() is None and "it has not ended" not in beside.what_i_am_in_the_middle_of()
    assert beside.screen_is_occupied(), "it is still putting away what it learned"
    assert await beside.end_if_asked("Stop the game.") == ASKED, "and the turn says what it was that they stopped"
    assert time.monotonic() - began < 2.0
    assert await beside.end_if_asked("Stop the game.") == "", "once"
    letting_go = asyncio.create_task(beside.let_go_of())
    await asyncio.sleep(0.02)
    assert not letting_go.done()
    put_away.set()
    await letting_go
    assert not beside.screen_is_occupied() and told == []


async def test_only_what_was_told_to_stop_is_waited_for(told):
    async def game():
        await asyncio.Event().wait()

    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)
    async with asyncio.timeout(0.5):
        await beside.let_go_of()
    assert beside.under_way() is not None


async def test_another_request_for_the_screen_does_not_take_her_off_it(told, monkeypatch):
    from interface.routes import chat_carrying_out, chat_desktop_objective
    from interface.routes.chat_desktop_objective_gates import _lifted_run_desktop_objective_tracked

    ends, began, read = asyncio.Event(), [], []

    async def game():
        await ends.wait()
        return "It was a draw."

    async def would_begin(*args, **kwargs):
        began.append(args)

    monkeypatch.setattr(chat_desktop_objective, "_execute_desktop_objective_from_chat", would_begin)
    monkeypatch.setattr(chat_carrying_out, "read_from_her_record", lambda said, found: read.append(found))
    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)

    state = {"attempted": False, "result": None}
    for _door in range(2):
        answer = await _lifted_run_desktop_objective_tracked(
            "Open Notes", cognitive_reply="", _desktop_exec_state=state, conversation_only_surface=False,
            pending_exchange_id=None)
    assert began == [] and answer is None and state["attempted"]
    assert read and read[0]["begun"] is False
    assert beside.under_way() is not None
    ends.set()
    await _until(lambda: told)


@pytest.mark.parametrize("other", [
    SharedPastScope("another-conversation", OWNER_SCOPE.principal_id, "owner"),
    SharedPastScope(OWNER_SCOPE.session_id, "owner:two", "owner"),
    SharedPastScope(OWNER_SCOPE.session_id, OWNER_SCOPE.principal_id, "paired"),
])
async def test_other_conversations_cannot_read_or_stop_screen_work(other, told, monkeypatch):
    from interface.routes import chat_carrying_out
    from interface.routes.chat_desktop_objective_gates import _lifted_run_desktop_objective_tracked

    ends, read = asyncio.Event(), []

    async def game():
        the_work_here().says("an owner-only observation")
        await ends.wait()
        return "It was a draw."

    monkeypatch.setattr(chat_carrying_out, "read_from_her_record", lambda said, found: read.append(found))
    await beside.carried_out(ASKED, game, _as_it_is, waits_s=0.05)
    try:
        with bind_shared_past_scope(other):
            assert beside.screen_is_occupied()
            assert beside.what_i_am_in_the_middle_of() == ""
            assert await beside.end_if_asked("Stop playing") == ""
            state = {}
            answer = await _lifted_run_desktop_objective_tracked(
                "Open Notes", cognitive_reply="", _desktop_exec_state=state, conversation_only_surface=False,
                pending_exchange_id=None,
            )
            assert answer["status"] == beside.HANDS_FULL
            assert answer["result"] == {"ok": False, "status": beside.HANDS_FULL}
            assert read == [{"begun": False, "why": "the screen is already in use"}]
        assert beside.under_way() is not None
        assert "an owner-only observation" in beside.what_i_am_in_the_middle_of()
    finally:
        ends.set()
        await _until(lambda: told)


@pytest.mark.parametrize("case", ["same", "different-session", "different-principal", "write-failed", "changed-in-write"])
async def test_detached_completion_stays_with_its_asking_exchange(case, monkeypatch):
    from core.conversation import sitting
    from core.runtime import foreground_guard, service_access
    from interface.routes import chat_unasked

    session_id = "127.0.0.1:1234abcd:5678efab"
    scope = SharedPastScope(session_id, "owner:one", "owner", desktop_continuity=True, exchange_id="asking-exchange")
    desk = sitting.DeskConversation(session_id, scope.principal_id, "newer-exchange", time.time())
    foreign = replace(desk, session_id="other-session") if case != "different-principal" else replace(
        desk, principal="owner:two",
    )
    active = foreign if case in {"different-session", "different-principal"} else desk
    prompts, published = [], []

    async def write(anchor, work_id, words, remark_id, *, action_episode=None):
        nonlocal active
        prompts.append(anchor)
        assert work_id == "desktop:work"
        assert anchor.belongs_to(scope.principal_id)
        if case == "changed-in-write":
            active = foreign
        return case != "write-failed"

    monkeypatch.setattr(sitting, "current_desk_conversation", lambda: active)
    monkeypatch.setattr(chat_unasked, "keep_work_result", write)
    monkeypatch.setattr(foreground_guard, "foreground_activity_reason", lambda **_: "")
    monkeypatch.setattr(service_access, "resolve_orchestrator", lambda: SimpleNamespace(
        _publish_telemetry=published.append,
    ))

    kept = await SAY_COMPLETION("It was a draw.", scope, "desktop:work")

    assert len(prompts) == (3 if case == "write-failed" else 1)
    assert prompts[0].exchange_id == scope.exchange_id and prompts[0].session_id == scope.session_id
    assert kept is (case != "write-failed")
    if case == "same":
        assert published[0]["metadata"]["transcript_exchange_id"] == scope.exchange_id
        assert published[0]["conversation_id"] == scope.session_id
    else:
        assert published == []


@pytest.mark.parametrize("late_commit", [True, False])
async def test_reopens_a_finished_screen_result_waiting_for_its_durable_exchange(tmp_path, monkeypatch, late_commit):
    from core.container import ServiceContainer
    from core.conversation.persistence import ConversationPersistence
    from core.understanding import workbench
    from core.understanding.workbench import AT_THE_SCREEN, Workbench

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(beside, "WORK_HISTORY_WAIT_S", 0.01)
    session, exchange = "127.0.0.1:1234abcd:5678efab", "open-work-exchange"
    scope = SharedPastScope(session, "owner:one", "owner", desktop_continuity=True, exchange_id=exchange)
    work_id = "desktop:retained-report"
    bench_file = tmp_path / "workbench.json"
    bench = Workbench(bench_file)
    work = bench.begin(work_id, "Compare reports", AT_THE_SCREEN)
    work.happened("completion", words="Found three matching entries.", status="desktop_objective_completed")
    work.finished("done")
    monkeypatch.setattr(workbench, "_BENCH", bench)
    store = ConversationPersistence(tmp_path / "chat.db")
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: store if name == "persistence" else default,
    ))

    assert not await SAY_COMPLETION("Found three matching entries.", scope, work_id)
    original, retry = Workbench(bench_file), Workbench(bench_file)
    for reopened in (original, retry):
        reopened.load()
        saved = reopened.get(work_id)
        assert saved.result_to_deliver is not None
        assert "result_to_deliver" not in saved.seen()
    monkeypatch.setattr(workbench, "_BENCH", original)
    await beside.restore_desktop_work_results()
    notice = original.get(work_id).result_to_deliver
    assert notice is not None
    assert not store.has_work_result(session_id=session, exchange_id=exchange,
                                     principal_digest=notice.anchor.principal_digest, work_id=work_id)

    # The acknowledgment can commit after the screen worker has arrived
    # at its result. Reopen the store as a later process would.
    store.record_exchange(
        "Compare reports.", "Working on it.", session_id=session, cid=exchange, principal_id=scope.principal_id,
        principal_surface="owner", exchange_metadata={"work_subject_id": work_id},
    )
    store = ConversationPersistence(tmp_path / "chat.db")
    if late_commit:
        from unittest.mock import AsyncMock

        publish = AsyncMock()
        monkeypatch.setattr(beside, "_publish_result", publish)
        await beside._deliver_after_late_history(session, "wrong", exchange, work_id)
        await beside._deliver_after_late_history("other", scope.principal_id, exchange, work_id)
        await beside._deliver_after_late_history(session, scope.principal_id, "other", work_id)
        assert original.get(work_id).result_to_deliver is notice
        for _ in range(2):
            beside.note_work_history_committed(session, scope.principal_id, exchange, work_id)
        await _until(lambda: publish.await_count)
        publish.assert_awaited_once_with(notice, work_id)
    else:
        await beside.restore_desktop_work_results()
    assert original.get(work_id).result_to_deliver is None
    monkeypatch.setattr(workbench, "_BENCH", retry)
    await beside.restore_desktop_work_results()
    assert retry.get(work_id).result_to_deliver is None
    assert store.has_work_result(session_id=session, exchange_id=exchange,
                                 principal_digest=notice.anchor.principal_digest, work_id=work_id)
    results = [row for row in store.get_session_history(session) if ":after:" in row["cid"]]
    assert [row["content"] for row in results] == ["Found three matching entries."]
    cleared = Workbench(bench_file)
    cleared.load()
    assert cleared.get(work_id).result_to_deliver is None


async def test_unavailable_history_for_one_result_does_not_block_other_recovery(monkeypatch):
    from core.understanding import workbench
    from core.understanding.requests_of_her import WorkChatAnchor
    from interface.routes import chat_unasked

    bench = workbench.Workbench()
    monkeypatch.setattr(workbench, "_BENCH", bench)
    visited = []

    async def write(anchor, work_id, *args, **kwargs):
        visited.append(work_id)
        if work_id == "desktop:first":
            raise OSError("history unavailable")
        return True

    monkeypatch.setattr(chat_unasked, "keep_work_result", write)
    for name in ("first", "second"):
        work = bench.begin(f"desktop:{name}", "Compare reports", workbench.AT_THE_SCREEN)
        work.finished("done")
        anchor = WorkChatAnchor("conversation", "a" * 64, name)
        work.result_to_deliver = workbench.PendingWorkResult(anchor, "The reports agree.", None)
    await beside.restore_desktop_work_results()
    assert visited == ["desktop:first", "desktop:second"]
    assert bench.get("desktop:first").result_to_deliver is not None
    assert bench.get("desktop:second").result_to_deliver is None


async def test_work_that_fails_after_the_turn_is_told_of(told):
    ends = asyncio.Event()

    async def game():
        await ends.wait()
        return None

    async def nothing_in_words(result):
        return {"ok": False, "status": "desktop_objective_failure_read", "response": "",
                "result": {"ok": False, "error": "the window was closed"}}

    await beside.carried_out(ASKED, game, nothing_in_words, waits_s=0.05)
    ends.set()
    await _until(lambda: told)
    assert "the window was closed" in told[0]


@pytest.mark.parametrize("status", [beside.UNDER_WAY, beside.HANDS_FULL])
def test_pending_screen_work_does_not_receive_a_completion_timestamp(status, monkeypatch):
    from interface.routes import chat_desktop_evidence, chat_preflight

    monkeypatch.setattr(chat_preflight, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": False,
    })
    lane = chat_desktop_evidence._collect_governed_action_lane_status(status)
    assert lane["governed_action_status"] == status
    assert lane["governed_action_in_progress"] is (status == beside.UNDER_WAY)
    assert "governed_action_result" not in lane
    assert "governed_action_completed_at" not in lane
    assert not lane["conversation_ready"]


async def test_a_turn_lets_go_before_a_newer_one_would_count_it_as_hung():
    from interface.routes import chat

    assert beside.A_TURN_WAITS_S < chat._FOREGROUND_CHAT_LOCK_PREEMPT_AFTER_S
    assert beside.A_TURN_WAITS_S < chat._FOREGROUND_CHAT_BUSY_WAIT_S


@pytest.mark.parametrize("said", [
    "stop", "stop playing", "you can stop now", "Can you stop the game?", "okay stop it", "end the game",
    "Let's stop here", "I want you to stop playing", "could you quit playing against Stockfish",
])
def test_these_ask_for_it_to_end(said):
    assert asks_to_end(said, ASKED)


@pytest.mark.parametrize("said", [
    "don't stop", "stop the music", "How's the game going?", "when does the game end?", "let's not stop yet",
    "Did you stop the recording?", "I had to stop for gas today", "good luck with the game", "he told me to stop",
    "never give up", "Can you stop the timer in the kitchen?", "",
])
def test_these_do_not(said):
    assert not asks_to_end(said, ASKED)



async def test_work_that_raises_after_acknowledgement_reports_its_terminal_failure(told):
    ends = asyncio.Event()

    async def work():
        await ends.wait()
        raise OSError("runtime went away")

    answer = await beside.carried_out("Inspect the dashboard.", work, _as_it_is, waits_s=0.01)
    assert answer["status"] == beside.UNDER_WAY
    ends.set()
    await _until(lambda: told)
    assert told == ["Screen work ended without a confirmed result."]
    assert beside.get_workbench().get(answer["result"]["work_id"]).seen()["progress"] == "unmet"


@pytest.mark.parametrize(("condition", "expected"), [
    ("present", "met"), ("optional step failed", "partly"), ("missing", "unmet"), ("no evidence", "unmet"),
])
async def test_screen_work_status_survives_reload_and_depends_on_step_readback(told, tmp_path, monkeypatch, condition, expected):
    from core.understanding import workbench
    from interface.routes.work import _listed

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    path = tmp_path / "bench.json"
    bench = workbench.Workbench(path)
    monkeypatch.setattr(workbench, "_BENCH", bench)
    folder = tmp_path / "report"
    start, verifying, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    episodes = []

    async def operate():
        await start.wait()
        folder.mkdir()
        return {"ok": True, "steps_requested": 1, "steps_completed": 1, "receipts": [
            {"action": "create_folder", "ok": True, "effect_verified": True,
             "effect_evidence": f"folder_path={folder}", "result": {"path": str(folder)}}]}

    async def describe(result):
        verifying.set()
        await release.wait()
        if condition == "optional step failed":
            result["receipts"].append({"ok": False, "critical": False})
            result["steps_requested"] += 1
        if condition == "no evidence":
            result.pop("receipts")
        return {"ok": True, "status": "desktop_objective_completed", "response": "Folder created.", "result": result}

    async def remember(executed):
        episodes.append(executed["ok"])

    sent = await beside.carried_out("Make the report folder.", operate, describe, came_to=remember, waits_s=0)
    start.set()
    work_id = sent["result"]["work_id"]
    await asyncio.wait_for(verifying.wait(), timeout=3)
    work = bench.get(work_id)
    assert work.seen()["state"] == "going"
    if condition == "missing":
        folder.rmdir()
    release.set()
    await _until(lambda: told)
    assert episodes == [expected != "unmet"]
    assert ("Folder created." in told[0]) == (expected != "unmet")
    assert _listed(work, None)["progress"] == expected
    assert bench.keep()
    restored = workbench.Workbench(path)
    restored.load()
    assert restored.get(work_id).seen(after=10**9)["progress"] == expected


@pytest.mark.parametrize("verified", [True, False])
def test_delayed_work_with_no_authored_reply_reports_only_checked_effects(verified, tmp_path):
    folder = tmp_path / "example-folder"
    folder.mkdir()
    result = {"ok": True, "steps_requested": 1, "steps_completed": 1,
              "receipts": [{"action": "create_folder", "ok": True, "effect_verified": verified,
                            "effect_evidence": f"folder_path={folder};verified=true",
                            "result": {"path": str(folder)}}]}
    answer = beside._told_of({"ok": True, "result": result}, None)
    if verified:
        assert str(folder) in answer
    else:
        assert answer == "Screen work ended without a confirmed result."


async def test_desktop_work_draft_cannot_promise_another_operation_after_ending(monkeypatch):
    from core.epistemics import what_her_record_refutes as refutes
    from interface.routes.chat_desktop_objective import _what_her_steps_leave

    def unavailable(*args, **kwargs):
        raise RuntimeError("reader unavailable")

    monkeypatch.setattr(refutes, "sentences_these_calls_refute", unavailable)
    assert await _what_her_steps_leave(
        "Collect the diagnostic report.",
        "The report was unavailable. Let me collect it again.", [],
    ) == "The report was unavailable."



async def test_secondary_episode_failure_does_not_hide_the_original_result(told):
    ends = asyncio.Event()

    async def work():
        await ends.wait()
        return "The report arrived."

    async def unavailable(_result):
        raise OSError("episode write failed")

    await beside.carried_out("Read the report.", work, _as_it_is, came_to=unavailable, waits_s=0.01)
    ends.set()
    await _until(lambda: told)
    assert told == ["The report arrived."]
