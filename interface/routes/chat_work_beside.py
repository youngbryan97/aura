"""Work at the screen that outlives the turn that asked for it goes on beside the conversation.

LIVE 19 December 2026 she was asked for a game and began it. A second message came ninety seconds later, waited its time
behind the first, and the first was cancelled as a reply that had hung: the game ended before her first move. Bryan:
"this shouldnt run in a chat turn. it's not a message. aura should be able to chat while doing this just like i can talk
while playing videogames. and someone saying something to me doesnt make me forget or stop what i was doing".

So the work is its own from the start. The turn waits for it as long as a reply is worth waiting for, which is all that
opening an app or writing a note takes, and is answered with what came of it. Work still going then goes on by itself:
the turn is answered with what is under way and ends, every later turn reads what she is in the middle of, and what it
came to is said in the conversation when it ends. She has one pair of hands, so nothing else is begun at the screen until
it ends or somebody stops it. Its own clock (core/resilience/cognitive_governor.py) ends it where it gets nowhere.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from core.conversation.our_shared_past import (
    SharedPastScope,
    bind_shared_past_scope,
    current_shared_past_scope,
)
from core.runtime import work_somebody_asked_for
from core.runtime.errors import record_degradation
from core.runtime.wall_clock import monotonic_time
from core.understanding.workbench import AT_THE_SCREEN, PendingWorkResult, Work, get_workbench, working_on
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.Chat")

__all__ = [
    "HANDS_FULL", "UNDER_WAY", "carried_out", "end_at_once_if_asked", "end_if_asked", "let_go_of", "screen_is_occupied",
    "under_way", "what_i_am_in_the_middle_of",
]

#: How a turn ends whose work goes on without it, and one that asked for work while her hands were full.
UNDER_WAY, HANDS_FULL = "desktop_objective_under_way", "desktop_objective_hands_full"

#: How long the turn waits for the work before it is answered without it. The least a newer message may wait before the
#: turn ahead of it counts as hung is 45 s (interface/routes/chat.py), so the turn has let go by then.
A_TURN_WAITS_S = 40.0
#: How long work told to stop has to end at a step of its own before it is ended where it is.
ENDS_ITSELF_S = 5.0
#: How long a request for the screen waits for work told to stop to put away what it learned and let the screen go.
LETS_GO_S = 40.0
#: How long what it came to waits for a turn that is being answered to end before it is said.
WAITS_FOR_THE_FLOOR_S = 180.0
#: The transcript may finish its background write after screen work has already ended.
WORK_HISTORY_WAIT_S = 10.0
#: How many of the last things she said at the work a turn reads.
LATELY = 6

_RECOVERABLE = (AttributeError, ImportError, KeyError, OSError, RuntimeError, TimeoutError, TypeError, ValueError)


@dataclass(eq=False)
class _Going:
    """Work at the screen while it goes on, what was asked, and whose asking it was."""

    asked: str
    work: Work
    task: asyncio.Task[Any]
    scope: SharedPastScope | None
    #: Set once the turn that asked for it has been answered without it.
    beside: bool = False


_NOW: list[_Going] = []
#: What the words of this turn ended, begun as the turn began, for where the turn is answered to say.
_ENDED_BY_THIS_TURN: contextvars.ContextVar[tuple[_Going, asyncio.Task[None]] | None] = contextvars.ContextVar(
    "ended_by_this_turn", default=None)
_WORK_HISTORY_WAITERS: dict[tuple[str, str, str, str], asyncio.Event] = {}


def _work_history_key(scope: SharedPastScope | None, work_id: str) -> tuple[str, str, str, str] | None:
    if scope is None or scope.desktop_host is None or not scope.principal_id or not scope.exchange_id:
        return None
    return scope.session_id, scope.principal_id, scope.exchange_id, work_id


def note_work_history_committed(session_id: str, principal: str, exchange_id: str, work_id: str) -> None:
    """Wake the result only when its own exchange is durable."""
    event = _WORK_HISTORY_WAITERS.get((session_id, principal, exchange_id, work_id))
    if event is not None:
        event.set()
    elif work_id.startswith("desktop:"):
        get_task_tracker().create_task(
            _deliver_after_late_history(session_id, principal, exchange_id, work_id),
            name=f"desktop.late_result.{work_id}",
        )


def screen_is_occupied() -> bool:
    """Across all sessions the same physical screen has only one active operator."""
    return any(not one.task.done() for one in _NOW)


def _in_this_conversation(going: _Going) -> bool:
    here, there = current_shared_past_scope(), going.scope
    return bool(
        here and there and here.principal_surface == there.principal_surface == "owner"
        and here.principal_id and here.principal_id == there.principal_id
        and here.session_id == there.session_id
    )


def _work_in_this_conversation() -> _Going | None:
    return next((one for one in _NOW if one.beside and not one.task.done() and not one.work.stopped
                 and _in_this_conversation(one)), None)


def under_way() -> Work | None:
    """Read ongoing screen work within the conversation that requested it. Work told to stop is not going on, though it
    may still be putting away what it learned."""
    going = _work_in_this_conversation()
    return going.work if going is not None else None


def _title(asked: str) -> str:
    words = " ".join(asked.split())
    return words if len(words) <= 90 else words[:90].rsplit(" ", 1)[0] + " …"


async def carried_out(
    asked: str, at_the_screen: Callable[[], Awaitable[Any]], what_it_came_to: Callable[[Any], Awaitable[dict[str, Any]]],
    *, came_to: Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]] | None = None, waits_s: float | None = None,
) -> dict[str, Any]:
    """Do ``at_the_screen`` as work of its own and answer with ``what_it_came_to`` makes of its result, or with what is
    under way where it goes on past the turn; ``came_to`` is then given the answer when there is one."""
    work = Work(f"desktop:{uuid.uuid4().hex[:12]}", _title(asked), AT_THE_SCREEN)

    async def goes() -> Any:
        work_somebody_asked_for.begun(work.id)
        try:
            with working_on(work):
                return await at_the_screen()
        finally:
            work_somebody_asked_for.ended(work.id)
            if work.stopped:
                work.finished("stopped")

    task = get_task_tracker().create_task(goes(), name=f"desktop.work.{work.id}")
    going = _Going(asked, work, task, current_shared_past_scope())
    _NOW.append(going)
    task.add_done_callback(lambda _done: _NOW.remove(going) if going in _NOW else None)
    try:
        done, _ = await asyncio.wait({task}, timeout=A_TURN_WAITS_S if waits_s is None else waits_s)
    except asyncio.CancelledError as exc:
        from interface.routes.chat_delivery import FOREGROUND_PREEMPT_REASON

        if exc.args == (FOREGROUND_PREEMPT_REASON,):
            # Somebody said something else. What she is doing goes on.
            _goes_on_beside(going, what_it_came_to, came_to)
            raise
        await _ended(going, at_once=True)
        raise
    if done:
        try:
            return await what_it_came_to(task.result())
        finally:
            work.finished("stopped" if work.stopped or task.cancelled() else "done")
    _goes_on_beside(going, what_it_came_to, came_to)
    logger.info("Work %s goes on beside the conversation: %s", work.id, work.title)
    return {"ok": True, "status": UNDER_WAY, "response": " ".join(_said_at(going.work)),
            "result": {"ok": True, "status": UNDER_WAY, "work_id": work.id}}


def _goes_on_beside(going: _Going, what_it_came_to: Callable[[Any], Awaitable[dict[str, Any]]],
                    came_to: Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]] | None) -> None:
    """The work is the conversation's from here. What it comes to is told with nothing the turn bound: its clock and its
    question were the turn's, and the turn is over (core/skills/watching_together.py, start_watching_in_a_with)."""
    going.beside = True
    get_workbench().take_in(going.work)
    history_key = _work_history_key(going.scope, going.work.id)
    if history_key is not None:
        _WORK_HISTORY_WAITERS[history_key] = asyncio.Event()
    report = asyncio.get_running_loop().create_task(_tells_what_it_came_to(going, what_it_came_to, came_to),
                                                    context=contextvars.Context())

    def settled(_: asyncio.Task) -> None:
        if history_key is not None:
            _WORK_HISTORY_WAITERS.pop(history_key, None)
        if going.work.state in {"going", "held"}:
            going.work.finished("stopped")

    report.add_done_callback(settled)
    get_task_tracker().track(report, name=f"desktop.told.{going.work.id}")


async def _tells_what_it_came_to(going: _Going, what_it_came_to: Callable[[Any], Awaitable[dict[str, Any]]],
                                 came_to: Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]] | None) -> None:
    from contextlib import nullcontext

    await asyncio.wait({going.task})
    if going.task.cancelled() or going.work.stopped:
        logger.info("Work %s was stopped: %s", going.work.id, going.work.title)
        return  # the turn that stopped it said so
    with bind_shared_past_scope(going.scope) if going.scope is not None else nullcontext():
        episode = None
        progress = "unmet"
        try:
            executed = await what_it_came_to(going.task.result())
            progress = await asyncio.to_thread(_screen_progress, executed)
            if executed.get("ok") is True and progress == "unmet":
                # A missing receipt or changed artifact invalidates the success
                # account before it can become a remembered action.
                executed = {"ok": False, "status": "desktop_task_effect_evidence_missing",
                            "result": {"ok": False, "error": "The screen result could not be verified."}}
            if came_to is not None:
                try:
                    episode = await came_to(executed)
                except _RECOVERABLE as exc:
                    record_degradation("chat.work_beside", exc, severity="warning",
                                       action="retained the result without its secondary episode")
            words = str(executed.get("response") or "").strip() or await asyncio.to_thread(_told_of, executed, episode)
        except _RECOVERABLE as exc:
            record_degradation("chat.work_beside", exc, severity="warning", action="retained a terminal failure notice")
            going.work.trouble(f"Result unavailable: {type(exc).__name__}")
            executed = {"status": "desktop_result_unavailable"}
            episode = None
            words = "Screen work ended without a confirmed result."
        try:
            going.work.happened("completion", words=words[:2000], status=executed.get("status"), progress=progress)
            going.work.finished("done")
            kept = await _said(words, going.scope, going.work.id, action_episode=episode) if words else False
        except _RECOVERABLE as exc:
            record_degradation("chat.work_beside", exc, severity="warning", action="what the work came to is in Work")
            going.work.trouble(f"Conversation delivery failed: {type(exc).__name__}")
            return
    logger.info("Work %s ended (%s). %s", going.work.id, executed.get("status"),
                "Result retained under its conversation." if kept else
                "Result remains in Work." if words else "No result text was available.")


def _screen_progress(executed: dict[str, Any]) -> str:
    """A finished worker is not evidence that all the requested effects occurred."""
    from interface.routes.chat_desktop_objective import _verified_desktop_task_result

    result = executed.get("result")
    if executed.get("ok") is not True or not isinstance(result, dict) or not _verified_desktop_task_result(result)[0]:
        return "unmet"
    return "met" if result["steps_completed"] == result["steps_requested"] else "partly"


def _told_of(executed: dict[str, Any], episode: dict[str, Any] | None) -> str:
    """Serialize measured outcomes when the work has no authored answer to deliver."""
    from core.conversation.action_episode import ActionEpisode, action_episode_reply
    from interface.routes.chat_desktop_objective import (
        _desktop_task_observation,
        _verified_desktop_task_result,
    )

    if episode is not None and (recorded := ActionEpisode.from_dict(episode)) is not None:
        if answer := action_episode_reply("What happened?", recorded, bound=True):
            return answer
    result = executed.get("result")
    result = result if isinstance(result, dict) else {}
    if _verified_desktop_task_result(result)[0] and executed.get("ok") is True:
        from core.conversation.effect_claim import render_effect_claims

        observation = _desktop_task_observation(result)
        return observation or render_effect_claims(result.get("receipts")) or "The recorded screen steps verified."
    if executed.get("ok") is False and result.get("ok") is False:
        detail = str(result.get("error") or "").strip()
        if detail:
            return f"Screen work ended with this recorded error: {detail[:400]}"
    return "Screen work ended without a confirmed result."


def _said_at(work: Work) -> list[str]:
    return [str(row["words"]) for row in work.seen()["happened"] if row["what"] == "says"][-LATELY:]


def _the_record(work: Work) -> str:
    from core.agency.what_she_is_doing import as_lines

    minutes = (time.time() - work.began) / 60.0
    lines = [f"Asked for: {work.title}", f"Under way for {minutes:.0f} min." if minutes >= 1 else "Just begun."]
    lines += [line for line in as_lines(work_id=work.id) if not line.startswith("Working on:")]
    if said := _said_at(work):
        lines.append("What I have said at it lately: " + " / ".join(said))
    return "\n".join(lines)


def what_i_am_in_the_middle_of(_said: str = "") -> str:
    """The reading every turn carries while work goes on beside it, so she can speak of it as it stands."""
    work = under_way()
    if work is None:
        return ""
    return ("## WHAT I AM IN THE MIDDLE OF WHILE WE TALK\n"
            f"{_the_record(work)}\nIt goes on while I answer, and it has not ended.")


def _read_in_every_turn() -> None:
    from core.brain.what_she_is_given import OF_THIS_TURN

    if what_i_am_in_the_middle_of not in OF_THIS_TURN:
        OF_THIS_TURN.append(what_i_am_in_the_middle_of)


_read_in_every_turn()


async def end_at_once_if_asked(said: str) -> None:
    """Where ``said`` asks her to stop what she is in the middle of, begin stopping it: called as the turn begins, for
    what a turn is made ready with takes seconds, and she would go on through them. LIVE 21 December 2026 "Stop the
    game." was read 16 s after it was typed, and she had played another move."""
    from core.language.what_she_is_asked_to_do import asks_to_end

    going = _work_in_this_conversation()
    if going is None or not await asyncio.to_thread(asks_to_end, said, going.asked) or going.task.done():
        return
    going.work.stop()
    _ENDED_BY_THIS_TURN.set((going, get_task_tracker().create_task(
        _ended(going), name=f"desktop.ends.{going.work.id}")))


async def end_if_asked(said: str) -> str:
    """Where ``said`` asks her to stop what she is in the middle of, it is stopped. Its title, or ""."""
    if _ENDED_BY_THIS_TURN.get() is None:
        await end_at_once_if_asked(said)
    if (ended := _ENDED_BY_THIS_TURN.get()) is None:
        return ""
    _ENDED_BY_THIS_TURN.set(None)
    going, ending = ended
    await ending
    return going.work.title


async def let_go_of() -> None:
    """Wait for work that was told to stop to put away what it learned and let the screen go, so that asking for the
    next thing straight after "stop" is not refused for the last."""
    if stopping := {one.task for one in _NOW if one.work.stopped and not one.task.done()}:
        await asyncio.wait(stopping, timeout=LETS_GO_S)


async def _ended(going: _Going, *, at_once: bool = False) -> None:
    """Stopped at its next step, or where it is if it reaches none in time, or has none to reach."""
    going.work.stop()
    if not at_once and not going.work.ends_where_it_is:
        await asyncio.wait({going.task}, timeout=ENDS_ITSELF_S)
    if not going.task.done():
        going.task.cancel()
        await asyncio.wait({going.task}, timeout=ENDS_ITSELF_S)
    if not going.task.done():
        logger.info("Work %s was told to stop and does nothing more; it is putting away what it learned.", going.work.id)


async def _said(
    words: str, scope: SharedPastScope | None, work_id: str, *, action_episode: dict[str, Any] | None = None,
) -> bool:
    """Keep a delayed result under the original acknowledged Work, even when the desk has moved on."""
    from core.conversation.said_unasked import prepare_desk_remark
    from core.understanding.carrying_out import _bench_kept
    from core.understanding.requests_of_her import WorkChatAnchor
    from interface.routes.chat_desktop_repair import _apply_aura_voice_shaping
    from interface.routes.chat_unasked import keep_work_result

    history_key = _work_history_key(scope, work_id)
    if history_key is None or scope is None:
        return False
    words = prepare_desk_remark(_apply_aura_voice_shaping(words))
    if not words:
        return False
    principal_digest = sha256(" ".join(scope.principal_id.split()).encode()).hexdigest()
    anchor = WorkChatAnchor(scope.session_id, principal_digest, scope.exchange_id)
    notice = PendingWorkResult(anchor, words, action_episode)
    remark_id = notice.occurrence_id(work_id)
    bench = await asyncio.to_thread(get_workbench)
    work = bench.get(work_id)
    if work is not None:
        work.result_to_deliver = notice
        await _bench_kept()

    async def keep() -> bool:
        return await keep_work_result(anchor, work_id, words, remark_id, action_episode=action_episode)

    if not await keep():
        event = _WORK_HISTORY_WAITERS.get(history_key)
        retry_delays = (0.25, 0.75)
        if event is not None and not event.is_set():
            try:
                await asyncio.wait_for(event.wait(), timeout=WORK_HISTORY_WAIT_S)
                retry_delays = (0.0, 0.75)
            except TimeoutError:
                _WORK_HISTORY_WAITERS.pop(history_key, None)
                logger.info("Work %s still lacks a durable chat exchange.", work_id)
        for pause in retry_delays:
            if pause:
                await asyncio.sleep(pause)
            if await keep():
                break
        else:
            return False

    if work is not None:
        if work.result_to_deliver is not notice:
            return True  # A concurrent history commit delivered this occurrence.
        work.result_to_deliver = None
        await _bench_kept()

    await _publish_result(notice, work_id)
    return True


async def _publish_result(notice: PendingWorkResult, work_id: str) -> None:
    from core.conversation.sitting import current_desk_conversation
    from core.runtime.foreground_guard import foreground_activity_reason
    from core.runtime.service_access import resolve_orchestrator

    began = monotonic_time()
    while foreground_activity_reason(include_quiet=False):  # noqa: ASYNC110 - the guard exposes a reading
        if monotonic_time() - began >= WAITS_FOR_THE_FLOOR_S:
            return
        await asyncio.sleep(0.5)
    anchor = notice.anchor
    active = current_desk_conversation()
    if active is None or active.session_id != anchor.session_id or not anchor.belongs_to(active.principal):
        return
    orchestrator = resolve_orchestrator()
    publish = getattr(orchestrator, "_publish_telemetry", None) if orchestrator else None
    if publish is not None:
        publish({"type": "aura_message", "message": notice.words, "conversation_id": anchor.session_id,
                 "metadata": {"transcript_remark_id": notice.occurrence_id(work_id), "transcript_exchange_id": anchor.exchange_id,
                              "work_asked_for": work_id}})


async def _retain_saved_result(work: Work, notice: PendingWorkResult) -> bool:
    from interface.routes.chat_unasked import keep_work_result

    kept = await keep_work_result(
        notice.anchor, work.id, notice.words, notice.occurrence_id(work.id), action_episode=notice.action_episode,
    )
    if kept and work.result_to_deliver is notice:
        work.result_to_deliver = None
        return True
    return False


async def _deliver_after_late_history(session_id: str, principal: str, exchange_id: str, work_id: str) -> None:
    from core.understanding.carrying_out import _bench_kept

    bench = await asyncio.to_thread(get_workbench)
    work = bench.get(work_id)
    if work is None or work.state != "done" or (notice := work.result_to_deliver) is None:
        return
    anchor = notice.anchor
    if (anchor.session_id == session_id and anchor.exchange_id == exchange_id and anchor.belongs_to(principal)
            and await _retain_saved_result(work, notice)):
        await _bench_kept()
        await _publish_result(notice, work.id)


async def restore_desktop_work_results() -> None:
    """Reattach finished results whose conversation write was interrupted."""
    from core.understanding.carrying_out import _bench_kept

    bench = await asyncio.to_thread(get_workbench)
    cleared = False
    for work in bench.all():
        notice = work.result_to_deliver
        if notice is None or work.state != "done":
            continue
        try:
            if await _retain_saved_result(work, notice):
                cleared = True
        except _RECOVERABLE as exc:
            record_degradation("chat.work_beside", exc, severity="warning",
                               action="kept this notice pending and continued restoring other work")
    if cleared:
        await _bench_kept()
