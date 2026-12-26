"""Running a desktop objective, and deciding whether to.

Executing something on the machine is consequential, so a turn clears two
separate questions before anything happens: is this actually an execution
request, and does it carry enough on its own to run without the cognitive
lane filling in the blanks.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.runtime.watched_goal import WatchedGoal
from interface.routes.chat_common import (  # noqa: E402
    _CHAT_BLOCKING_PREFLIGHT_TIMEOUT_S,  # noqa: F401
    _CHAT_RECOVERABLE_ERRORS,  # noqa: F401
    _CHAT_REQUEST_PRINCIPAL,  # noqa: F401
    _CHAT_REQUEST_SURFACE,  # noqa: F401
    _MAX_CONVERSATION_LOG_EXCHANGES,  # noqa: F401
    _conversation_log,  # noqa: F401
    _locks,  # noqa: F401
    logger,  # noqa: F401
    _EXPLICIT_NON_EXECUTION_RE,  # noqa: F401
    _INCOMPLETE_TAIL_WORDS,  # noqa: F401
    _INTERNAL_STATE_PATTERNS,  # noqa: F401
    _LOCAL_CHOICE_REFERENCE_RE,  # noqa: F401
    _ORGAN_INERT_STREAKS,  # noqa: F401
)
from interface.routes import chat_capability_inventory as _chat_capability_inventory
from interface.routes import chat_desktop_repair as _chat_desktop_repair
from interface.routes import chat_preflight as _chat_preflight
import asyncio
import hashlib
import json
import re
import time
from core.runtime.errors import describe_error, record_degradation
from core.skills.watching_together import her_answer_before_it_plays, her_answer_when_nothing_plays


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from core.state.stopping_and_starting_again import AnInterruption


async def _her_account_of_a_game(request: str, record: str) -> str:
    """Her own turn on a game she has just played: the request as the person's turn, and the game's record (how it
    ended, the moves on each side, what she said as she played) as what she has just seen; "" where her turn gives
    nothing, and the record is told as it stands."""
    if not record:
        return ""
    from core.context.context_manager import estimate_tokens
    from core.skills.watching_along import OBSERVATION_ROOM, her_turn

    handed = record[:OBSERVATION_ROOM - 80]
    try:
        # Room to tell what she is handed: LIVE 21 November 2026 her account of a 66-move game had the room of a remark
        # on a film, and stopped at "25." before it said how the game ended.
        told = (await her_turn(request, f"the game she has just played, as her record of it has it: {handed}", [],
                               room_to_say=estimate_tokens(handed))).strip()
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError, TimeoutError) as exc:
        record_degradation("chat", exc, severity="info", action="told the game's record as it stands")
        return ""
    # A turn with no tool to call that writes a call out has not told the game: the record is told as it stands.
    from core.conversation.response_reliability import first_call_written_out

    written_out = first_call_written_out(told, _her_tool_names())
    if written_out is not None:
        logger.info("her account of the game wrote out a call it could not make (%r); the record is told as it stands",
                    told[written_out:written_out + 60])
        return ""
    # The record's list of moves is told as the record holds it (core/conversation/a_list_told_as_its_record_holds_it).
    from core.conversation.a_list_told_as_its_record_holds_it import held_to_the_lists_it_holds

    held = held_to_the_lists_it_holds(told, record)
    if held != told:
        logger.info("her account of the game told the record's list of moves otherwise; the record's list is told")
    return held


def _what_she_needs_to_be_told(result: dict[str, Any]) -> str:
    """What a pursuit of this task ended waiting to be told, as its record has it (core/skills/screen_pursuit.py,
    ``needs_person``): how the step she is stuck at is done, a dialog only the person can answer; "" where none did."""
    for step in (result, *(result.get("failures") or ())):
        child = step.get("result") if isinstance(step, dict) and step.get("action") == "pursue_on_screen" else step
        if isinstance(child, dict) and child.get("outcome") == "needs_person":
            need = " ".join(str(child.get("needs_person") or "").split())
            if need:
                return need
    return ""


async def _her_turn_on_where_she_stopped(request: str, need: str) -> str:
    """Her own turn on a task she stopped for want of being told something: the request as the person's turn, and what
    her record says she needs as what she has just seen; "" where her turn gives nothing. Bryan, 6 December 2026: not a
    blurb, but direct, specific questions about where she is stuck. The lane's own sentence went out in her place ("This
    did not complete: ... I am not claiming it was done."), and asked nobody anything."""
    from core.skills.watching_along import her_turn

    try:
        told = (await her_turn(request, f"where she has stopped in it, as her record of it has it: {need}", [])).strip()
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError, TimeoutError) as exc:
        record_degradation("chat", exc, severity="info", action="the lane's account of where it stopped stands")
        return ""
    from core.conversation.response_reliability import first_call_written_out

    if first_call_written_out(told, _her_tool_names()) is not None:
        logger.info("her turn on where she stopped wrote out a call it could not make; the lane's account stands")
        return ""
    return told


#: What a desktop task that stopped to ask the person something is kept as, before its words
#: (core/state/stopping_and_starting_again.py).
WAITS_ON_THEM = "a desktop task waiting on them: "


def _desktop_question_scope() -> str | None:
    """Bind a pending question to the authenticated conversation that received it."""
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    if scope is None or not all((scope.session_id, scope.principal_id, scope.principal_surface)):
        return None
    identity = json.dumps([scope.principal_id, scope.principal_surface, scope.session_id], ensure_ascii=True)
    return hashlib.sha256(identity.encode("ascii")).hexdigest()


def _desktop_question_waiting() -> AnInterruption | None:
    from core.state.stopping_and_starting_again import WhyItStopped, latest_resumable

    scope = _desktop_question_scope()
    return latest_resumable(WhyItStopped.ASKED_A_PERSON, scope=scope) if scope is not None else None


def _kept_until_they_answer(objective: str, need: str) -> None:
    """A task she stopped to ask the person something, kept as waiting for them, so the turn that answers it goes on
    with it. Waiting for a person is resumable the moment they answer."""
    from core.state.stopping_and_starting_again import WhyItStopped, interrupt

    scope = _desktop_question_scope()
    if scope is None:
        return
    try:
        interrupt(WAITS_ON_THEM + objective, WhyItStopped.ASKED_A_PERSON, was_about_to={"asked": need}, scope=scope)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        record_degradation("chat", exc, severity="info", action="what she asked is not kept for their answer")


def _the_task_this_turn_answers(said: str) -> str:
    """The desktop task this turn goes on with: the one last stopped to ask them something, where her reading of the
    turn is that it goes on with work already asked for, with what was just given (core/understanding/effects.py
    ``resume``). Taken up once. "" where none waits, or the turn was read as anything else.

    The reading is of the turn with what was said before it, her question last, and its invented examples read an
    answer to a question of hers so ("Under two thousand, two bedrooms, cats ok." after "What's your budget?"). An
    answer seldom looks like desktop work by itself ("It's under the File menu"), and taken as a request of its own it
    named no application to act in."""
    from core.runtime.what_this_turn_asks import asked_by
    from core.state.stopping_and_starting_again import resume

    waiting = _desktop_question_waiting()
    if waiting is None or not waiting.what.startswith(WAITS_ON_THEM):
        return ""
    read = asked_by(said)
    # Read as going on with a request in her ledger, it is that request's (interface/routes/chat_carrying_out.py).
    if read is None or read.effect != "resume" or read.decision == "talk" or read.request_id:
        return ""
    _, claimed = resume(waiting.what, expected=waiting, scope=waiting.scope)
    if claimed is None:
        return ""
    logger.info("this turn goes on with a desktop task that waited on them (read as %s, %.2f)", read.effect, read.sure)
    return waiting.what[len(WAITS_ON_THEM):]



def _interrupted_board_for(said: str, *, named_only: bool = False) -> tuple[str, WatchedGoal | None] | None:
    """The game of hers that stopped for the person, where ``said`` asks for it to go on: it names nothing, and was read
    as going on with her work; or it asks to go on with something, and all it names is in her record of that game. LIVE
    13 December 2026 "I mean keep playing against Stockfish" was read as a thing to do on this machine, and the game
    her record calls "Player vs. Stockfish" stayed where it was."""
    from core.capabilities import window_server
    from core.language.what_she_is_asked_to_do import asks_to_go_on_with
    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking
    from core.runtime.what_this_turn_asks import this_turn
    from core.skills.retained_board_session import kept_for, what_its_window_said
    from core.skills.watching_together import watching_with
    from core.state.stopping_and_starting_again import WhyItStopped, latest_resumable
    from core.understanding.what_is_meant import names_something

    if not the_owner_is_speaking():
        return None
    asked = this_turn()
    if asked is not None and (asked.said != said or asked.request_id):
        return None
    waiting = latest_resumable(WhyItStopped.SOMEONE_CAME)
    if waiting is None:
        return None
    pending = waiting.was_about_to
    if isinstance(pending, dict) and pending.get("kind") == "retained_board":
        app = pending.get("target_app")
    elif pending is None and waiting.what.startswith("her game in "):
        # Earlier records put the target in the interruption's key.
        app = waiting.what.removeprefix("her game in ")
    else:
        return None
    if not isinstance(app, str) or not app:
        return None
    named = asks_to_go_on_with(said)
    if not named and (named_only or asked is None or not asked.acts
                      or not asked.resume_interrupted_work or names_something(said) is not False):
        return None
    if watching_with() or _blocks_consequential_desktop_execution(said):
        return None
    question = _desktop_question_waiting()
    if question is not None and question.at >= waiting.at:
        return None
    window = window_server.window_of(app)
    if named:
        # What she knows the game by: what it is kept as, where it is, and what its window said as it began.
        known = f"{waiting.what} {app} {what_its_window_said(window.owner.casefold()) if window is not None else ''}"
        if not set(named) <= set(re.findall(r"\w+", known.casefold())):
            return None
    if window is None or (pending is not None and pending.get("window") != [window.pid, window.number]):
        return app, None
    retained = kept_for(window.owner.casefold())
    if retained is None or retained[0] != (window.pid, window.number):
        return app, None
    if retained[1].get("target_app") != app or retained[1].get("practice") is not True:
        return None
    return app, WatchedGoal(goal=said, success_when="", target_app=app, resume=True, resume_window=retained[0])


def _retained_board_for(said: str, *, named_only: bool = False) -> tuple[str, WatchedGoal | None] | None:
    """Find an explicitly named retained game, including a foreground game left by a restart."""
    from core.capabilities import window_server
    from core.language.what_she_is_asked_to_do import asks_to_go_on_with
    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking
    from core.runtime.what_this_turn_asks import this_turn
    from core.skills.retained_board_session import kept_for, what_its_window_said
    from core.skills.watching_together import watching_with

    if (interrupted := _interrupted_board_for(said, named_only=named_only)) is not None:
        return interrupted
    if not the_owner_is_speaking():
        return None
    asked = this_turn()
    if asked is not None and (asked.said != said or asked.request_id):
        return None
    named = set(asks_to_go_on_with(said) or ())
    if not named or watching_with() or _blocks_consequential_desktop_execution(said) or _desktop_question_waiting():
        return None
    matches = {}
    unverified = set()
    retained_by_app = {}
    for window in window_server.windows(on_screen_only=False):
        if window.layer != 0 or window.width < 50 or window.height < 50:
            continue
        key = window.owner.casefold()
        identity = (window.pid, window.number)
        if key not in retained_by_app:
            retained_by_app[key] = kept_for(key)
        retained = retained_by_app[key]
        if retained is None:
            continue
        app = retained[1].get("target_app")
        if not isinstance(app, str) or not app:
            continue
        labels = set(re.findall(r"\w+", f"{app} {what_its_window_said(key)}".casefold()))
        generic = {"board", "game", "match", "player"}
        if named - generic and named <= labels | generic:
            if retained[0] == identity:
                matches[identity] = app
            else:
                unverified.add(app)
    if len(matches) > 1 or (matches and unverified.difference(matches.values())):
        return "", None
    if len(matches) == 1:
        (identity, app), = matches.items()
        return app, WatchedGoal(goal=said, success_when="", target_app=app, resume=True, resume_window=identity)
    if unverified:
        return (next(iter(unverified)) if len(unverified) == 1 else ""), None
    return None


def what_of_hers_stands_stopped(said: str) -> dict[str, Any] | None:
    """What of her own work stopped for the person and has not gone on, from her record of it, where ``said`` asks for
    something to go on and none was: what it is, why it stopped, when, and whether she has been started again since.
    None where nothing stands stopped, or ``said`` asks for something else. LIVE 13 December 2026, with a game of hers
    stopped eight minutes before and kept, she told the person that she had been restarted and the board was lost to
    her: nothing in her turn said otherwise."""
    import psutil

    from core.language.what_she_is_asked_to_do import asks_to_go_on_with
    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking
    from core.runtime.what_this_turn_asks import asked_by
    from core.state.stopping_and_starting_again import WhyItStopped, latest_resumable

    read = asked_by(said)
    if not the_owner_is_speaking() or not ((read is not None and read.effect == "resume") or asks_to_go_on_with(said) is not None):
        return None
    one = latest_resumable(WhyItStopped.SOMEONE_CAME)
    if one is None:
        return None
    return {"my_work_that_stands_stopped": one.what, "it_stopped_because": str(one.why),
            "it_stopped_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(one.at)),
            "minutes_ago": round((time.time() - one.at) / 60.0),
            "where_it_stopped_is_kept": True, "i_was_started_again_since": psutil.Process().create_time() > one.at,
            "gone_on_with_this_turn": False}


def _her_tool_names() -> list[str]:
    """The names of the tools she has, as the capability engine holds them; none where it is not running."""
    from core.container import ServiceContainer

    engine = ServiceContainer.peek("capability_engine", None)
    return [str(name) for name in (getattr(engine, "skills", None) or {})]


def _asked_to_watch_and_nothing_plays(result: dict[str, Any], objective: str) -> bool:
    """Whether the objective asked for something to be watched, run or played, and the task did none of it: watched
    nothing here or beside them, and played nothing on their screen."""
    return not (result.get("watched") or result.get("beside") or result.get("played")) and _asks_to_watch(objective)


def _asks_to_watch(objective: str) -> bool:
    """Whether the objective asks for something to be watched, run or played with whoever asked."""
    from core.skills.whether_a_page_serves import what_the_task_needs

    return what_the_task_needs(str(objective or "")) == "run"


def _in_words(error: str) -> str:
    """An error as words: "pursuit_interrupted:TargetClosedError" is "pursuit interrupted: target closed"."""
    parts = []
    for part in re.split(r":(?!//)", str(error or "")):
        part = re.sub(r"(?:Error|Exception)$", "", part.strip())
        part = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", part).replace("_", " ")
        if part.strip():
            parts.append(" ".join(part.split()).lower() if re.fullmatch(r"[\w ]+", part) else part.strip())
    return ": ".join(parts) or "it failed"


def _what_she_got_through(completed: int, requested: int, *, since: float = 0.0) -> str:
    """What she actually did, from her own record when no receipt arrived.

    A run cancelled by a deadline never reaches its own accounting, so the
    counts are zero however much happened. LIVE 2026-08-26: sixty-five
    narrated moves in a game of 2048, nine approaches held and revised, and
    the person was told "Completed 0/0 steps."

    ``since`` is when this turn began: only work begun after that can be
    reported as this turn's. LIVE 2026-09-27, the personality test: "I got
    273 step(s) into it. What I was doing: now attack from a new axis ... to
    merge the 16s or 32" — a game of 2048 from an earlier turn, reported
    because it had the most steps.
    """
    if completed or requested:
        return f"Completed {completed}/{requested} steps."
    try:
        from core.agency.what_she_is_doing import work_begun_since  # noqa: PLC0415

        # Whichever record did the work, among the records of THIS turn.
        #
        # Something else takes on something of its own the moment a task
        # ends, which pushes the record of the work aside. Live: forty-one
        # narrated moves reported as none, from a record created after them.
        held = work_begun_since(since)
    except (ImportError, AttributeError, RuntimeError) as exc:
        logger.debug(
            "%s unavailable (%s: %s); no held desktop record, so narrated moves report none",
            "just_finished",
            type(exc).__name__,
            exc,
        )
        held = None
    if held is None or not held.steps:
        logger.info(
            "nothing to report from her own record since this turn began: held=%s steps=%s",
            held is not None,
            getattr(held, "steps", None),
        )
        return f"Completed {completed}/{requested} steps."
    said = f"I got {held.steps} step(s) into it before the time ran out."
    if held.approach:
        said = f"{said} What I was doing: {held.approach}"
        if not said.endswith("."):
            said = f"{said}."
    return said


def _blocks_consequential_desktop_execution(user_message: str) -> bool:
    """True when the user asked for planning/explanation, not live desktop effects."""
    text = str(user_message or "").strip()
    if not text:
        return False
    return bool(
        _EXPLICIT_NON_EXECUTION_RE.search(text)
        or _chat_desktop_repair._is_bounded_nonexecuting_planning_request(text)
    )


def _desktop_action_needs_reconciliation(result: dict[str, Any]) -> bool:
    from core.runtime.tool_result_contracts import tool_receipt_is_unconfirmed

    receipts = result.get("receipts")
    return tool_receipt_is_unconfirmed(result) or (
        isinstance(receipts, list)
        and any(isinstance(receipt, dict) and tool_receipt_is_unconfirmed(receipt) for receipt in receipts)
    )


def _verified_desktop_task_result(result: dict[str, Any]) -> tuple[bool, str]:
    """Require step-level effect proof before a desktop result can be claimed.

    A chat bridge must not accept a bare ``ok=True`` from any executor. The
    desktop task may involve Notes, Docs, browser tabs, files, PDFs, settings,
    or future OS actions, but the invariant is the same: every requested step
    needs a verified receipt with observable effect evidence.
    """
    from core.epistemics.turn_effects import receipt_verifies_effect

    if _desktop_action_needs_reconciliation(result):
        return False, "effect_requires_reconciliation"
    if result.get("ok") is not True:
        return False, "desktop_task_result_not_ok"

    requested = result.get("steps_requested")
    completed = result.get("steps_completed")
    if type(requested) is not int or requested <= 0:
        return False, "missing_positive_steps_requested"
    if type(completed) is not int or completed > requested:
        return False, "missing_steps_completed"
    # A task that completed nothing has not been done, whatever else the
    # result says. LIVE 2026-08-18: "make a file on my desktop called
    # aura-live-check.txt" was answered "Done — the desktop steps completed
    # and their effects verified" in 2ms, and no file existed. The count was
    # read only to check it was an integer.
    # A non-critical step is allowed to fail, so this is not "completed ==
    # requested" — the loop below already refuses any CRITICAL step that is
    # not ok and verified. What was missing is the floor: a task that
    # completed nothing has not been done, whatever else the result says.
    if completed <= 0:
        return False, f"no_steps_completed:0/{requested}"

    receipts = result.get("receipts")
    if not isinstance(receipts, list) or len(receipts) < requested:
        return False, "missing_step_receipts"
    if len(receipts) > requested:
        return False, "unexpected_step_receipts"

    # Browser pursuit uses zero-based positions. Primitive desktop plans
    # use one-based positions. Legacy receipts without an explicit index
    # retain their position in the ordered result.
    first_index = receipts[0].get("index") if isinstance(receipts[0], dict) else None
    origin = 0 if type(first_index) is int and first_index == 0 else 1
    verified_steps = 0
    for index, receipt in enumerate(receipts, start=1):
        if not isinstance(receipt, dict):
            return False, f"step_{index}_receipt_not_structured"
        if "index" in receipt and (
            type(receipt["index"]) is not int or receipt["index"] != index - 1 + origin
        ):
            return False, f"step_{index}_receipt_position_mismatch"
        if receipt.get("ok") is not True:
            if receipt.get("critical") is not False:
                return False, f"step_{index}_not_ok"
            continue
        if not receipt_verifies_effect(receipt, adapter_output=True):
            return False, f"step_{index}_effect_unverified"
        evidence = str(receipt.get("effect_evidence") or "").strip()
        if not evidence:
            return False, f"step_{index}_missing_effect_evidence"
        if evidence.startswith("receipt_id="):
            return False, f"step_{index}_audit_receipt_without_effect"
        missing = _effect_claim_contradicted_by_disk(evidence, receipt)
        if missing:
            return False, f"step_{index}_{missing}"
        verified_steps += 1
    if verified_steps != completed:
        return False, "completed_steps_do_not_match_receipts"
    return True, "verified"


def _effect_claim_contradicted_by_disk(evidence: str, receipt: dict[str, Any]) -> str:
    """Check the currently available artifact against the asserted receipt."""
    from core.runtime.file_read_gateway import StableFileIdentity, StableFileReadError, open_stable_readonly_binary

    fields = dict(
        part.split("=", 1)
        for part in str(evidence or "").split(";")
        if "=" in part
    )
    # The step's own typed readback is unambiguous even when a file's
    # name contains a semicolon. The serialized text is a legacy fallback.
    result = receipt.get("result")
    if isinstance(result, dict) and isinstance(result.get("path"), str):
        path = result["path"]
        if receipt.get("action") == "create_folder":
            fields["folder_path"] = path
        elif receipt.get("action") in {"write_text_file", "render_text_pdf", "fetch_topic_image"}:
            fields["path"] = path
            if type(result.get("bytes")) is int:
                fields["bytes"] = str(result["bytes"])
            if isinstance(result.get("sha256"), str):
                fields["sha256"] = result["sha256"]
    if folder := fields.get("folder_path", "").strip():
        try:
            return "" if Path(folder).expanduser().is_dir() else "claimed_folder_is_not_on_disk"
        except (OSError, ValueError):
            return "claimed_folder_readback_unavailable"
    claimed_path = fields.get("path", "").strip()
    if not claimed_path:
        return ""
    digest = fields.get("sha256", "").strip()
    try:
        target = Path(claimed_path).expanduser()
        if not target.is_file():
            return "claimed_file_is_not_on_disk"
        claimed_bytes = fields.get("bytes", "").strip()
        if claimed_bytes.isdigit() and target.stat().st_size != int(claimed_bytes):
            return "claimed_file_size_does_not_match"
        if digest:
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                return "claimed_file_digest_invalid"
            # Bound the repeated read to the same size admitted by the
            # action verifier and check the stable descriptor and path.
            with open_stable_readonly_binary(target, max_bytes=128 * 1024 * 1024) as (handle, identity):
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
                if StableFileIdentity.from_stat(target.lstat()) != identity:
                    return "claimed_file_changed_during_readback"
            if actual != digest:
                return "claimed_file_digest_does_not_match"
    except StableFileReadError:
        return "claimed_file_readback_unavailable"
    except (OSError, ValueError):
        # An inaccessible path cannot overturn a legacy existence-only
        # observation. A current content claim needs its stable digest.
        return "claimed_file_readback_unavailable" if digest else ""
    return ""


def _desktop_task_action_expectation(objective: str) -> dict[str, Any]:
    return {
        "objective": str(objective or "")[:500],
        "acceptance_criteria": ["steps_requested", "steps_completed"],
        "required_evidence": ["receipts"],
        "repair_hint": "rerun_desktop_task_with_effect_receipts",
        "allow_partial": True,
    }


def _say_before_working_a_page(objective: str, reply: str) -> None:
    """Say her reply before the first click, when the work is a page.

    LIVE 26 Sep: asked to say what a personality test would give her before
    she started, she wrote her answer before any page opened, and the person
    never saw it: the reply to a desktop objective is what the task produced,
    and hers was kept only as a body the task might type. A forecast shown
    after the result is not a forecast. A page does not type her reply, so on
    a page it is said first, where it was written.
    """
    said = str(reply or "").strip()
    if not said:
        return
    try:
        from core.agency.narrator import Narrator
        from core.conversation.page_interaction import page_interaction_target

        if page_interaction_target(objective):
            Narrator.say_everywhere(said)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.said_before_the_page", exc, severity="info", action="worked the page without saying it first")


async def _execute_desktop_objective_from_chat(
    user_message: str,
    *,
    cognitive_reply: str,
    her_reply_first: bool = False,
    her_reply_stands: bool = False,
    retained_board: WatchedGoal | None = None,
    came_to: Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]] | None = None,
) -> dict[str, Any] | None:
    """Execute a desktop objective through the generic desktop_task skill.

    This is the live desktop counterpart to proof runners: the UI request is
    first answered/planned by CognitiveEngine, then the actual consequential
    work is performed through Authority/Capability/desktop_task/computer_use.

    It is done as work of its own (interface/routes/chat_work_beside.py): one that outlives the turn goes on beside the
    conversation, and ``came_to`` is given what it came to when it ends.
    """
    if _blocks_consequential_desktop_execution(user_message):
        logger.info(
            "Desktop objective execution blocked by explicit non-execution/planning-only request."
        )
        return None
    # A turn that answers what a stopped task of hers asked them goes on with that task, its words added to the task's.
    answered = "" if retained_board else await asyncio.to_thread(_the_task_this_turn_answers, user_message)
    if retained_board is None and not answered and not (await asyncio.to_thread(
        _chat_preflight._looks_like_desktop_objective, user_message,
    )):
        return None

    # When this turn's work begins, so a report can only draw on records this
    # turn created (see _what_she_got_through).
    turn_began_at = time.time()
    objective = "\n".join(part for part in (answered, str(user_message or "").strip()) if part)
    # The visible desktop lane is already consuming the foreground Cortex turn.
    # A second hidden model synthesis inside desktop_task can starve the
    # generation gate and prevent any governed receipts from being emitted.
    # Research documents therefore use source-grounded synthesis by default;
    # explicit callers can still opt into model synthesis by invoking
    # desktop_task directly with allow_desktop_task_model_synthesis=True.
    allow_research_synthesis = False
    steps = []
    if retained_board is not None:
        target = retained_board.as_target()
        now = time.monotonic()
        target["deadline_at"] = now + retained_board.max_seconds
        target["finish_by"] = now + target["finishing_seconds"]
        steps.append({
            "action": "pursue_on_screen", "target": json.dumps(target), "critical": True,
            "reason": "Resume the retained game", "expect": "The same game continues",
        })
    action_expectation = _desktop_task_action_expectation(objective)
    desktop_params = {
        "objective": objective,
        "steps": steps,
        "desktop_execution_contract": True,
        "allow_heuristic_desktop_plan": True,
        "disable_outer_skill_retry": True,
        "foreground_request": True,
        "user_requested_action": True,
        "user_explicitly_authorized": True,
        "user_visible_desktop_action": True,
        "local_desktop_action": True,
        "verification_required": True,
        "predicted_outcome": "The requested visible desktop/file effect is verified after execution.",
        "action_expectation": action_expectation,
    }
    if her_reply_first:
        _say_before_working_a_page(objective, cognitive_reply)
    if retained_board is not None or _asks_to_watch(objective):
        # Asked to watch something else while something plays: it is stopped first (watching_together.stop_for_the_next).
        from core.skills.watching_together import stop_for_the_next

        await stop_for_the_next(objective)
    # What a person asks done on the desktop is work somebody asked for while it runs: what she does for herself, a game
    # of her own practice among it, gives way (core/runtime/work_somebody_asked_for.py). LIVE 29 November 2026 a game
    # asked for in En Croissant began while a practice game of hers was under way there, and both pressed its window.
    async def at_the_screen() -> Any:
        return await _chat_capability_inventory._execute_governed_live_skill(
            "desktop_task",
            desktop_params,
            objective=objective,
            extra_context={
                "origin": "desktop_ui",
                "source": "desktop_ui",
                "route": "chat.desktop_objective",
                "desktop_execution_contract": True,
                "allow_heuristic_desktop_plan": True,
                "disable_outer_skill_retry": True,
                "user_visible_desktop_action": True,
                "local_desktop_action": True,
                "verification_required": True,
                "allow_desktop_task_model_synthesis": allow_research_synthesis,
                "desktop_task_document_body": str(cognitive_reply or "").strip(),
                "cognitive_reply": str(cognitive_reply or "").strip(),
                "action_expectation": action_expectation,
            },
        )

    async def what_it_came_to(result: Any) -> dict[str, Any]:
        return await _what_a_desktop_objective_came_to(
            result, user_message=user_message, objective=objective, cognitive_reply=cognitive_reply,
            her_reply_first=her_reply_first, her_reply_stands=her_reply_stands, retained_board=retained_board,
            turn_began_at=turn_began_at,
        )

    from interface.routes.chat_work_beside import carried_out

    return await carried_out(objective, at_the_screen, what_it_came_to, came_to=came_to)


async def _what_a_desktop_objective_came_to(
    result: Any, *, user_message: str, objective: str, cognitive_reply: str, her_reply_first: bool,
    her_reply_stands: bool, retained_board: WatchedGoal | None, turn_began_at: float,
) -> dict[str, Any]:
    """The reply that the result of a governed desktop run makes, held to what the run's own steps show."""
    if not isinstance(result, dict):
        return {"ok": bool(result), "result": result, "status": "desktop_objective_unknown"}

    if _desktop_action_needs_reconciliation(result):
        result = {
            **result, "ok": False, "status": "awaiting_reconciliation",
            "manual_reconciliation_required": True, "retryable": False, "retry_safe": False,
        }
        if not her_reply_first and _what_the_pointing_came_to_goes_to_her_turn(result):
            # Pointing changes nothing there is to check: whether it was drawn is in its receipt, and hers to say.
            return {"ok": False, "status": "desktop_objective_pointing_read", "response": "", "result": result}
        return {
            "ok": False, "status": "desktop_objective_awaiting_reconciliation", "result": result,
            # Where her own record says what stopped her, that is what is said.
            "response": _what_she_needs_to_be_told(result)
            or "I couldn't verify what changed. Check the desktop before retrying this action.",
        }

    if result.get("ok"):
        verified, verification_reason = await asyncio.to_thread(_verified_desktop_task_result, result)
        if not verified:
            result = dict(result)
            result["ok"] = False
            result["status"] = "desktop_task_effect_evidence_missing"
            result["error"] = verification_reason

    governed_status = str(result.get("status") or "").strip()
    if governed_status in {"approval_required", "require_fresh_user_auth"}:
        approval = result.get("approval") if isinstance(result.get("approval"), dict) else {}
        return {
            "ok": False,
            "status": "approval_required",
            "response": (
                "This desktop action needs a fresh confirmation. Confirm it to retry "
                "the same request; all standing authority and governance checks still apply."
            ),
            "approval": approval,
            "result": result,
        }

    if not her_reply_first and _what_the_pointing_came_to_goes_to_her_turn(result):
        # Pointing, drawn or not: what it came to is beside her turn, and what is said of it is hers.
        return {"ok": bool(result.get("ok")), "status": "desktop_objective_pointing_read", "response": "",
                "result": result}
    if _the_page_goes_to_her_turn(result, objective):
        # No reply from here: the turn goes on into her cognition, with the page beside it.
        return {"ok": True, "status": "desktop_objective_page_read", "response": "", "result": result}
    if not result.get("ok") and not _asks_for_information(objective):
        for step in result.get("failures") or ():
            child = step.get("result") if isinstance(step, dict) and step.get("action") == "pursue_on_screen" else None
            board = child.get("board_input") if isinstance(child, dict) else None
            if isinstance(board, dict) and board.get("observed_board") is True and child.get("said"):
                # A failed native attempt already identifies the layer where it stopped.
                # Report its measured result instead of asking prose why the tool was absent.
                return {"ok": False, "status": "desktop_objective_failed", "response": child["said"], "result": result}
    need = "" if result.get("ok") else _what_she_needs_to_be_told(result)
    if need:
        # Stopped for want of being told something: what she asks is hers, held to the task's steps as every reply of
        # this lane is.
        await asyncio.to_thread(_kept_until_they_answer, objective, need)
        if retained_board is not None:
            return {"ok": False, "status": "desktop_objective_needs_person", "response": need, "result": result}
        told = await _her_turn_on_where_she_stopped(objective, need)
        if told:
            told = await _what_her_steps_leave(objective, told, result.get("receipts"))
            return {"ok": False, "status": "desktop_objective_needs_person", "response": told, "result": result}
    if result.get("played"):
        from core.conversation.action_episode import recorded_action_account

        if result.get("steps_requested") == 1 and result.get("ok") is True:
            _outcome, account = recorded_action_account(result)
            if account:
                return {"ok": True, "status": "desktop_objective_completed",
                        "response": "\n\n".join(account), "result": result}
        # A game played on their screen: how it went is hers to tell, in her own turn, from the game's record, as a
        # person tells how a game went. LIVE 21 November 2026 the record was served as her reply ("Played a game: 20
        # move(s) of mine and 20 of theirs; it ended over", then every line she had said as she played, again). Handed
        # on with no reply, the turn found none: this lane is the one that answers a desktop objective.
        record = str(result.get("evidence") or "").strip()
        told = "" if retained_board is not None else await _her_account_of_a_game(objective, record)
        # Held to the task's steps as every reply of this lane is. LIVE 23 November 2026, a game that ended at no move
        # was told as "I'm looking at an empty white screen ... Let me click on the En Croissant icon", none of it done.
        if told:
            kept = result.get("receipts")
            steps = [*(kept if isinstance(kept, list) else []), {"action": "desktop_task", "ok": bool(result.get("ok")),
                                                                 "effect_evidence": record}]
            told = await _what_her_steps_leave(objective, told, steps)
        return {"ok": bool(result.get("ok")),
                "status": "desktop_objective_completed" if result.get("ok") else "desktop_objective_failed",
                "response": told or record, "result": result}
    if retained_board is None and not her_reply_first and _what_it_came_to_goes_to_her_turn(result, objective):
        # The same for a step that did not complete: what it came to is beside her turn, and the answer is hers.
        return {"ok": False, "status": "desktop_objective_failure_read", "response": "", "result": result}
    status = "desktop_objective_completed" if result.get("ok") else "desktop_objective_failed"
    completed = int(result.get("steps_completed") or 0)
    requested = int(result.get("steps_requested") or 0)
    summary = str(result.get("summary") or "").strip()
    observation = _desktop_task_observation(result)
    research_response = _desktop_task_research_response(
        result,
        completed=completed,
        requested=requested,
    )
    told_in_her_words = False
    if result.get("ok") and (research_response or result.get("beside")):
        response = (await her_answer_before_it_plays(objective, _desktop_deliverable_text(result) or summary,
                                                     opened=str(result.get("opened") or ""))
                    if result.get("beside") else research_response)  # going on beside: her own turn answers
        if _asked_to_watch_and_nothing_plays(result, objective):
            # Asked to watch it with them, and nothing plays: what she found is told in her own words, not the page's.
            response = await her_answer_when_nothing_plays(objective, research_response)
            told_in_her_words = True
    elif result.get("ok"):
        # Lead with WHAT SHE SAW, not with the step count.
        #
        # Live 2026-07-27, "read my screen and tell me what you actually see"
        # succeeded — 1/1 governed steps — and the person was handed
        # "Desktop task completed 1/1 governed computer-use steps through
        # heuristic_compat planning." The observation was in the receipt the
        # whole time. A step count is what the machine did; the answer is
        # what it found, and the question was the second one.
        if observation and _perception_needs_her_own_answer(result, objective):
            # A SPECIFIC question about the screen is not answered by a
            # description of the screen.
            #
            # Live 2026-08-04: "what was that repo you saw on my screen?"
            # came back as "Aura is in front. Behind it, partly visible:
            # Claude and Google Chrome…" — a correct description, and not
            # the answer. The repo name was sitting inside the evidence.
            #
            # The read has happened and is retained, so returning no reply
            # here is not a loss: the turn continues into cognition, which
            # receives the perception and answers the question that was
            # actually asked. Only a plain "what's on my screen" is served
            # by the description, and that one is served natively.
            response = ""
        elif observation:
            # A perception answers with what was SEEN and stops there. The
            # step count is bookkeeping about the machinery; appending it to
            # "Chrome is in front, showing …" turns an answer back into a
            # progress report, and nobody asked how many steps it took to
            # look at their own screen, and the same holds for any observation.
            # What it observed, and not the ledger after it: "Reached it: '256' appeared after 25 move(s). ...
            # (Completed 1/1 governed desktop steps.)" (LIVE 2026-08-26) read the machinery's count out after the answer.
            # A word list (_AN_OUTCOME: "done", "failed", "could not" ...) decided which observations kept the count, and
            # on 17 November 2026 her record held "failed" wrong more than once, which the formed constraint refuses.
            # Nobody asked how many governed steps anything took.
            response = observation
        else:
            # What was PRODUCED, not how many steps produced it.
            #
            # Live 2026-07-30 demo: "open the Notes app and write a note where
            # you write a paragraph describing yourself" was answered with
            # "Desktop task completed 2/2 governed computer-use steps through
            # heuristic_compat planning. Completed 2/2 governed desktop steps."
            # The note WAS written. Nothing in the reply showed it, so Bryan
            # asked again — the task had succeeded and the answer made it look
            # like it had not.
            #
            # The same lesson is already written three branches up for
            # perceptions: nobody asked how many steps it took to look at
            # their own screen. Nobody asked how many steps it took to write a
            # paragraph either. They asked for the paragraph.
            produced = _desktop_deliverable_text(result)
            step_note = f"Completed {completed}/{requested} governed desktop steps."
            # Whether the effects were actually proven, so a completed action is
            # never dropped for lack of a quotable deliverable.
            verified_effects, _verification_reason = await asyncio.to_thread(_verified_desktop_task_result, result)
            if produced:
                # A summary that only counts steps is machinery, and prepending
                # it to a real deliverable puts internal vocabulary in front of
                # the answer: "Desktop task completed 2/2 governed computer-use
                # steps through heuristic_compat planning. Here is what I
                # wrote: ..." — the planner's identifier, in a sentence to a
                # person. The deliverable is the answer; when the summary says
                # nothing about the world, it leads with nothing.
                if _is_step_bookkeeping_only(summary) or str(
                    result.get("concluded") or ""
                ).strip():
                    # Her verdict is the answer; "Worked through ... over 20
                    # round(s), then stopped: no_progress. Here is what I
                    # wrote:" in front of it was the tool's ledger.
                    response = produced
                elif result.get("planner") == "browser_pursuit":
                    # What she did on the page and why, which she did not write (LIVE 2026-10-20 13:27).
                    response = f"{summary}\n\n{produced}"
                else:
                    response = f"{summary or 'Done.'} Here is what I wrote:\n\n{produced}"
            elif _is_step_bookkeeping_only(summary):
                # Live 2026-08-10: "can you read text that is only pixels?
                # answer yes or no, then tell me how you know" was answered
                # with "Desktop task completed 1/1 governed computer-use steps
                # through heuristic_compat planning. Completed 1/1 governed
                # desktop steps." — the step count TWICE, in the branch whose
                # own comment says to report what was produced instead of it.
                #
                # The bookkeeping is still not an answer. But deferring by
                # returning "" was too blunt and regressed a real case the same
                # day: a desktop task that COMPLETED and verified its effects,
                # with no text deliverable to quote ("open Notes and write a
                # note saying Hello"), produced an empty reply — and an empty
                # reply is falsy at the caller, so a successful, receipt-verified
                # action fell through to cognition as though nothing had
                # happened. That both wasted a foreground model pass and put the
                # turn back into the lane whose failures this branch exists to
                # avoid.
                #
                # So: defer only when there is genuinely nothing to report.
                # When the effects were verified, say plainly that the thing was
                # done — once, in her own voice, without the step count.
                if verified_effects:
                    # Lead with the plain fact, and keep the executor's summary
                    # behind it as the evidence that it happened. When there is
                    # no text deliverable to quote, "it is done" IS the answer,
                    # and the receipt line is what makes it checkable rather
                    # than a claim.
                    # LIVE, 2026-08-10: "Done — Desktop task completed 1/1
                    # governed computer-use steps through heuristic_compat
                    # planning." The receipt line was meant to make the claim
                    # checkable, and a step count with a planner identifier in
                    # it checks nothing a person can use — it just puts the
                    # engineering log in the sentence. What makes "it is done"
                    # checkable is WHAT was done: the file that now exists.
                    effect_line = _desktop_effect_summary(result)
                    # An ANSWER is not an effect receipt.
                    #
                    # LIVE, 2026-08-10: "Look at what's on my screen right now
                    # and tell me what the paper is about. What is the actual
                    # mechanism they use?" — a question about a bioRxiv preprint
                    # — was answered "Done — the desktop steps completed and
                    # their effects verified."
                    #
                    # The lane took a reading, verified that the reading
                    # happened, and reported the verification. "Did you do it"
                    # and "what is it" are different questions, and a receipt
                    # only answers the first. Deferring here sends the turn to
                    # cognition, which has the reading and can answer from it.
                    if _asks_for_information(user_message):
                        response = ""
                    else:
                        response = (
                            f"Done — {effect_line}"
                            if effect_line
                            else "Done — the desktop steps completed and their effects verified."
                        )
                else:
                    response = ""
            else:
                response = (
                    f"{summary or 'I completed the requested desktop task through governed desktop control.'} "
                    f"{step_note}"
                )
    else:
        error = _in_words(str(result.get("error") or result.get("status") or "it failed").strip())
        # Her own account of what came of it leads, where she gave one; the
        # machinery's name for the lane it went through is nobody's business.
        # LIVE 2026-10-06 three games played by a rule ended "I routed this
        # through CognitiveEngine and the governed desktop task lane, but it
        # did not complete: pursuit_interrupted:TargetClosedError."
        told = str(result.get("concluded") or "").strip()
        response = (
            (told if "without a cause" in error else f"{told} The rest did not complete: {error}.")
            if told
            else f"This did not complete: {error}. {_what_she_got_through(completed, requested, since=turn_began_at)} "
            "I am not claiming it was done."
        )
        # A partial task can still hold the answer, and withholding it is its
        # own failure.
        #
        # LIVE, 2026-08-10: "count how many .py files are in <dir> ... Tell me
        # the number" completed 2/2 steps, read 9, wrote 9 to the right file,
        # and replied only "semantic completion incomplete:
        # requested_source_count_found" — a checker correctly reporting that
        # the number was missing from the reply, while the number sat in a
        # verified receipt one function away. The person was told the task
        # failed and never told the answer it had found.
        partial = _desktop_deliverable_text(result)
        tally = _how_many_as_asked(result.get("picked"))
        if told and tally:
            # Her own account says how each part ended; the machinery's name for the part that fell short ("step 3
            # not ok (2/3 steps)") adds nothing a person can use. LIVE 2026-10-08 it closed three games' account.
            response = f"{told}\n\n{tally}"
        elif her_reply_stands and not told and str(cognitive_reply or "").strip() and _asks_for_information(user_message):
            # Her answer to the question, written before the step ran and passed by her gates, is the reply; a step
            # that then failed does not answer for her. What it came to is her failed call on her record, which her
            # reply check holds her to. LIVE 17 November 2026, 08:55, a private window in front: her answer said
            # nothing was read from the screen, the step after it was refused, and its "This did not complete: ...
            # I am not claiming it was done." was served in her answer's place.
            response = str(cognitive_reply).strip()
        elif partial:
            # A failure with no cause carries nothing for the person: what she got through says what was not done.
            # LIVE 2026-10-07 three games' outcomes were followed by "The rest did not complete: desktop task
            # reported failure without a cause (status=failed) (0/1 steps)."
            response = (
                f"{partial}\n\nThat much is verified, and I claim no more than it says."
                if "without a cause" in error
                else f"{partial}\n\n"
                f"That much is verified. The rest did not complete: {error} "
                f"({completed}/{requested} steps)."
            )
    # Every sentence of the reply held against the steps this task ran, read by meaning
    # (core/epistemics/what_her_record_refutes.py). A pattern per action used to find "I opened Notes" in the reply and
    # append "Correction: I said I opened an app ..." in her first person; a phrasing no pattern knew went out unread.
    response = await _what_her_steps_leave(objective, response, result.get("receipts"))
    if not told_in_her_words and _asked_to_watch_and_nothing_plays(result, objective):
        # Asked to find something and watch it, and it did not get there: what happened is told in her own words, with
        # the trace as evidence. LIVE 7 November 2026 the trace went out as her reply ("I got as far as
        # https://www.youtube.com/@allenpan and stopped: the page stopped changing. what the page draws ..."); LIVE 8
        # November 2026 again, from a pursuit counted as done because its search had landed ("I got as far as
        # https://www.youtube.com/results?search_query=Joel+Haver and stopped: nothing I chose could be done").
        response = await her_answer_when_nothing_plays(objective, str(response or ""))
    return {
        "ok": bool(result.get("ok")),
        "status": status,
        "response": response,
        "result": result,
    }


async def _what_her_steps_leave(objective: Any, response: Any, steps: Any) -> Any:
    """``response`` with each sentence the task's own steps refute taken out; what they say goes to her turn asked
    again (core/brain/her_turn_as_asked.py). The task is what she was handed the request with, so a task that ran no
    step is a record too: nothing asked for was done."""
    from core.conversation.unbacked_work_claims import unbacked_work_claims
    from core.epistemics.turn_effects import step_effect_custody
    from core.epistemics.what_her_record_refutes import sentences_these_calls_refute
    from interface.routes.chat_turn_evidence import _correct_unevidenced_action_claims

    calls = [{"tool": "desktop_task", **step_effect_custody(step)}
             for step in (steps if isinstance(steps, list) else [])
             if isinstance(step, dict) and isinstance(step.get("action"), str) and step["action"].strip()]
    if not str(response or "").strip():
        return response
    direct = await asyncio.to_thread(unbacked_work_claims, str(response), user_message=str(objective or ""))
    try:
        # A desktop task is work on the machine: what it was asked for is met only there.
        refuted = await asyncio.to_thread(sentences_these_calls_refute, str(response), calls, str(objective or ""),
                                          [] if calls else ["desktop_task"], True, allow_inference=False)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.desktop_steps_refute", exc, severity="warning",
                           action="retained the grammatical commitment check")
        refuted = []
    return _correct_unevidenced_action_claims(response, objective, [*direct, *refuted])


_STEP_BOOKKEEPING_RE = re.compile(
    r"^\s*(?:desktop task\s+)?(?:completed|finished|executed)\s+\d+\s*/\s*\d+\s+"
    r"governed[\w\s-]*steps?\b[^.]*\.?\s*$",
    re.IGNORECASE,
)


def _is_step_bookkeeping_only(summary: str) -> bool:
    """True when a desktop summary reports step counts and nothing else.

    The desktop lane's own summary string is frequently a step count. Pasting
    it in front of the step sentence produced replies that stated the count
    twice and answered nothing — see the call site.
    """
    text = str(summary or "").strip()
    if not text:
        return True
    return bool(_STEP_BOOKKEEPING_RE.match(text))


def _desktop_task_research_response(
    result: dict[str, Any],
    *,
    completed: int,
    requested: int,
) -> str:
    research = result.get("research")
    if not isinstance(research, dict) or research.get("error"):
        return ""
    sources = [s for s in (research.get("sources") or []) if isinstance(s, dict)]
    synthesis = str(research.get("synthesis") or research.get("summary") or "").strip()
    if not synthesis and not sources:
        return ""
    query = str(research.get("query") or "the requested topic").strip()
    # Shape the answer before deciding which citations it still carries.
    # A synthesis may cite all sources after the clipping boundary; checking
    # the unshaped text would then suppress the only citations the user sees.
    body = _clip_reply_to_sentence(synthesis, 1200)
    source_bits: list[str] = []
    for source in sources[:3]:
        title = str(source.get("title") or source.get("url") or "").strip()
        url = str(source.get("url") or "").strip()
        if title and url and title != url:
            source_bits.append(f"{title} ({url})")
        elif title or url:
            source_bits.append(title or url)
    # The synthesis usually ends with its own "Sources opened or consulted"
    # list, and this function appended a second one regardless. Live
    # 2026-07-30 00:33 Bryan's reply carried all three sources twice, the
    # second copy introduced by a sentence fragment. Only add the sentence when
    # the sources are not already in the text — checked against the URLs
    # themselves rather than a heading, so a reworded heading cannot
    # reintroduce the duplicate.
    missing_source_bits = []
    for bit in source_bits:
        url = bit.rpartition("(")[2].rstrip(")")
        if not url:
            url = bit
        if url not in body:
            missing_source_bits.append(bit)
    if missing_source_bits:
        source_sentence = " Sources: " + "; ".join(missing_source_bits) + "."
    elif source_bits:
        source_sentence = ""
    else:
        source_sentence = " No source URL was available in the receipt."
    step_sentence = f" Completed {completed}/{requested} governed desktop steps."
    # Clipped at a sentence, not a character count. The 1200-char cut landed
    # mid-clause — "where they differ I should" — and then ran a "Sources:"
    # fragment onto the stump.
    return (
        f"I completed the research-backed desktop task for {query}. "
        f"{body}"
        f"{source_sentence}"
        f"{step_sentence}"
    )


_DESKTOP_DELIVERABLE_MAX_CHARS = 1200

_ASKS_FOR_INFORMATION_RE = re.compile(
    r"\b(?:what|who|when|where|why|which|how)\b"
    r"|\b(?:tell|show|explain|describe|summari[sz]e|read)\s+(?:me|it|this|that|the)\b"
    r"|\bwhat(?:'s| is)\s+(?:it|this|that|on)\b"
    r"|\byour\s+(?:opinion|take|thoughts?|view)\b"
    r"|\bdo\s+you\s+(?:think|agree|reckon)\b",
    re.IGNORECASE,
)

# The verb has to be doing the commanding. As a bare alternation this excluded
# "how does copy-on-write work?", "what does open() do in python?" and "where
# did you put the report?" from being questions, because the word appeared
# somewhere in them.
_ASKS_FOR_INFORMATION_EXCLUSION_RE = re.compile(
    # an imperative: the verb starts the sentence or follows a connective
    r"(?:\A|[.;!?]\s+|\b(?:please|then|also|and|now|first)\s+)"
    r"(?:put|copy|paste|save|write|create|make|move|rename|delete|open|quit|"
    r"close|set|install)\b\s+\S"
    # a request framed as a question but asking for the action
    r"|\b(?:can|could|would|will|why\s+don'?t)\s+you\s+(?:please\s+)?"
    r"(?:put|copy|paste|save|write|create|make|move|rename|delete|open|quit|"
    r"close|set|install)\b"
    r"|\b(?:i\s+(?:want|need)\s+you\s+to|go\s+ahead\s+and)\s+"
    r"(?:put|copy|paste|save|write|create|make|move|rename|delete|open|quit|"
    r"close|set|install)\b",
    re.IGNORECASE,
)


#: Being asked to tell the person something: "and tell me what the answers say", "then show me what it says".
_TELLS_HER_TO_TELL_RE = re.compile(
    r"\b(?:tell|show|explain|describe|summari[sz]e)\s+(?:me|us)\s+(?:what|who|when|where|why|which|how|whether|if|about)\b",
    re.IGNORECASE,
)


def _asks_for_information(user_message: object) -> bool:
    """True when the person asked a question the reply has to answer."""

    text = str(user_message or "").strip()
    if not text or not _ASKS_FOR_INFORMATION_RE.search(text):
        return False
    # An action that comes with being told something still asks to be told it: LIVE 12 November 2026, "Can you open
    # the thread there about visiting Nazi-occupied France as a tourist and tell me what the answers say?" read as
    # a request to open a thread, and the account of opening it was served.
    if _TELLS_HER_TO_TELL_RE.search(text):
        return True
    return not _ASKS_FOR_INFORMATION_EXCLUSION_RE.search(text)


def _a_page_she_read_awaits_her_answer() -> bool:
    """Whether this turn holds a page her browser ended on for the question (core/conversation/turn_evidence_custody)."""
    from core.conversation.turn_evidence_custody import a_page_she_read_awaits_her_answer

    return a_page_she_read_awaits_her_answer()


def _the_page_goes_to_her_turn(result: dict[str, Any], objective: str) -> bool:
    """When a page she worked through ends a question, it goes beside her turn as a source; whether it went.

    LIVE 11 November 2026, asked "tell me what the top thread is about" on r/nosleep, she reached the subreddit and
    stopped because she could read the thread, and her reason for stopping was the reply: "The page loaded past the
    gate and I can already read the top thread's title and opening — no further navigation needed." Her reason for
    stopping is not an answer. The page she ended on is given to her turn as what she read, labelled with where and
    when, as a page fetched for her check is (core/conversation/what_the_world_says.py), and her own turn answers the
    question. A pursuit that ended on a checked forecast keeps its verdict, and a task that asked nothing keeps its
    account.
    """
    # Any end but a checked verdict: LIVE 12 November 2026 she read an AskHistorians thread until her rounds ran out,
    # with no stop of her own, and was served the account of the rounds instead of an answer.
    if not (result.get("ok") and result.get("planner") == "browser_pursuit"
            and result.get("concluded_from") != "outcome" and _asks_for_information(objective)):
        return False
    text = str(result.get("read_text") or result.get("result_text") or "").strip()
    if not text:
        return False
    from core.conversation.turn_evidence_custody import (
        READ_IN_HER_BROWSER,
        record_turn_grounding,
        record_turn_world_evidence,
        record_turn_world_source,
    )
    from core.conversation.what_the_world_says import WorldEvidence, WorldSource

    url = str(result.get("url") or "").strip()
    source = WorldSource(origin=f"{READ_IN_HER_BROWSER}{time.strftime('%H:%M on %d %B %Y')}", title=url,
                         location=url, text=text, full_text=text)
    rendered = WorldEvidence(sources=[source], read=[url] if url else []).render()
    if not record_turn_world_evidence(rendered):
        return False
    record_turn_grounding(rendered)
    record_turn_world_source(source)
    logger.info("The page she ended on (%s, %d chars) goes to her turn to answer from.", url, len(text))
    return True


def _what_the_pointing_came_to_goes_to_her_turn(result: dict[str, Any]) -> bool:
    """Whether a step asked to point at something pointed or could not, which makes the reply hers. What it came to
    reaches her as its receipt, in the record of what she did in the turn (core/conversation/surface_disposition.py,
    what_she_did_this_turn); a pointing step's own account was "Done - ..." or the lane's failure sentence, in her place.
    """
    # Not "status": LIVE 16 November 2026 her capability engine had written "success_verified" over it, and Bryan saw
    # the ring drawn and was given "Done - the desktop steps completed and their effects verified."
    if not isinstance(result.get("highlight"), dict) or result.get("pointing") not in {"pointed_on_screen",
                                                                                         "pointing_refused"}:
        return False
    logger.info("Her pointing (%s) is hers to speak of; its receipt is in the turn's record.", result["pointing"])
    return True


def _what_it_came_to_goes_to_her_turn(result: dict[str, Any], objective: str) -> bool:
    """When a step for a question did not complete, the reply is hers; whether it is.

    LIVE 14 November 2026: asked "What is on my screen right now?" with a private window up, her screen read was
    refused, and the person was given this lane's sentence, "This did not complete: read screen text failed: ... I am
    not claiming it was done." A question is hers to answer, as it is when a step succeeds (an answer is not an effect
    receipt, above). What the step came to reaches her model as the call she made and what it came back with
    (core/conversation/surface_disposition.py, her_calls_this_turn), and her reply check as grounding. Her own account
    of a pursuit keeps its place, and so does a part of the answer the step did produce.
    """
    if result.get("ok") or not _asks_for_information(objective):
        return False
    if str(result.get("concluded") or "").strip() or _desktop_deliverable_text(result):
        return False
    from core.conversation.turn_evidence_custody import record_turn_grounding

    error = _in_words(str(result.get("error") or result.get("status") or "it failed").strip())
    completed, requested = int(result.get("steps_completed") or 0), int(result.get("steps_requested") or 0)
    # To her reply check only: a reading of the runtime's in her prompt said again what her call's result says, and
    # told her what she may claim (17 November 2026).
    record_turn_grounding(f"The desktop step for this question did not complete: {error}. {completed} of {requested} "
                          "step(s) completed.")
    logger.info("What the desktop step came to is hers to speak of: %s", error[:120])
    return True


def _desktop_effect_summary(result: Any) -> str:
    """What a verified task actually changed, in words a person can check.

    Reads the receipts for effects with a name — a path written, a folder
    created, an app opened — rather than repeating how many steps ran.
    """

    if not isinstance(result, dict):
        return ""
    # Built from typed effect claims, not assembled by hand here.
    #
    # The hand-assembled version knew four actions and read receipt fields
    # directly, so it could be made to overstate by any receipt shape it did
    # not anticipate — and it was a fifth place that had to be taught what an
    # effect is. render_effect_claims cannot overstate: a completed claim
    # without a receipt raises at construction, so the sentence has no way to
    # contain one.
    try:
        from core.conversation.effect_claim import render_effect_claims

        return render_effect_claims(result.get("receipts"))
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat", exc)
        return ""


def _pursuit_account(result: dict) -> list[str]:
    """What she did on the page, in her words, and what the page says now.

    The narration is per-round: the item she was reading, what she picked, and
    why she picked it. That is the deliverable of working a page, in the same
    way a written paragraph is the deliverable of writing one.
    """

    lines: list[str] = []
    # Hers first: what she made of it once it was finished.
    #
    # This went last, and the account is clipped to a maximum length, so the
    # verdict was the thing cut. LIVE 2026-09-29: she read her result, held it
    # against what she had predicted and said so out loud, and the reply ended
    # mid-sentence sixteen items earlier with nothing about the outcome. What
    # was asked for is the verdict; the working is what supports it.
    concluded = str(result.get("concluded") or "").strip()
    if concluded:
        # And only hers, where there is one. Each answer and its reason
        # already reached the person as it was made, one bubble a question;
        # listed again under the verdict they were a dump of the rounds with
        # the evidence strings showing (LIVE 2026-10-01: "Q1, Q2, ... (when
        # something served connection I took it 385 times out of 403 ...)").
        return [concluded]
    narration = result.get("narration")
    if isinstance(narration, list):
        for entry in narration:
            if not isinstance(entry, dict):
                continue
            # Her own sentence per answer where the round produced them: the
            # question as the page puts it, where she placed herself on it, and
            # why. A round of eight answers has eight of these, and the
            # round-level line below has one heading and eight control names.
            said = [
                " ".join(str(one).split())
                for one in (entry.get("said") or [])
                if str(one or "").strip()
            ]
            if said:
                lines.extend(said)
                continue
            chose = [str(choice) for choice in (entry.get("chose") or []) if choice]
            if not chose:
                continue
            asked = str(entry.get("asked") or "").strip()
            why = str(entry.get("why") or "").strip()
            line = f"{asked} — {', '.join(chose)}" if asked else ", ".join(chose)
            if why:
                line += f" ({why})"
            lines.append(line)
    ending = str(result.get("result_text") or "").strip()
    if ending:
        # The tail, not the head: a result page repeats its navigation before
        # it says anything, and what a page concludes with is what it is for.
        lines.append("The page ends with:\n" + ending[-600:].strip())
    return lines


def _how_many_as_asked(picked: Any) -> str:
    """How several picked items ended, in a sentence a listener can follow: won, played for a score as asked, not won in
    the time each had, not found; "" for fewer than two.

    LIVE 2026-10-10 "Of the four, one ended the way you asked; for one, what you asked could not apply, and one could
    not be had anywhere": which was which, and the fourth, left to the listener.
    """
    if not isinstance(picked, list) or len(picked) < 2:
        return ""
    had = [p for p in picked if isinstance(p, dict) and p.get("had")]
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    nothing_to_win = [p for p in had if p.get("could_not_apply")]
    done_so = [p for p in nothing_to_win if p.get("as_asked", p.get("completed"))]
    won = [p for p in had if p not in nothing_to_win and p.get("as_asked", p.get("completed"))]
    not_won = [p for p in had if p not in nothing_to_win and p not in won]
    missing = len(picked) - len(had)
    of = words.get(len(picked), str(len(picked)))
    if len(won) == len(picked):
        return f"All {of} ended the way you asked: I won each."

    def n(count: int) -> str:
        return words.get(count, str(count))

    parts = []
    if won:
        parts.append(f"I won {n(len(won))}")
    if done_so:
        parts.append(f"{n(len(done_so))} had nothing to win, and I did as you said for {'it' if len(done_so) == 1 else 'them'}")
    if len(nothing_to_win) > len(done_so):
        parts.append(f"{n(len(nothing_to_win) - len(done_so))} had nothing to win")
    if not_won:
        parts.append(f"{n(len(not_won))} I did not win in the time {'it' if len(not_won) == 1 else 'each'} had")
    if missing:
        parts.append(f"{n(missing)} I could not find anywhere")
    said = parts[0] if len(parts) == 1 else "; ".join(parts[:-1]) + "; and " + parts[-1]
    return f"Of the {of} picked: {said}."


def _desktop_deliverable_text(result: Any) -> str:
    """The text a desktop task actually wrote, if it wrote any.

    A task that produced content has a deliverable, and the deliverable is
    the answer. Step counts describe the machinery that produced it, which is
    the thing the person is least interested in once it worked.

    Reads the per-step receipts rather than the summary, because the summary
    is written by the planner and describes its own execution.
    """
    if not isinstance(result, dict):
        return ""
    receipts = result.get("receipts")
    if not isinstance(receipts, list):
        return ""
    written: list[str] = []
    for receipt in receipts:
        if not isinstance(receipt, dict):
            continue
        # A read produces a FINDING, and the finding is the answer. "Count how
        # many .py files are in <dir>, then write that ... Tell me the number"
        # completed 2/2 steps with the right count in the right file, and the
        # reply said only that it had run — so the semantic verifier correctly
        # reported "requested_source_count_found" incomplete. The number was in
        # the receipt the whole time.
        if str(receipt.get("action") or "").strip() == "list_directory":
            if not receipt.get("ok"):
                continue
            inner = receipt.get("result")
            payload = inner if isinstance(inner, dict) else receipt
            count = payload.get("count")
            names = payload.get("names")
            if type(count) is not int:
                continue
            line = f"{count} file(s) matching {payload.get('pattern') or '*'}"
            path = str(payload.get("path") or "").strip()
            if path:
                line += f" in {path}"
            if isinstance(names, list) and names:
                line += ":\n" + "\n".join(f"  {name}" for name in names)
            written.append(line)
            continue
        if str(receipt.get("action") or "").strip() != "type":
            continue
        if not receipt.get("ok"):
            # A step that did not verify did not write anything, and quoting
            # its intended text as "what I wrote" would be the false-success
            # claim wearing a friendlier face.
            continue
        # The executor payload is nested under "result"; the top level is the
        # step record. Check both so a shape change does not silently return
        # nothing and fall back to the step count.
        inner = receipt.get("result")
        typed = None
        if isinstance(inner, dict):
            typed = inner.get("typed")
        if not isinstance(typed, str):
            typed = receipt.get("typed")
        if not isinstance(typed, str):
            continue
        text = typed.strip()
        # Keystroke-level fragments are not a deliverable; a paragraph is.
        if len(text) >= 40:
            written.append(text)
    if not written and any(
        isinstance(receipt, dict)
        and str(receipt.get("action") or "").strip() == "browse_pursue"
        for receipt in receipts
    ):
        # Working a page produces an account, not a file.
        #
        # This function knew how to quote a paragraph she typed and how to
        # report a directory listing, and nothing about a pursuit — so a run
        # that answered most of a sixty-item questionnaire had no deliverable
        # and the reply fell back to counting steps. What she chose, and why,
        # is what happened; the page's own words are what it said back.
        # An account of work she was asked to narrate is not a quotation, and
        # the cap below is for quotations.
        #
        # 1,200 characters is the right size for "here is the paragraph I wrote
        # into your file". An instrument of sixty items answered as herself is
        # sixty sentences, and the cap kept three of them: LIVE 2026-09-29, the
        # reply ended mid-word inside her reason for the third round, with her
        # verdict, twenty-nine answers and the result all cut. How long the
        # account runs is set by how many questions the page asked, which is the
        # request. Each line in it is bounded where it is written.
        return "\n\n".join(_pursuit_account(result)).strip()
    if not written:
        return ""
    body = "\n\n".join(written).strip()
    if len(body) > _DESKTOP_DELIVERABLE_MAX_CHARS:
        body = _clip_reply_to_sentence(body, _DESKTOP_DELIVERABLE_MAX_CHARS)
    return body


def _clip_reply_to_sentence(text: str, limit: int) -> str:
    """Clip to a sentence boundary, falling back to a word boundary."""
    try:
        from core.skills.desktop_task import DesktopTaskSkill

        return DesktopTaskSkill._clip_to_sentence(text, limit)
    except _CHAT_RECOVERABLE_ERRORS:
        body = " ".join(str(text or "").split())
        if len(body) <= limit:
            return body
        window = body[:limit]
        cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
        if cut >= limit // 2:
            return window[: cut + 1].strip()
        cut = window.rfind(" ")
        return (window[:cut] if cut >= limit // 2 else window).rstrip(" ,;:-—") + "…"


def _perception_needs_her_own_answer(result: dict[str, Any], objective: str) -> bool:
    """Whether this screen question wants an answer rather than a description.

    "What's on my screen?" wants the description, and gets it natively — a
    screen is read by the OS, and spending a model generation to narrate
    text the accessibility API already returned buys nothing.

    "What was that repo?", "is the build passing?", "read me the exact
    wording" all want something FOUND in the reading. Handing those a tour
    of the window stack answers a question nobody asked.
    """
    if not result.get("observation_meta"):
        return False
    try:
        from core.perception.observation_evidence import AnswerShape, answer_shape_for

        return answer_shape_for(objective) is not AnswerShape.DESCRIBE
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation(
            "chat",
            exc,
            action="served the screen description because answer shape was undecidable",
        )
        return False


def _desktop_task_observation(result: dict[str, Any]) -> str:
    """The content a desktop task OBSERVED, as opposed to what it did.

    A read-the-screen task returns its finding inside the step receipts,
    while the top-level `summary` describes the mechanism ("completed 1/1
    governed computer-use steps through heuristic_compat planning"). Handing
    someone the mechanism when they asked what is on their screen is the
    receipt standing in for the answer.
    """
    # A PERCEPTION is DESCRIBED, never pasted.
    #
    # Measured live 2026-08-04. The scraping below reaches into the receipts
    # for the first string it can find, and for a screen read that string is
    # `result.text` — the whole accessibility dump. It was handed back as the
    # reply verbatim: "E / 0:21 / Claude / File / Edit / View / Window /
    # Help / *", forty lines of window furniture, in answer to "can you tell
    # me what you see on the screen?".
    #
    # The scrape was itself a fix (2026-08-03) for the opposite failure, a
    # step count standing in for the answer. Both are the same mistake in
    # different directions: the receipt standing in for what was seen. What
    # a person asked for is neither the buffer nor the bookkeeping — it is
    # the reading, said plainly, which desktop_task now builds natively from
    # the capture and carries here.
    described = str(result.get("observation_description") or "").strip()
    if described:
        return described
    if result.get("observation_meta"):
        # A perception happened but produced no description. There is
        # nothing honest to scrape — the capture is the one thing that must
        # not be pasted — so say nothing and let the caller stay factual.
        return ""

    observation_keys = (
        # What a step said about itself, first. An action that reports in
        # words — "Reached it: '128' appeared after 47 moves" — has already
        # answered the person, and reaching past it for a screen buffer or a
        # step count is the same mistake this function exists to avoid, in a
        # third direction.
        "said",
        "observation",
        "screen_text",
        "accessibility_text",
        "text",
        "output",
        "content",
    )

    def _first_observation(entry: dict[str, Any], depth: int = 0) -> str:
        for key in observation_keys:
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        # The reading lives one level down. desktop_task returns `receipts`,
        # each carrying the executor's own payload under `result` — and a
        # screen read fills `text` there while leaving the receipt's own
        # `screen_text` empty. Checking only for a string at the top meant the
        # dict was skipped and the observation was never found: live on
        # 2026-08-03 a completed read of a Chrome window was reported as
        # "Desktop task completed 1/1 governed computer-use steps".
        nested = entry.get("result")
        if depth < 2 and isinstance(nested, dict):
            return _first_observation(nested, depth + 1)
        return ""

    candidates: list[str] = []
    steps: list[Any] = []
    for container in ("steps", "step_results", "receipts"):
        value = result.get(container)
        if isinstance(value, list):
            steps.extend(value)
    for step in steps:
        if not isinstance(step, dict):
            continue
        found = _first_observation(step)
        if found:
            candidates.append(found)
    for key in observation_keys:
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())
    for candidate in candidates:
        # Skip the executor's own bookkeeping phrasing.
        lowered = candidate.casefold()
        if lowered.startswith(("desktop task completed", "completed ")):
            continue
        if len(candidate) < 3:
            continue
        return candidate[:1200]
    return ""
