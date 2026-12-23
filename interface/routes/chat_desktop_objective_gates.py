"""interface/routes/chat_desktop_objective_gates.py — the execution chokepoints.

Two gates lifted out of ``_api_chat_turn``, where they were closures over the
turn's state. Their captured names are parameters and their bodies are
unchanged — statement for statement and docstring word for docstring word,
checked before the move.

They matter for a reason the size of the file has nothing to do with: every
reply exit routes through the chokepoint, so an objective cannot be executed
twice and a lane cannot claim it did something it did not. That is easier to
test as a function than as a closure inside a 4,000-line handler.

``chat.py`` keeps thin forwarders of the original names, so the call sites
inside the handler read as they did.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from core.language.action_authority import action_source
from core.runtime.errors import record_degradation
from interface.routes import chat_capability_inventory as _chat_capability_inventory
from interface.routes import chat_desktop_objective as _chat_desktop_objective
from interface.routes import chat_desktop_repair as _chat_desktop_repair
from interface.routes import chat_preflight as _chat_preflight
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS
from interface.routes.chat_work_beside import (
    HANDS_FULL,
    UNDER_WAY,
    let_go_of,
    screen_is_occupied,
    under_way,
)

logger = logging.getLogger("Aura.Chat")

__all__ = [
    "_lifted_apply_desktop_objective_chokepoint",
    "_lifted_run_desktop_objective_tracked",
]


#: A lane result that gave her turn what it found or what it came to: the reply is hers, and a later door serves nothing.
_HANDED_TO_HER_TURN = frozenset(
    {"desktop_objective_page_read", "desktop_objective_failure_read", "desktop_objective_pointing_read", HANDS_FULL})


async def _lifted_run_desktop_objective_tracked(
    message: str, *, cognitive_reply: str,
    her_reply_first: bool = False,
    her_reply_stands: bool = False,
    retained_board: Any = None,
    _desktop_exec_state: Any,
    conversation_only_surface: Any,
    pending_exchange_id: Any,
) -> dict[str, Any] | None:
    """Single execution gate for desktop objectives.

    EVERY caller routes here so the step receipts always land in
    _desktop_exec_state (the reply doors attach them to the wire)
    and the chokepoint cannot double-execute an objective another
    lane already ran. Visible-demo rounds 3-5: the pre-freeform
    desktop lane called the executor directly, so the doors saw
    attempted=False/result=None and served receipt-less replies.
    """
    from core.skills.watching_together import stopped_by

    if not action_source(message).allows(0, len(message)):
        return None
    if stopped_by(message):
        return None  # it stopped what they were watching together, and that was all it asked
    if conversation_only_surface:
        _desktop_exec_state["attempted"] = True
        return {
            "ok": False,
            "status": "paired_device_action_scope_denied",
            "response": (
                "This paired device is scoped to conversation and read-only world viewing. "
                "Desktop, file, tool, and control actions require the owner surface."
            ),
        }
    # One run of an objective a turn. Every later door used to run it again: LIVE 11 November 2026 the page she had
    # worked through was handed to her turn, the turn found no time to answer, and a second pursuit of the same
    # request went back to Reddit and was served instead. A later door is given the first run's result.
    if isinstance(_desktop_exec_state.get("executed"), dict):
        first = _desktop_exec_state["executed"]
        # Except a run that handed her turn the page it ended on: that run's part is done and the reply is hers, so a
        # later door is given nothing to serve. LIVE 12 November 2026 her model answered from the page, 217 tokens,
        # and the door after her reply served the first run's empty response over it.
        return None if first.get("status") in _HANDED_TO_HER_TURN else first
    _desktop_exec_state["attempted"] = True
    await let_go_of()
    if screen_is_occupied():
        # A different conversation can learn that the screen is occupied, but cannot read or stop the work.
        from interface.routes.chat_carrying_out import read_from_her_record

        going = under_way()
        result = {"ok": False, "status": HANDS_FULL}
        record = {"begun": False, "why": "the screen is already in use"}
        if going is not None:
            result["work_id"] = going.id
            record["in_the_middle_of"] = going.title
        full = {"ok": False, "status": HANDS_FULL, "response": "", "result": result}
        _desktop_exec_state["executed"], _desktop_exec_state["result"] = full, result
        read_from_her_record(message, record)
        return full

    async def came_to(answer: dict[str, Any]) -> dict[str, Any] | None:
        return await _kept_with_its_exchange(message, answer, None)

    options = {"retained_board": retained_board} if retained_board is not None else {}
    executed = await _chat_desktop_objective._execute_desktop_objective_from_chat(
        message, cognitive_reply=cognitive_reply, her_reply_first=her_reply_first, her_reply_stands=her_reply_stands,
        came_to=came_to, **options,
    )
    if isinstance(executed, dict):
        _desktop_exec_state["executed"] = executed
        _desktop_exec_state["result"] = executed.get("result")
        clock = _desktop_exec_state.get("answer_clock")
        if executed.get("status") in _HANDED_TO_HER_TURN and isinstance(clock, dict):
            # The page is beside her turn now: her answer to it has its own time, from here.
            clock["from"] = time.monotonic()
        if executed.get("status") != UNDER_WAY:  # one that goes on has not come to anything yet
            episode = await _kept_with_its_exchange(message, executed, pending_exchange_id)
            if episode is not None:
                _desktop_exec_state["action_episode"] = episode
    return executed


async def _kept_with_its_exchange(message: str, executed: dict[str, Any], exchange_id: Any) -> dict[str, Any] | None:
    """The record of what was done, kept with the exchange that asked for it, in the turn or after it."""
    try:
        from core.conversation.action_episode import (
            action_episode_from_execution,
        )

        episode_authority_proven = not bool(executed.get("ok"))
        episode_authority_reason = "governed_executor_reported_failure"
        if bool(executed.get("ok")):
            episode_result = executed.get("result")
            if isinstance(episode_result, dict):
                (
                    episode_authority_proven,
                    episode_authority_reason,
                ) = _chat_desktop_objective._verified_desktop_task_result(
                    episode_result
                )
            else:
                episode_authority_proven = False
                episode_authority_reason = "desktop_result_missing"
        action_episode = action_episode_from_execution(
            message,
            executed,
            capability="desktop_task",
            authority_kind="governed_action_episode",
            authority_proven=episode_authority_proven,
            authority_reason=episode_authority_reason,
        )
        if action_episode is None:
            return None
        await _chat_preflight._attach_logged_exchange_metadata(
            exchange_id,
            {"action_episode": action_episode.to_dict()},
        )
        return action_episode.to_dict()
    except _CHAT_RECOVERABLE_ERRORS as episode_exc:
        record_degradation("chat.action_episode", episode_exc)
        return None


async def _lifted_apply_desktop_objective_chokepoint(
    final_text: str, status: str,
    *,
    _desktop_exec_state: Any,
    _semantic_user_message: Any,
    conversation_only_surface: Any,
    is_benchmark: Any,
    _run_desktop_objective_tracked: Any,
) -> tuple[str, str]:
    """Execute-or-stay-honest gate shared by EVERY reply exit.

    Round-10 live proof: the kernel/deep lane exits through its
    own response build and served a confabulated 'I created the
    folder' (with a fabricated 60-trillion-parameter self-claim)
    while no tool ever dispatched — the chokepoint guarded only
    the fastpath door. Both doors now pass through here.
    """
    if not action_source(_semantic_user_message).allows(0, len(_semantic_user_message)):
        return final_text, status
    if conversation_only_surface and (await asyncio.to_thread(_chat_preflight._looks_like_desktop_objective, _semantic_user_message)):
        return (
            "This paired device is scoped to conversation and read-only world viewing. "
            "Desktop, file, tool, and control actions require the owner surface.",
            "paired_device_action_scope_denied",
        )
    if (
        is_benchmark
        or _desktop_exec_state["attempted"]
        or str(status or "").startswith(
            (
                "live_proof",
                "desktop_objective",
                "file_operation",
                "web_interlocutor",
                "program_dna",
            )
        )
        or _chat_desktop_objective._blocks_consequential_desktop_execution(_semantic_user_message)
        or _chat_capability_inventory._looks_like_program_dna_execution_request(_semantic_user_message)
        or not (await asyncio.to_thread(_chat_preflight._looks_like_desktop_objective, _semantic_user_message))
    ):
        return final_text, status
    try:
        _executed = await _run_desktop_objective_tracked(
            _semantic_user_message,
            cognitive_reply=final_text,
        )
    except _CHAT_RECOVERABLE_ERRORS as _exec_exc:
        record_degradation("chat", _exec_exc)
        _executed = None
    if isinstance(_executed, dict) and _executed.get("response"):
        return (
            _chat_desktop_repair._apply_aura_voice_shaping(
                str(_executed.get("response") or "")
            ).strip()
            or final_text,
            str(_executed.get("status") or "desktop_objective"),
        )
    return final_text, status
