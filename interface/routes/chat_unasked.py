"""What she says without being asked, kept with the exchange it follows: in memory, on disk, and read back.

Lifted out of interface/routes/chat_memory_state.py, which is over its size ceiling, when the keeper learned to fall
back to the last exchange on disk after a restart (16 November 2026). chat_memory_state imports these back and
registers the keeper with core/conversation/said_unasked.py as before; the conversation they read stays there.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import TYPE_CHECKING, Any

from core.container import ServiceContainer
from core.conversation.generated_images import image_metadata
from core.conversation.said_unasked import is_remark_id
from core.conversation.sitting import desk_context
from core.conversation.transcript_scope import desktop_transcript_host
from core.runtime.errors import record_degradation
from core.runtime.executors import run_durable_receipt_io
from core.runtime.work_somebody_asked_for import WORK_ORIGIN
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS

if TYPE_CHECKING:
    from core.understanding.requests_of_her import WorkChatAnchor

__all__ = ["_keep_what_she_said_unasked", "_last_said_at", "_said_after"]


async def keep_work_result(
    anchor: WorkChatAnchor, work_id: str, words: str, remark_id: str, *, action_episode: dict[str, Any] | None = None,
    generated_images: list[str] | None = None,
) -> bool:
    """Save delayed Work without inserting it into the conversation on screen."""
    from interface.routes import chat_memory_state as state

    record = getattr(ServiceContainer.get("persistence", default=None), "record_work_notice", None)
    if not callable(record):
        return False
    from core.conversation.action_episode import ActionEpisode

    episode = ActionEpisode.from_dict(action_episode)
    evidence = {"action_episode": episode.to_dict()} if episode and episode.authority_proven else {}
    evidence.update(image_metadata(generated_images))
    try:
        kept = await run_durable_receipt_io(
            record, session_id=anchor.session_id, principal_digest=anchor.principal_digest,
            exchange_id=anchor.exchange_id, work_id=work_id, occurrence_id=remark_id, text=words,
            label="work_result_notice", **evidence,
        )
    except (*_CHAT_RECOVERABLE_ERRORS, sqlite3.Error) as exc:
        record_degradation("chat.conversation_persistence", exc, action="the Work result remains available in Work")
        return False
    if not kept:
        return False
    async with state._get_convo_lock():
        for entry in reversed(state._conversation_log):
            metadata = entry.get("metadata")
            if (entry.get("id") == anchor.exchange_id and entry.get("session_id") == anchor.session_id
                    and entry.get("principal_surface") == "owner"
                    and isinstance(metadata, dict) and metadata.get("work_subject_id") == work_id
                    and anchor.belongs_to(str(entry.get("principal_id") or ""))):
                remarks = entry.setdefault("said_after", [])
                if not any(isinstance(remark, dict) and remark.get("id") == remark_id for remark in remarks):
                    remarks.append({"words": words, "at": time.time(), "origin": WORK_ORIGIN,
                                    "work_subject_id": work_id, "id": remark_id, **evidence})
                break
    return True


async def _keep_what_she_said_unasked(words: str, origin: str, at: float, remark_id: str = "") -> bool:
    """Keep a remark of hers with the exchange it follows: the last one complete, as the chat window shows it.

    Kept in memory as that exchange's ``said_after``, and on disk as her turn with the cid
    ``<exchange id>:after:<n>``, so a restart reads it back where it was said (core/conversation/said_unasked.py).
    """
    from interface.routes import chat_memory_state as state

    if remark_id and not is_remark_id(remark_id):
        return False
    context = desk_context()
    conversation = context.conversation if context is not None else None
    if context is not None and conversation is None:
        return False
    scoped = conversation is not None and bool(remark_id)
    work_subject_id = conversation.work_subject_id if conversation is not None and origin == WORK_ORIGIN else ""

    def matches(entry: dict[str, Any]) -> bool:
        if str(entry.get("status") or "complete").strip().lower() != "complete":
            return False
        if conversation is None:
            return (desktop_transcript_host(str(entry.get("session_id") or "")) is not None
                    and str(entry.get("principal_surface") or "owner") == "owner")
        return (entry.get("id") == conversation.exchange_id
                and entry.get("session_id") == conversation.session_id
                and entry.get("principal_id") == conversation.principal
                and entry.get("principal_surface") == "owner")

    if conversation is not None and remark_id and origin != WORK_ORIGIN:
        record = getattr(ServiceContainer.get("persistence", default=None), "record_delivered_remark", None)
        if not callable(record):
            return False
        try:
            kept = await run_durable_receipt_io(
                record, session_id=conversation.session_id, principal_id=conversation.principal,
                exchange_id=conversation.exchange_id, occurrence_id=remark_id, text=words,
                origin=origin, shown_at=at, label="desktop_conversation_remark",
            )
        except (*_CHAT_RECOVERABLE_ERRORS, sqlite3.Error) as exc:
            record_degradation("chat.conversation_persistence", exc,
                               action="could not keep the remark with its delivered exchange")
            return False
        if not kept:
            return False
        async with state._get_convo_lock():
            target = next((entry for entry in reversed(state._conversation_log) if matches(entry)), None)
            if target is not None:
                remarks = target.setdefault("said_after", [])
                if not any(isinstance(remark, dict) and remark.get("id") == remark_id for remark in remarks):
                    remarks.append({"words": words, "at": at, "origin": origin, "id": remark_id})
        return True

    async with state._get_convo_lock():
        target = next((entry for entry in reversed(state._conversation_log) if matches(entry)), None)
        if target is not None:
            said_after = target.setdefault("said_after", [])
            item = {"words": words, "at": float(at), "origin": origin,
                    **({"work_subject_id": work_subject_id} if work_subject_id else {}),
                    **({"id": remark_id} if remark_id else {})}
            existing = next((item for item in said_after
                             if remark_id and isinstance(item, dict) and item.get("id") == remark_id), None)
            if existing is None:
                if not scoped:
                    said_after.append(item)
            elif existing["words"] != words or existing["origin"] != origin:
                return False
            else:
                at = existing["at"]
            nth = len(said_after)
            exchange_id = str(target.get("id") or "")[:64]
            session_id = str(target.get("session_id") or "")[:64]
            principal_id = str(target.get("principal_id") or "")
            principal_surface = str(target.get("principal_surface") or "")
    if target is None:
        # Nothing is in memory after a restart until someone takes a turn; the last exchange on disk is where her
        # window shows what follows it. LIVE 16 November 2026, 08:32 local: "said unasked, and no conversation kept
        # it", and the companion panel opened on nothing. Read as the owner, whose desk it is.
        surface_token = state._CHAT_REQUEST_SURFACE.set("owner")
        principal_token = state._CHAT_REQUEST_PRINCIPAL.set(conversation.principal if conversation else "")
        try:
            if conversation is None:
                durable = await state._load_durable_conversation_exchanges(limit=1, desktop_host="127.0.0.1")
            else:
                durable = await state._load_durable_conversation_exchanges(
                    limit=1, session_id=conversation.session_id, allow_cross_session=False,
                )
        finally:
            state._CHAT_REQUEST_PRINCIPAL.reset(principal_token)
            state._CHAT_REQUEST_SURFACE.reset(surface_token)
        if not durable:
            return False
        last = durable[-1]
        nth = len(list(last.get("said_after") or [])) + 1
        exchange_id = str(last.get("exchange_id") or "")[:64]
        session_id = str(last.get("session_id") or "")[:64]
        if conversation is None:
            principal_id = principal_surface = ""
        else:
            if exchange_id != conversation.exchange_id or session_id != conversation.session_id:
                return False
            principal_id, principal_surface = conversation.principal, "owner"
    persistence = ServiceContainer.get("persistence", default=None)
    record_turn = getattr(persistence, "record_turn", None)
    if exchange_id and callable(record_turn):
        scope = (
            {"principal_id": principal_id, "principal_surface": principal_surface}
            if principal_id and principal_surface
            else {}
        )
        try:
            await asyncio.to_thread(
                record_turn,
                "aura",
                words,
                origin=origin,
                cid=f"{exchange_id}:after:{remark_id or nth}",
                session_id=session_id or None,
                metadata={"unasked": True, **({"remark_at": float(at)} if remark_id and not scoped else {}),
                          **({"work_subject_id": work_subject_id} if work_subject_id else {})},
                **scope,
            )
            if scoped and target is not None:
                async with state._get_convo_lock():
                    said_after = target.setdefault("said_after", [])
                    if not any(isinstance(remark, dict) and remark.get("id") == remark_id for remark in said_after):
                        said_after.append(item)
            return True
        except _CHAT_RECOVERABLE_ERRORS as exc:
            record_degradation(
                "chat.conversation_persistence",
                exc,
                severity="warning",
                action=(
                    "kept a remark in the live exchange after the durable write failed"
                    if target is not None and not scoped else "could not keep a remark with its durable exchange"
                ),
            )
    return target is not None and not scoped


def _last_said_at(entry: dict[str, Any]) -> float:
    """When she last said something unasked after an exchange: where it last had anybody's attention."""
    return max(
        (float(item.get("at") or 0.0) for item in list(entry.get("said_after") or [])
         if isinstance(item, dict) and item.get("origin") != WORK_ORIGIN),
        default=0.0,
    )


def _said_after(entry: dict[str, Any], *, from_work: bool = False) -> list[str]:
    """What she said unasked after an exchange, in the order she said it."""
    metadata = entry.get("metadata")
    subject = metadata.get("work_subject_id") if isinstance(metadata, dict) else None
    return [
        str(item.get("words") or "").strip()
        for item in list(entry.get("said_after") or [])
        if isinstance(item, dict) and (item.get("origin") == WORK_ORIGIN) == from_work
        and (not from_work or bool(subject) and item.get("work_subject_id") == subject)
        and str(item.get("words") or "").strip()
    ]
