"""Restore the UI transcript through the same scoped store used by chat."""

from datetime import UTC, datetime
from math import isfinite
from typing import Any

from fastapi import Request

from core.conversation.transcript_scope import desktop_transcript_host
from interface.auth import paired_device_session_id, request_access_profile
from interface.routes import chat_delivery, chat_memory_state
from interface.routes.chat_common import _CHAT_REQUEST_PRINCIPAL, _CHAT_REQUEST_SURFACE
from interface.routes.chat_memory_state import ConversationHistorySnapshot

UI_CONVERSATION_EXCHANGES = 100


def _has_terminal_message(entry: dict[str, Any]) -> bool:
    return entry.get("status") == "complete" and bool(
        entry.get("aura") or (entry.get("unanswered") and entry.get("notice"))
    )


def _opening_time(entry: dict[str, Any]) -> float | None:
    stamp = entry.get("opened_at") or entry.get("timestamp")
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        try:
            seconds = float(stamp)
        except ValueError:
            return None
        return seconds if isfinite(seconds) else None
    return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)).timestamp()


async def recent_ui_conversation(
    request: Request | None, *, limit: int = UI_CONVERSATION_EXCHANGES,
) -> list[dict[str, Any]]:
    return (await ui_conversation_snapshot(request, limit=limit)).exchanges


async def ui_conversation_snapshot(
    request: Request | None, *, limit: int = UI_CONVERSATION_EXCHANGES,
) -> ConversationHistorySnapshot:
    profile = request_access_profile(request)
    surface = str(profile.get("surface") or "internal").strip().casefold()
    paired = bool(profile.get("conversation_only"))
    session = str(paired_device_session_id(request) or "") if paired else ""
    if paired and not session:
        return ConversationHistorySnapshot([], "unavailable")
    host = None if paired else chat_delivery._chat_turn_session_key(request, None)
    principal = chat_delivery._chat_delivery_principal(
        request,
        chat_delivery._authenticated_chat_principal(request),
        chat_delivery._chat_turn_session_key(request, None),
    )
    limit = max(1, min(UI_CONVERSATION_EXCHANGES, int(limit)))

    async def live_snapshot() -> list[dict[str, Any]]:
        async with chat_memory_state._get_convo_lock():
            visible = []
            for entry in chat_memory_state._conversation_log:
                entry_session = str(entry.get("session_id") or "")
                if session and entry_session != session:
                    continue
                if host is not None and desktop_transcript_host(entry_session) != host:
                    continue
                # Old paired rows carry the device session but no principal.
                legacy_device_row = bool(
                    session and not entry.get("principal_id") and not entry.get("user_id")
                )
                if legacy_device_row or chat_memory_state._conversation_record_visible_to_principal(
                    entry, principal_id=principal, principal_surface=surface,
                ):
                    record = dict(entry)
                    if record.get("unanswered"):
                        metadata = record.get("metadata")
                        if isinstance(metadata, dict) and isinstance(metadata.get("runtime_notice"), str):
                            record["notice"] = metadata["runtime_notice"]
                            if surface == "owner" and metadata.get("binding_reply_to"):
                                record["binding_reply_to"] = metadata["binding_reply_to"]
                    visible.append(record)
            return visible[-limit:]

    live = await live_snapshot()
    if len(live) >= limit and all(_has_terminal_message(entry) for entry in live):
        return ConversationHistorySnapshot(live, "ready")
    principal_token = _CHAT_REQUEST_PRINCIPAL.set(principal)
    surface_token = _CHAT_REQUEST_SURFACE.set(surface)
    try:
        durable = await chat_memory_state._read_durable_conversation_history(
            limit=limit, session_id=session, allow_cross_session=not paired,
            include_terminal_notices=True,
            **({"desktop_host": host} if host is not None else {}),
        )
    finally:
        _CHAT_REQUEST_SURFACE.reset(surface_token)
        _CHAT_REQUEST_PRINCIPAL.reset(principal_token)

    # A turn can finish while disk is read. Reconcile against the newer state.
    live = await live_snapshot()
    live_positions = {str(entry["id"]): position for position, entry in enumerate(live) if entry.get("id")}
    restored = []
    restored_ids = set()
    for entry in durable.exchanges:
        exchange_id = str(entry.get("exchange_id") or "")
        if exchange_id in restored_ids:
            continue
        position = live_positions.get(exchange_id)
        current = live[position] if position is not None else None
        if current is not None and (
            _has_terminal_message(current)
            or str(entry.get("session_id") or "") != str(current.get("session_id") or "")
        ):
            continue
        # Runtime attestation and private reasoning metadata are not UI data.
        stored = {
            "id": exchange_id,
            "user": entry.get("user", ""),
            "aura": entry.get("aura", ""),
            "timestamp": entry.get("timestamp", ""),
            "opened_at": entry.get("opened_at", ""),
            "session_id": entry.get("session_id", ""),
            "status": "complete",
            **({"unanswered": True, "notice": entry["notice"]} if entry.get("unanswered") else {}),
            **({"binding_reply_to": entry["binding_reply_to"]}
               if surface == "owner" and entry.get("unanswered") and entry.get("binding_reply_to") else {}),
            "said_after": list(entry.get("said_after") or []),
            "said_after_ids": list(entry.get("said_after_ids") or []),
        }
        if position is None:
            restored.append(stored)
            if exchange_id:
                restored_ids.add(exchange_id)
        else:
            # Recovery can seal the transcript independently of the task
            # that opened the in-memory bubble. Keep its place in the list.
            live[position] = stored
    # A durable reply may be newer than an in-memory exchange when terminal
    # recovery and a live turn overlap. Merge by the user's opening time
    # before applying the visible window. Legacy undated rows keep their
    # relative positions.
    combined = restored + live
    dated = [(moment, index, entry) for index, entry in enumerate(combined)
             if (moment := _opening_time(entry)) is not None]
    for position, (_, _, entry) in zip(sorted(index for _, index, _ in dated), sorted(dated), strict=True):
        combined[position] = entry
    for entry in combined:
        entry.pop("opened_at", None)
    return ConversationHistorySnapshot(
        combined[-limit:],
        "ready" if len(live) >= limit and all(_has_terminal_message(entry) for entry in live) else durable.status,
    )
