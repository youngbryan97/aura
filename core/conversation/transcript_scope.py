"""Identity of the server-issued epochs that share a desktop transcript."""
from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from ipaddress import ip_address
from math import isfinite

_EPOCH = re.compile(r"(.+):[0-9a-f]{8}:[0-9a-f]{8}")


def in_exchange_order[T: Mapping[str, object]](entries: list[T]) -> list[T]:
    """Order dated exchanges by admission while keeping undated positions."""
    dated = [(moment, index, entry) for index, entry in enumerate(entries)
             if (moment := _opening_time(entry)) is not None]
    ordered = entries.copy()
    positions = sorted(index for _, index, _ in dated)
    for position, (_, _, entry) in zip(positions, sorted(dated), strict=True):
        ordered[position] = entry
    return ordered


def _opening_time(entry: Mapping[str, object]) -> float | None:
    return recorded_time(entry.get("opened_at") or entry.get("timestamp"))


def exchange_completed_before(entry: Mapping[str, object], cutoff: float) -> bool:
    """Require a recorded completion before the request that reads it."""
    return recorded_before(entry.get("completed_at") or entry.get("timestamp"), cutoff)


def recorded_before(stamp: object, cutoff: float) -> bool:
    """Compare a retained timestamp with the reader's admission boundary."""
    moment = recorded_time(stamp)
    return moment is not None and moment < cutoff


def recorded_at_or_after(stamp: object, cutoff: float) -> bool:
    """Check a known positive timestamp against the start of a readable window."""
    moment = recorded_time(stamp)
    return moment is not None and moment > 0 and moment >= cutoff


def recorded_time(stamp: object) -> float | None:
    """Read a stored UTC time in a numeric or ISO representation."""
    if type(stamp) in (float, int):
        return stamp if abs(stamp) < float("inf") else None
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
    try:
        return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)).timestamp()
    except (OverflowError, OSError, ValueError):
        return None


def is_desktop_epoch(session_id: str) -> bool:
    return _EPOCH.fullmatch(session_id) is not None


def desktop_transcript_host(session_id: str) -> str | None:
    """Parse the existing host:boot:epoch format used by chat preflight.

    Other session identifiers have their own transcript, including caller-
    supplied IDs used by automation. The host can itself contain colons.
    """
    match = _EPOCH.fullmatch(session_id)
    if match:
        return match[1]
    # The native and voice bridges have historically used the stable peer
    # address as their session key. A literal address is their legacy alias.
    try:
        ip_address(session_id)
    except ValueError:
        return None
    return session_id


def same_transcript(record_session: str, session_id: str, *, desktop_host: str | None = None) -> bool:
    """Compare a record's actual origin with an admitted conversation boundary."""
    if not record_session or not session_id:
        return False
    return record_session == session_id or (
        desktop_host is not None and desktop_transcript_host(record_session) == desktop_host
    )


def recall_matches_transcript(
    metadata: Mapping[str, object], session_id: str, *, desktop_host: str | None = None,
) -> bool:
    """Keep shared knowledge and require conversation records to match their origin."""
    if not session_id:
        return True
    origin = str(metadata.get("session_id") or metadata.get("chat_session_id") or "")
    conversation = (
        origin or metadata.get("conversation_lane") or metadata.get("exchange_id")
        or metadata.get("conversation_turn") or metadata.get("memory_type") == "conversation"
        or metadata.get("action") == "conversation_reply"
    )
    return not conversation or same_transcript(origin, session_id, desktop_host=desktop_host)
