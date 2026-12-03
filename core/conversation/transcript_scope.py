"""Identity of the server-issued epochs that share a desktop transcript."""
from __future__ import annotations

import re
from ipaddress import ip_address

_EPOCH = re.compile(r"(.+):[0-9a-f]{8}:[0-9a-f]{8}")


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
