"""Identity of the server-issued epochs that share a desktop transcript."""
from __future__ import annotations

import re

_EPOCH = re.compile(r"(.+):[0-9a-f]{8}:[0-9a-f]{8}")


def desktop_transcript_host(session_id: str) -> str | None:
    """Parse the existing host:boot:epoch format used by chat preflight.

    Other session identifiers have their own transcript, including caller-
    supplied IDs used by automation. The host can itself contain colons.
    """
    match = _EPOCH.fullmatch(session_id)
    return match[1] if match else None
