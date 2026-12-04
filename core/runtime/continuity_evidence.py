"""Read and verify the stored measurements of runtime continuity."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from pathlib import Path
from typing import Any

CONTINUITY_KEY_BYTES = 32


def continuity_key_path(record_path: Path) -> Path:
    return record_path.with_name(".continuity_hmac.key")


def sign_continuity(data: dict[str, Any], key: bytes) -> str:
    body = {name: value for name, value in data.items() if name != "signature"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hmac.new(key, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def authentic_continuity(data: dict[str, Any], record_path: Path) -> bool:
    signature = data.get("signature")
    if not isinstance(signature, str) or len(signature) != 64 or not signature.isascii():
        return False
    try:
        with continuity_key_path(record_path).open("rb") as stream:
            key = stream.read(CONTINUITY_KEY_BYTES + 1)
    except OSError:
        return False
    return len(key) == CONTINUITY_KEY_BYTES and hmac.compare_digest(signature, sign_continuity(data, key))


def continuity_accounting(data: dict[str, Any]) -> tuple[float, int, float] | None:
    """Validate the measurement window and counters in a verified record."""
    since = data.get("accounting_started_at")
    recorded_at = data.get("last_shutdown")
    runs = data.get("session_count")
    uptime = data.get("total_uptime_seconds")
    if (
        type(since) in (int, float)
        and type(recorded_at) in (int, float)
        and 0 < since <= recorded_at
        and math.isfinite(recorded_at)
        and type(runs) is int
        and runs > 0
        and type(uptime) in (int, float)
        and math.isfinite(uptime)
        and uptime >= 0
    ):
        return float(since), runs, float(uptime)
    return None
