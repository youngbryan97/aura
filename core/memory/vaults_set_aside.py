"""What a vault held that was set aside when it could not be read, brought back once it can be.

Until November 2026 a vault that did not open was renamed and an empty one begun beside it. Three of hers were only sealed
with another of this machine's addresses (``core.security.this_machine``): between them 884 records, of 1 October to
8 November, that she has had nowhere since.

A vault set aside is never changed. What was made of each is kept beside them, so a record she lets go of later is not
brought back a second time, and one that does not open is tried again only with keys it has not been tried with.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from core.memory.black_hole import BlackHoleDecodeError, decode_payload

logger = logging.getLogger("Aura.BlackHoleVault")

__all__ = ["KEPT", "to_read", "what_they_hold"]

#: What was made of each, by its name.
KEPT = "set_aside.json"


def _made_of(directory: Path) -> dict[str, Any]:
    try:
        kept = json.loads((directory / KEPT).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # none is kept yet, or it was cut short: each is then read again, and adds only what is missing
        return {}
    return kept if isinstance(kept, dict) else {}


def _tried_with(keys: Iterable[bytes]) -> str:
    return hashlib.sha256(b"".join(sorted(hashlib.sha256(key).digest() for key in keys))).hexdigest()


def to_read(directory: Path, keys: Sequence[bytes]) -> list[Path]:
    """The vaults set aside in ``directory`` that were not read yet, and were not tried with these keys."""
    made, tried = _made_of(directory), _tried_with(keys)
    return [path for path in sorted(directory.glob("event_horizon.json.quarantine-*"))
            if "records" not in made.get(path.name, {}) and made.get(path.name, {}).get("tried") != tried]


def _rows(path: Path, keys: Sequence[bytes]) -> list[dict[str, Any]] | None:
    """The records of one, or None where none of the keys opens it."""
    sealed = path.read_text(encoding="utf-8").strip()
    for key in keys:
        try:
            held = json.loads(decode_payload(sealed, base64.b64encode(key).decode("ascii"), strict=True)["decoded"])
        # not a failure: this is asking which key it is.
        except (BlackHoleDecodeError, ValueError):
            continue
        return [row for row in held if isinstance(row, dict)] if isinstance(held, list) else None
    return None


def what_they_hold(
    directory: Path, keys: Sequence[bytes], has: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The records those hold that are not among ``has``, oldest vault first, and what to keep of each."""
    made, known, back = _made_of(directory), {str(row.get("text")) for row in has}, []
    for path in to_read(directory, keys):
        try:
            rows = _rows(path, keys)
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("A vault set aside could not be read: %s", exc)
            continue
        if rows is None:
            made[path.name] = {"tried": _tried_with(keys)}
            continue
        new = []
        for row in rows:
            if str(row.get("text")) not in known:
                known.add(str(row.get("text")))
                new.append(row)
        back += new
        made[path.name] = {"records": len(rows), "brought_back": len(new)}
    return back, made
