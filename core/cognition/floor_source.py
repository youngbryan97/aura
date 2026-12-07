"""Read a complete formal problem with its exact input custody."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

_SCHEMA = "aura.floor_problem.v1"


@dataclass(frozen=True, slots=True)
class FloorTurnInput:
    data: str
    source_sha256: str
    show_receipt: bool


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Floor request object has duplicate fields")
        out[key] = value
    return out


def floor_problem_from_message(message: str) -> FloorTurnInput | None:
    """Recognize a whole, explicitly expressed mathematical problem."""
    text = message.strip()
    if len(text) > 96_000:
        return None
    is_document = text.startswith("{")
    if is_document:
        try:
            row = json.loads(text, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return None
    else:
        from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

        row = read_quantified_integer_problem(text)
    if not isinstance(row, dict) or row.get("schema") != _SCHEMA:
        return None
    return FloorTurnInput(json.dumps(row, separators=(",", ":")), hashlib.sha256(message.encode()).hexdigest(),
                          show_receipt=is_document)
