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


def has_floor_problem_syntax(message: str) -> bool:
    """Check for a typed document or a formal binder before scheduling a read."""
    from core.reasoning.quantified_integer_problem import quantified_integer_problem_start

    text = message.strip()
    return len(text) <= 96_000 and (text.startswith("{") or quantified_integer_problem_start(text) is not None)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Floor request object has duplicate fields")
        out[key] = value
    return out


def _asks_for_its_value(frame: str) -> bool:
    """Read a single value gap whose subject is the formal problem."""
    from core.language.english_grammar import parse
    from core.language.typography import fold_typography

    # Substitute just the grammatical subject. The exact compiler reads its
    # mathematical content independently of the surrounding speech.
    frame = fold_typography(frame)
    doc = parse(frame + " this")
    if doc is None:
        return False
    words = tuple(token for token in doc if not token.is_space)
    if len(words) != 3:
        return False
    gap, copula, subject = words
    return (
        gap.lemma_.casefold() == "what" and gap.tag_ == "WP" and gap.dep_ == "attr"
        and copula.lemma_ == "be" and copula.tag_ == "VBZ" and copula.dep_ == "ROOT"
        and subject.idx == len(frame) + 1 and subject.dep_ == "nsubj"
        and gap.head == subject.head == copula
    )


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
        from core.reasoning.quantified_integer_problem import (
            quantified_integer_problem_start,
            read_quantified_integer_problem,
        )

        start = quantified_integer_problem_start(text)
        if start is None or (start and not _asks_for_its_value(text[:start].rstrip())):
            return None
        row = read_quantified_integer_problem(text[start:])
    if not isinstance(row, dict) or row.get("schema") != _SCHEMA:
        return None
    return FloorTurnInput(json.dumps(row, separators=(",", ":")), hashlib.sha256(message.encode()).hexdigest(),
                          show_receipt=is_document)
