"""Keep a conversational argument tied to its original message."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True, slots=True)
class ArgumentSource:
    field: str
    turn_id: str
    source_span: tuple[int, int]
    mention_span: tuple[int, int]
    text_sha256: str

    @classmethod
    def recorded(cls, field: str, turn_id: str, text: str, span: tuple[int, int],
                 mention: tuple[int, int]) -> ArgumentSource:
        return cls(field, turn_id, span, mention, sha256(text.encode(errors="replace")).hexdigest())
