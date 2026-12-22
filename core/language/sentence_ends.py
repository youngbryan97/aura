"""A text cut at its sentence ends, without a parse. Nothing else of hers is needed for it, so anything may use it."""
from __future__ import annotations

import re

__all__ = ["sentences_in"]


def sentences_in(text: str) -> list[str]:
    """The message cut at its sentence ends, without a parse."""
    return [part.strip() for part in re.split(r"(?<=[.?!])\s+", str(text or "")) if part.strip()]
