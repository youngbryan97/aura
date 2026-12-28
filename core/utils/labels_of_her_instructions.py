"""The labels her own instructions carried, so one that comes back in a reply can be told from a line of the reply.

What she is given to work from is set out under labels: a line that is a phrase in brackets, or a word and a colon. A model can
copy one into its reply. The clean-up took out every line of the reply that was a phrase in brackets, and every bare heading out
of a list of nineteen, whoever had written it. On 27 December 2026 that was a "[Your Name]" at the foot of 28 of 541 published
replies, letters and forms most of them, and the "Objectives:" of a lesson plan. A label was copied only if it was there to copy.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["is_one_of_hers", "note_the_labels_in"]

_LABEL = re.compile(r"(?m)^[ \t]*(?:\[([A-Za-z][A-Za-z \-]{0,80})\]|([A-Za-z][A-Za-z ]{0,40}):)[ \t]*(?=$|\S)")
_WRITTEN_OUT = re.compile(r"(?s)<\|im_start\|>system\s*(.*?)(?:<\|im_end\|>|\Z)")
#: Enough for every label she is ever shown; the oldest go first.
_MOST = 4096
_SHOWN: dict[str, None] = {}


def _key(label: str) -> str:
    return " ".join(label.strip().strip("[]:").casefold().split())


def note_the_labels_in(messages: Iterable[Mapping[str, Any]] | None, prompt: object = "") -> None:
    """Remember the labels in the instructions of one request to her model, given as messages or written out as one prompt.
    What the person wrote is theirs."""
    hers = [message["content"] for message in messages or ()
            if isinstance(message, Mapping) and message.get("role") == "system" and isinstance(message.get("content"), str)]
    for instructions in (*hers, *_WRITTEN_OUT.findall(prompt if isinstance(prompt, str) else "")):
        for match in _LABEL.finditer(instructions):
            _SHOWN[_key(match[1] or match[2])] = None
    while len(_SHOWN) > _MOST:
        _SHOWN.pop(next(iter(_SHOWN)), None)


def is_one_of_hers(label: str, said: object = "") -> bool:
    """Whether this line is a label her instructions carried and the person's words did not."""
    key = _key(label)
    return bool(key) and key in _SHOWN and key not in str(said or "").casefold()
