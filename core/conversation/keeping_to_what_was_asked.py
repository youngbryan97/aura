"""A finished reply held to what the request asked of the writing, and put right where it broke it.

LIVE 28 December 2026: of 18 replies of hers to requests with rules for the writing, none was ever written a second time,
though every check of a reply can ask for that. The checks run where her words are made, and her grammar is not loaded
there, so a rule read from the grammar was never looked at in a reply.

It is looked at here, once, on the text about to be sent. Her programs read what was asked and count
(``core/language/what_the_writing_keeps_to.py``), and put right what needs no new words. Where a sentence has to say its
thing in other words, that one sentence is said again by her model, and her programs decide whether it is taken: it is
only where it breaks less than the one it stands for and is about as long.
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from core.language.what_the_writing_keeps_to import Demand, not_kept
from core.language.writing_put_right import put_right

logger = logging.getLogger("Conversation.KeepingToWhatWasAsked")

__all__ = ["kept_to_what_was_asked"]

#: Said again, a sentence is some of the length it was. Far shorter leaves something out, and far longer adds to it.
_AS_LONG = (0.5, 2.0)
Say = Callable[[str, float], Awaitable[str]]


async def kept_to_what_was_asked(request: str, reply: str, say: Say | None = None, *, left_s: float = 0.0) -> tuple[str, tuple[str, ...]]:
    """``reply`` as it is to be sent, and what was put right in it, by name. The reply as it was where nothing is broken."""
    if not (request.strip() and reply.strip()):
        return reply, ()
    broken = await asyncio.to_thread(not_kept, request, reply)
    if not broken:
        return reply, ()
    text = await asyncio.to_thread(put_right, request, reply)
    if say is not None:
        text = await _said_in_other_words(request, text, say, until=time.monotonic() + left_s)
        text = await asyncio.to_thread(put_right, request, text)
    still = {(one.kind, one.what) for one in await asyncio.to_thread(not_kept, request, text)}
    mended = tuple(one.called for one in broken if (one.kind, one.what) not in still)
    logger.info("Reply held to what was asked of the writing: %d broken, %d put right.", len(broken), len(mended))
    return (text, mended) if len(still) < len(broken) or text != reply and len(still) <= len(broken) else (reply, ())


def _too_many(one: Demand, text: str) -> float:
    """How many of what is counted there are past the most allowed."""
    return max(0.0, min(one.counts(text)) - one.most) if one.most != math.inf else 0.0


async def _said_in_other_words(request: str, text: str, say: Say, *, until: float) -> str:
    """``text`` with each sentence that holds what is over its limit said again without it, for as long as there is time."""
    for one in await asyncio.to_thread(not_kept, request, text):
        if not _too_many(one, text):
            continue
        # The last ones go first: what is allowed a number of times may be said early on.
        for start, end in reversed(_sentences(text)):
            over, sentence = _too_many(one, text), text[start:end]
            if not over:
                break
            if not min(one.counts(sentence)):
                continue
            left_s = until - time.monotonic()
            if left_s <= 0:
                return text
            again = _one_line(await say(f"Say this another way, without {one.called}:\n{sentence}", left_s))
            as_long = _AS_LONG[0] * len(sentence) <= len(again) <= _AS_LONG[1] * len(sentence)
            if as_long and min(one.counts(again)) < min(one.counts(sentence)):
                held = text[:start] + again + text[end:]
                if len(await asyncio.to_thread(not_kept, request, held)) <= len(await asyncio.to_thread(not_kept, request, text)):
                    text = held
    return text


def _sentences(text: str) -> list[tuple[int, int]]:
    return [(at.start(), at.end()) for at in re.finditer(r"[^\s#*>-][^\n]*?(?:[.!?]+[\"'”’)*]*(?=\s|$)|(?=\n|$))", text) if at.group().strip()]


def _one_line(said: Any) -> str:
    lines = [line.strip() for line in str(said or "").strip().splitlines() if line.strip()]
    return lines[-1].strip("\"“”") if lines else ""
