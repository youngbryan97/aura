"""What a word means, asked of her model as a last resort, where neither WordNet nor her encyclopedia has it.

An engine can come to the end of a problem and lack one thing: whether a "seal" in a list of what somebody has is an animal or a stamp.
Her model is asked that in words and answers in a sentence, by the way she consults it on anything (core/cognition/asking_her_sources.py),
which holds what it says against her library and throws out what a source there contradicts. Her own reader of definitions takes the kind
from the sentence, as it does from an article's opening, and the engine places the thing. Her model is not told what was asked, so it can
neither answer it nor lean towards an answer. What rests on a meaning given this way says so.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection

__all__ = ["said_to_mean"]

logger = logging.getLogger("Aura.Cognition.WhatAWordIsSaidToMean")

#: The most words asked about for one problem. One that lacks more of them than this was not understood.
MOST = 8


async def said_to_mean(words: Collection[str], *, seen_in: Collection[str] = ()) -> dict[str, str]:
    """What kind of thing each of ``words`` names; without those nothing was found out about. ``seen_in`` are the words around them, by
    which a word of two meanings is known."""
    from core.cognition.asking_her_sources import LIBRARY, asked, consulted
    from core.knowledge.what_sort_of_thing import sort_told
    from core.rebuilding.her_model import HerModelIsAwayError

    if len(words) > MOST:
        return {}
    beside = f"It was written in a list of things somebody has, beside {', '.join(seen_in)}." if seen_in else ""
    found: dict[str, str] = {}
    for word in dict.fromkeys(words):
        question = f"What is {'an' if word[:1].lower() in 'aeiou' else 'a'} {word}?"
        try:
            answer, held = await consulted(question, knowing=beside, told=await asked(question, sources=(LIBRARY,)))
        except HerModelIsAwayError as why:
            logger.info("nobody said what %d words mean: %s", len(words) - len(found), why)
            break
        if answer and (sort := await asyncio.to_thread(sort_told, answer, word)):
            found[word] = sort
            logger.info("a word was given a meaning (%s)", held)
    return found
