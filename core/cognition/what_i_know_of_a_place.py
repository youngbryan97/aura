"""What is said of the place she is in, looked up while she gets on with it, and read as she reads the place itself.

The web is asked of the place by its name, beside her work, in her own browser
(core/cognition/asking_her_sources.py). What they say goes into the guide to the place (core/cognition/a_guide_to_a_place.py) as
what she looked up, and is read there as everything else is: what it says the place is for, by her reading of
sentences (core/cognition/what_a_sentence_asks.py), what it says of things to get and keep clear of, and of how it is
worked, least trusted of all she is told. What the place shows her outranks it.

Her model wrote a manual of the place from what it remembered until 1 December 2026: what it is for, how it is won,
what loses, what to get and to keep clear of, and who is on whose side, all taken into her guide as known. Bryan: her
model decides nothing. What it remembered had no source to check it by; what her sources say has one.

Her library was tried as well, and is not asked: of five places she has kept a guide to, it gave nothing about the
place itself. For two it gave what the place comes from (a list of Tom and Jerry games, an episode of Adventure Time),
and for three something else ("Lunar Lander" was the space vehicle; "Ben 10: Blockade Blitz" a stage play and a war).
Her retrieval kept all of it as relevant. The web gave pages about the place itself for all four it was asked of
(1 December 2026).

Nothing here knows a place.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

__all__ = ["look_it_up_beside", "what_is_said_of"]

logger = logging.getLogger("Aura.WhatIKnowOfIt")


async def what_is_said_of(place: str) -> list[Any]:
    """What the web says of ``place``, asked by its name; what she was told of it before, where she was. Her model is
    not one of the sources asked."""
    from core.cognition.asking_her_sources import WEB, asked

    return await asked(" ".join(str(place or "").split()), sources=(WEB,))


def look_it_up_beside(guide: Any, *, task: str, ask: Callable[..., Awaitable[Any]] | None = None,
                      tell: Callable[[str], Any] | None = None) -> bool:
    """Look the place up once, beside her work; what is said of it taken into the guide as what she looked up. Whether
    it was set going now. ``ask`` (her model) is not asked here: the guide keeps it for what play still asks of it
    (core/agency/naming_what_she_sees.py), and what the place is is asked once this is in
    (core/cognition/what_this_place_is.py)."""
    if guide is not None and ask is not None:
        guide.ask_her_model = ask
    if guide is None or getattr(guide, "asked_what_i_know", False) or not getattr(guide, "place", ""):
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # not a failure: with no running loop there is nowhere to start it, and False says it was not started
        return False
    guide.asked_what_i_know = True

    async def looked() -> None:
        from core.cognition.a_guide_to_a_place import COUNSEL
        from core.cognition.guidance_lifetime import publication_stamp
        from core.cognition.what_this_place_is import ask_for_a_reading

        stamp = publication_stamp()
        told = await what_is_said_of(guide.place)
        stamp.check()
        for one in told:
            words = " ".join(str(getattr(one, "words", "") or "").split())
            if words:
                guide.take_in(COUNSEL, words)
        logger.info("looked up %r: %s", guide.place,
                    [f"{getattr(t, 'source', '')}: {getattr(t, 'where', '')}" for t in told] or "nothing came back")
        if ask is not None:
            ask_for_a_reading(guide, ask, task=task, tell=tell)

    from core.cognition.guidance_lifetime import create_guidance_task, retire_when_closed

    guide.asking_what_i_know = task_running = create_guidance_task(looked())

    def release() -> None:
        if guide.asking_what_i_know is task_running:
            guide.asking_what_i_know = None
            guide.asked_what_i_know = False

    retire_when_closed(task_running, release)
    return True
