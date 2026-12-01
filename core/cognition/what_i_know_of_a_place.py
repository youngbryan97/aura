"""What is said of the place she is in, looked up while she gets on with it, and read as she reads the place itself.

What she remembers of the place, her library and the web are asked of it by its name, beside her work
(core/cognition/asking_her_sources.py): her memories for what names it, her library for an article that is about it
by name, the web for what a search finds. Without the network her memories and her library still answer, and where
nothing does she works on with the place's own words. What they say goes into the guide to the place
(core/cognition/a_guide_to_a_place.py) as what she looked up, and is read there as everything else is: what it says
the place is for, by her reading of sentences (core/cognition/what_a_sentence_asks.py), what it says of things to get
and keep clear of, and of how it is worked. It is the least trusted of what she is told, and what the place shows her
outranks it.

Her model comes last, as a consultant, and only where her own reading of the place's words and of what her sources
said found nothing that says what a person is there to do. It is asked that one small question, with what she knows
and what her sources said (asking_her_sources.consulted). A source that says otherwise throws its answer out; one
that agrees checks it; else it is kept as what she thinks may be so, unchecked, to be checked. Either way it is only
borne in mind, said as what it is: it is never read for goals, things, controls or how a round goes.

Her model wrote a manual of the place from what it remembered until 1 December 2026: what it is for, how it is won,
what loses, what to get and to keep clear of, and who is on whose side, all taken into her guide as known. Bryan: her
model decides nothing. What it remembered had no source to check it by; what her sources say has one.

Her library is asked only for an article whose title is the place's name. Of five places she has kept a guide to, the
words of a search gave nothing about the place itself: for two what the place comes from (a list of Tom and Jerry
games, an episode of Adventure Time), for three something else ("Lunar Lander" was the space vehicle; "Ben 10:
Blockade Blitz" a stage play and a war), and her retrieval kept all of it as relevant. The web gave pages about the
place itself for all four it was asked of (1 December 2026).

Nothing here knows a place.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

__all__ = ["look_it_up_beside", "what_is_said_of"]

logger = logging.getLogger("Aura.WhatIKnowOfIt")


def is_about_it(where: str, place: str) -> bool:
    """Whether an article is about the place by name: its title is the place's name, word for word and in order, with no
    qualifier in brackets. "Angry Birds" for Angry Birds; not "Lockheed Martin Lunar Lander", "Invaders from Space"
    for Space Invaders, "Solitaire (bird)" or a page of the name's other meanings. An article whose title qualifies the
    name ("Lemmings (video game)") wants the place's kind to tell which, and is left out until that can be read."""
    def plain(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))

    title = str(where or "")
    if title.endswith(")"):
        title = title.rsplit(" (", 1)[0]                               # the source the corpus names it by
    return bool(plain(place)) and "(" not in title and plain(title) == plain(place)


async def what_is_said_of(place: str) -> list[Any]:
    """What is said of ``place``, asked by its name: what she remembers that names it, an article of her library about
    it, and what the web finds; what she was told of it before, where she was. Her model is not one of the sources."""
    from core.cognition.asking_her_sources import LIBRARY, MEMORY, WEB, asked

    name = " ".join(str(place or "").split())
    told = await asked(name, sources=(MEMORY, LIBRARY, WEB))
    return [one for one in told
            if getattr(one, "source", "") != LIBRARY or is_about_it(getattr(one, "where", ""), name)]


async def _consulted_of(guide: Any, task: str, told: list[Any]) -> None:
    """Her model asked what a person is there to do, only where her own reading of the place's words and of what her
    sources said found nothing that says; its answer kept as what it came to against her sources: checked, or unchecked
    and kept to be checked, or thrown out. Bryan, 1 December 2026: her model comes after what her sources say and after
    what can be worked out or answered by her whole mind."""
    from core.cognition.asking_her_sources import CHECKED, UNCHECKED, consulted

    reading = getattr(guide.rules, "asking", None)
    if reading is not None and not reading.done():
        await asyncio.wait([reading], timeout=60.0)
    if guide.goals or guide.rules.what_it_is_for():
        logger.info("her model is not asked what %r is for: her own reading says", guide.place)
        return
    words = " | ".join(guide.rules.heard[:6])
    parts = (f"A person is in “{guide.place}”.", f"They were asked to {task}." if task else "",
             f"Its own words: {words}" if words else "")
    knowing = " ".join(p for p in parts if p)
    question = f"In “{guide.place}”, what is a person there to do?"
    answer, came_to = await consulted(question, knowing=knowing, told=told)
    if came_to == CHECKED:
        guide.checked_by_her_sources.append(answer)
    elif came_to == UNCHECKED:
        guide.unchecked.append(answer)
    logger.info("her model, asked of %r: %s (%s)", guide.place, answer[:120] or "nothing kept", came_to)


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
        await _consulted_of(guide, task, told)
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
