"""A way to an end she was asked for: the acts her map says lead to where the end was read as reached.

A person who has used a program before goes to what they want without reading its menus: they remember that File
then Save brought up "Saved", and do that. Her map of a place (core/agency/where_things_lead.py) keeps where each act on
each screen led and what it brought up. Each thing an act brought up is read for whether the end is reached by it
(core/cognition/whether_an_end_is_reached.py): "Document saved" for "Save the document", "Victory!" for "Defeat the
dragon", and not "Jerry escaped" for "Catch Jerry". The acts that brought one up are where the way goes; the way there
is the shortest the screens she knows allow.

Where her map holds no place the end was read as reached, there is no way, and she finds one as her map finds the rest:
what she has not tried, first. Her model planned this until 1 December 2026, from nothing it had seen.

What it cannot do: plan to an end she has never seen reached, or one reached only by what moves on its own once things
are set going (a chain of parts, a world that does not wait). Those want what will happen worked out before it does,
from what her eyes learned of how things move (core/agency/imagining_ahead.py), which this does not do.
"""
from __future__ import annotations

import functools
import logging
from typing import Any

logger = logging.getLogger("Aura.AWayToAnEnd")

__all__ = ["a_way_to", "where_it_was_reached"]


@functools.lru_cache(maxsize=4096)
def _reads_as_reached(end: str, shows: tuple[str, ...]) -> bool:
    """Whether what an act brought up is read as ``end`` reached: once for each, as her map is read at every look."""
    from core.cognition.whether_an_end_is_reached import whether_reached

    return whether_reached(end, parts=list(shows)).reached is True


def where_it_was_reached(end: str, leads: Any) -> set[str]:
    """Each act on a screen ("screen|act") whose result her reader of ends reads as ``end`` reached."""
    found: set[str] = set()
    for key, done in dict(getattr(leads, "did", None) or {}).items():
        shows = tuple(str(said) for said in (done or {}).get("shows") or () if str(said).strip())
        if shows and _reads_as_reached(end, shows):
            found.add(key)
    return found


def a_way_to(end: str, leads: Any) -> list[str] | None:
    """The acts from the screen she is on to where ``end`` was read as reached, the last of them the act that reached
    it; None where her map holds no such place, or no way there from here."""
    if not str(end or "").strip() or leads is None:
        return None
    ends = where_it_was_reached(end, leads)
    if not ends:
        return None
    way = leads.way_to(ends)
    if way:
        logger.info("a way to %r by her map: %s", end[:80], " then ".join(way))
    return way
