"""What each reader of hers that tells her what a kind of thing is for came to, once meeting the kind settled it.

Before she has met a kind of thing in a place, a reader of hers can tell her what it is for: the place's rules, where a
colour they name is the kind's (core/agency/what_the_rules_said.py), a legend that drew it beside words
(core/perception/what_a_legend_shows.py), or the place's own code (core/agency/what_its_code_says_she_sees.py). What she
was told holds until meeting the kind says otherwise (core/agency/what_meeting_things_does.py): over SETTLED_ENOUGH
settled meetings and passes, by OVERRULES either way. Nothing kept what came of it. A reader that is wrong half the time
was trusted as far as one that is never wrong.

Here, each time what she learned of a place is kept, what came of each telling there is kept with it, by the reader that
told it: borne out, where meeting the kind went the way she was told by as much as would overrule it the other way;
overruled, where it went the other way by that much; undecided between. Told kinds she has not met enough, and stances
meetings do not weigh (to shoot a kind, to pass it by), come to nothing yet. A kind is known by its colour, so a kind
renumbered between sittings is one, and a place kept again counts once. How far each reader is borne out is Laplace's
rule over what was decided: one borne out and one overruled before any is.

What it came to is kept, and said. Nothing here yet changes how far a telling holds in play.

Measured on her kept play records, 7 December 2026, with no reader named: of what she was told and met enough, 12 borne
out, 6 overruled, 22 undecided, most of them on test pages; on places of the web, 2 borne out.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from core.agency.what_meeting_things_does import (
    A_LEGEND,
    AVOID,
    CLICK,
    ITS_CODE,
    MEET,
    OVERRULES,
    SETTLED_ENOUGH,
    THE_RULES_BY_COLOUR,
)
from core.runtime.what_she_learned_still_holds import replays

logger = logging.getLogger(__name__)

__all__ = ["BORNE_OUT", "OVERRULED", "TALLY", "UNDECIDED", "came_to", "how_far_borne_out", "keep_what_tellings_came_to",
           "outcome"]

BORNE_OUT, OVERRULED, UNDECIDED = "borne out", "overruled", "undecided"
#: The record her keeper holds the tally under, across every place.
TALLY = "what each reader of hers told her of things came to"
READERS = (THE_RULES_BY_COLOUR, A_LEGEND, ITS_CODE)


def outcome(stance: str, evidence: Any) -> str | None:
    """What meeting a kind showed of ``stance``, by the bar her stance is overruled by; None where she has not met it
    enough, or where meetings do not weigh that stance. ``evidence`` is the kept row: touch sum, shoot, touched, passed,
    shot, pass sum, touches settled, passes settled, immediate."""
    try:
        touch_sum, _shoot, _touched, _passed, _shot, pass_sum, touches, passes, _now = (float(v) for v in evidence)
    except (TypeError, ValueError):
        return None
    if touches + passes < SETTLED_ENOUGH or stance not in (MEET, CLICK, AVOID):
        return None
    meet = (touch_sum / touches if touches else 0.0) - (pass_sum / passes if passes else 0.0)
    toward = meet if stance in (MEET, CLICK) else -meet
    return BORNE_OUT if toward >= OVERRULES else OVERRULED if toward <= -OVERRULES else UNDECIDED


def came_to(world: str, record: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """For each reader that told her of a kind in a place's kept ``record``, what each telling came to, keyed by the
    place and the kind's colour."""
    kinds = record.get("kinds") or []
    told, told_by, evidence = (record.get("told") or {}), (record.get("told_by") or {}), (record.get("evidence") or {})
    out: dict[str, dict[str, str]] = {}
    for kind, stance in told.items():
        by = told_by.get(kind)
        came = outcome(stance, evidence.get(kind)) if by else None
        try:
            colour = tuple(kinds[int(kind)]["colour"])
        except (IndexError, KeyError, TypeError, ValueError):
            continue
        if came is not None:
            out.setdefault(str(by), {})[f"{world}|{colour}"] = came
    return out


def keep_what_tellings_came_to(world: str, record: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Add what each telling in this place came to, to the tally across places, and keep it. Blocking: her keeper
    writes, so it is called where what she learned of the place is written, off the event loop."""
    from core.runtime.what_she_learned import recall, remember

    found = came_to(world, record)
    if not found:
        return {}
    held = recall(TALLY) or {}
    tally = {str(by): dict(outcomes) for by, outcomes in (held.get("readers") or {}).items()}
    for by, outcomes in found.items():
        tally.setdefault(by, {}).update(outcomes)
    remember(TALLY, {"readers": tally})
    for by in found:
        sure, of = how_far_borne_out(tally[by])
        logger.info("what %s told her of things: borne out %.2f, over %d decided", by, sure, of)
    return tally


def how_far_borne_out(outcomes: Mapping[str, str]) -> tuple[float, int]:
    """How far a reader's tellings are borne out, by Laplace's rule over those decided, and of how many."""
    right = sum(1 for came in outcomes.values() if came == BORNE_OUT)
    wrong = sum(1 for came in outcomes.values() if came == OVERRULED)
    return (right + 1) / (right + wrong + 2), right + wrong


@replays("told_by")
def _told_by_still_reads(world: str, record: dict[str, Any]) -> list[str]:
    """Who told her each kind in a kept place is still a reader of hers, of a kind she was told of."""
    told = record.get("told") or {}
    return [f"{world}: kind {kind} was told by {by!r}, which is no reader of hers or was told nothing"
            for kind, by in (record.get("told_by") or {}).items() if by not in READERS or kind not in told]
