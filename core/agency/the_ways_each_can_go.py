"""In a world that does not wait: where she and each thing can be over the moment she imagines, and what that shows
(core/cognition/where_each_can_be.py).

Places are cells of the picture the size of her own thing: the finest a place need be for her, as hers is the body
that has to fit in it. Her field is where her own plans take her middle, step by step, over every plan she imagines
(core/agency/imagining_ahead.py): a key held, a press and what it does over time, and any mix of them, so a jump is
only one of the ways she has been seen to go. A thing's field is where its ways could take it (``Capability``): the
goings its kind has been seen to have, whatever it is doing now. Its predicted path says where it will most likely
be; its field says where it could be.

What she sees is used three ways. A thing's swerve is given room only along the ways it can go (``swerve_shares``):
a walker that has never gone up cannot swerve up into a jump over it. Where she stands where something that costs her
could be within the moment, and nothing calls her elsewhere, she makes for the place she can stay where the most time
would pass before anything costly could be there: her field of safe travel (``a_safer_place``). And what she saw goes
into what play came to.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from core.cognition.round_what_stops_it import round_what_stops_it
from core.cognition.swept_boxes import SweptBoxes
from core.cognition.where_each_can_be import (
    Capability,
    Overlay,
    Ranges,
    directions,
    overlay,
    shifted,
)
from core.perception.how_things_move_here import FITTED_OVER_S, STILL_BELOW

__all__ = ["FITTED_OVER_S", "MOSTLY", "STILL_BELOW", "a_safer_place", "capability_of", "cells_of", "reach_of", "said_of",
           "swerve_shares", "what_she_sees", "windows_for"]

#: The share of a kind's goings its ways are read from: as her physics reads how fast a kind goes, what it is seen to do
#: but rarely is taken for a misreading (core/perception/how_things_move_here.py ``fastest``).
MOSTLY = 0.95


def capability_of(physics: Any, kind: int) -> Capability | None:
    """The ways things of ``kind`` can go, from the goings it and kinds like it have been seen to have, each way as
    fast as it mostly went that way (``MOSTLY``). None where it has not been seen going."""
    goings = getattr(physics, "goings", None)
    if not callable(goings):
        return None
    seen = goings(int(kind))
    if not seen:
        return None
    return Capability.seen(seen, directions(2), still_below=STILL_BELOW, mostly=MOSTLY)


def windows_for(within: float) -> tuple[float, ...]:
    """The spans of time a kind's reach is read over, up to ``within``: steps of the stretch a going is fitted over, as
    nothing shorter is seen better than its going is."""
    steps = max(1, math.ceil(within / FITTED_OVER_S - 1e-9))
    return tuple(round(FITTED_OVER_S * (step + 1), 6) for step in range(steps))


def reach_of(physics: Any, kind: int, going: Sequence[float], within: float) -> Ranges | Capability | None:
    """How far things of ``kind`` get in each span of time up to ``within`` (core/cognition/what_each_was_seen_to_cover.py):
    as seen of those heading as ``going`` does, where that was seen enough, else of all of them. Where no span of its
    kind was seen, the ways its goings show (``capability_of``), which go on as long as it is looked at. None where
    neither was seen."""
    travel = getattr(physics, "travel", None)
    if travel is not None:
        travel.ask(windows_for(within))
        alike = getattr(physics, "alike_kinds", None)
        kinds = alike(int(kind)) if callable(alike) else (int(kind),)
        heading = tuple(int(np.sign(v)) if abs(v) >= STILL_BELOW else 0 for v in going)
        ranges = travel.ranges(kinds, heading=heading, still_below=STILL_BELOW, mostly=MOSTLY, ways=directions(2))
        if ranges is not None:
            return ranges
    return capability_of(physics, kind)


def sent_by_each(physics: Any, things: Sequence[Any]) -> dict[int, dict[int, list[tuple[float, ...]]]]:
    """For each thing, by number, the kinds its kind sends and where on it they come out."""
    travel = getattr(physics, "travel", None)
    alike = getattr(physics, "alike_kinds", None)
    if travel is None or not callable(alike):
        return {}
    found = {}
    for thing in things:
        sent = travel.sent_by(alike(int(thing.kind)))
        if sent:
            found[int(thing.number)] = sent
    return found


def swerve_shares(physics: Any, things: Sequence[Any]) -> np.ndarray:
    """For each thing, how much of its swerve can turn it across and how much down: the share of its ways along each
    axis. One both ways for a thing whose ways are not known."""
    shares = np.ones((len(things), 2))
    for row, thing in enumerate(things):
        capability = capability_of(physics, int(getattr(thing, "kind", -1)))
        if capability is not None and capability.support.max(initial=0.0) > 0.0:
            shares[row] = (capability.share_along(0, STILL_BELOW), capability.share_along(1, STILL_BELOW))
    return shares


def cells_of(size: tuple[float, float], xs: np.ndarray, ys: np.ndarray) -> list[tuple[int, int]]:
    """The cell, a body of ``size`` to a cell, that each place falls in."""
    width, height = max(float(size[0]), 1.0), max(float(size[1]), 1.0)
    return list(zip((np.floor(np.asarray(xs) / width)).astype(int).tolist(),
                    (np.floor(np.asarray(ys) / height)).astype(int).tolist(), strict=True))


def per_second(reach: Ranges | Capability) -> np.ndarray:
    """The most a mover gets along each way in a second, over every span of time it was seen to last: how fast it can
    go each way."""
    if isinstance(reach, Capability):
        return np.maximum(reach.support, 0.0)
    lasted = ~np.isnan(reach.support).any(axis=1)
    if not lasted.any():
        return np.zeros(len(reach.ways))
    return np.maximum((reach.support[lasted] / reach.times[lasted, None]).max(axis=0), 0.0)


def bent_round(physics: Any, thing: Any, reach: Ranges | Capability | None, soonest: np.ndarray,
               cells: Sequence[tuple[int, int]], grown: tuple[float, float], size: tuple[float, float],
               picture: tuple[int, int] | None, around: Sequence[Any], within: float) -> np.ndarray | None:
    """Modelled routes around observed obstacles. Missing entries carry no impossibility proof."""
    meetings = getattr(physics, "meetings", None)
    solid = meetings.solid_to(int(thing.kind)) if meetings is not None else {}
    boxes = [((float(o.x), float(o.y)), (float(o.w), float(o.h))) for o in around
             if int(o.kind) in solid and not getattr(o, "moved", False) and int(o.number) != int(thing.number)]
    if reach is None or not boxes or picture is None or not len(cells):
        return None
    width, height = max(float(size[0]), 1.0), max(float(size[1]), 1.0)
    columns, rows = math.ceil(picture[1] / width), math.ceil(picture[0] / height)
    bent = round_what_stops_it(
        reach.ways, per_second(reach), (float(thing.x) / width, float(thing.y) / height),
        lambda cell: False, within,
        lambda cell: 0 <= cell[0] < columns and 0 <= cell[1] < rows, scale=(width, height),
        geometry=SweptBoxes(boxes, (float(thing.w), float(thing.h))))
    # Within reach of a cell is having its middle in any cell whose middle is that near.
    across = (math.ceil(grown[0] / width), math.ceil(grown[1] / height))
    near = [(dc, dr) for dc in range(-across[0], across[0] + 1) for dr in range(-across[1], across[1] + 1)
            if abs(dc) * width <= grown[0] and abs(dr) * height <= grown[1]]
    found = np.full(len(cells), np.inf)
    for index, (column, row) in enumerate(cells):
        round_it = min((bent.get((column + dc, row + dr), math.inf) for dc, dr in near), default=math.inf)
        if math.isfinite(round_it):
            found[index] = max(found[index], round_it)
    return found


def what_she_sees(size: tuple[float, float], start: tuple[float, float], times: np.ndarray,
                  paths: Iterable[tuple[np.ndarray, np.ndarray]], things: Sequence[Any], costly: Iterable[int],
                  physics: Any, picture: tuple[int, int] | None = None,
                  costs: Callable[[int], bool] | None = None, around: Sequence[Any] = ()) -> Overlay:
    """Her field from the paths of every plan she imagines (``paths``, her middle at each of ``times``), each thing's
    from how far its kind gets (``reach_of``; for a kind never seen going, where it stands), and the overlay of the two,
    over the moment imagined. ``costly`` names the things whose meeting costs her by number. What a thing sends, of a
    kind whose meeting ``costs`` her, is there before it is sent: from where on its sender it comes out, as far as its
    kind gets, named ("sent by", sender, kind). The ways out of each place are the places her ways would take her on to
    from there, inside the ``picture`` (tall, wide) where it is known; a thing whose kind's reach was read from too
    little is named unsure. Each thing goes round the things standing ``around`` that its kind does not go through.
    """
    here = cells_of(size, np.array([start[0]]), np.array([start[1]]))[0]
    hers: dict[tuple[int, int], float] = {here: 0.0}
    for xs, ys in paths:
        for cell, when in zip(cells_of(size, xs, ys), times.tolist(), strict=True):
            if when < hers.get(cell, math.inf):
                hers[cell] = when
    within = float(times[-1]) if len(times) else 0.0
    width, height = max(float(size[0]), 1.0), max(float(size[1]), 1.0)
    cells = list(hers)
    middles = np.array([((c + 0.5) * width, (r + 0.5) * height) for c, r in cells])
    still = Capability(directions(2), np.zeros(len(directions(2))))
    theirs, unsure, routed = {}, set(), {}
    costly = set(costly)
    for thing in things:
        capability = reach_of(physics, int(thing.kind), (float(thing.vx), float(thing.vy)), within)
        if capability is not None and not capability.known(MOSTLY):
            unsure.add(int(thing.number))
        reach = ((float(size[0]) + float(thing.w)) / 2, (float(size[1]) + float(thing.h)) / 2)
        # A cell is a body's width: a middle anywhere in it, not only at its centre.
        reach = (reach[0] + width / 2, reach[1] + height / 2)
        soonest = (capability or still).soonest((float(thing.x), float(thing.y)), middles, reach)
        route_times = bent_round(physics, thing, capability, soonest, cells, reach, size, picture, around, within)
        number = int(thing.number)
        if route_times is not None:
            routed[number] = {cell: float(when) for cell, when in zip(cells, route_times, strict=True) if when <= within}
        theirs[number] = {cell: float(when) for cell, when in zip(cells, soonest, strict=True) if when <= within}
    looks = getattr(physics, "looks", {}) or {}
    for sender, sent in (sent_by_each(physics, things) if costs is not None else {}).items():
        thing = next(t for t in things if int(t.number) == sender)
        for kind, places in sent.items():
            if not costs(int(kind)):
                continue
            reach = reach_of(physics, int(kind), (0.0, 0.0), within)
            if reach is None:
                continue
            side = math.sqrt(float(looks.get(kind, ((0, 0, 0), 0.0))[1]))
            grown = ((float(size[0]) + side) / 2 + width / 2, (float(size[1]) + side) / 2 + height / 2)
            soonest = np.full(len(cells), np.inf)
            for offset in set(places):
                soonest = np.minimum(soonest, reach.soonest((float(thing.x) + offset[0], float(thing.y) + offset[1]),
                                                            middles, grown))
            name = ("sent by", sender, int(kind))
            theirs[name] = {cell: float(when) for cell, when in zip(cells, soonest, strict=True) if when <= within}
            costly.add(name)
            if not reach.known(MOSTLY):
                unsure.add(name)
    ahead = shifted(hers, here)
    if picture is not None:
        columns, rows = math.ceil(picture[1] / width), math.ceil(picture[0] / height)

        def onward(cell: tuple[int, ...]) -> dict[tuple[int, ...], float]:
            return {there: when for there, when in ahead(cell).items()
                    if 0 <= there[0] < columns and 0 <= there[1] < rows}
    else:
        onward = ahead
    seen = overlay({"her": hers}, {"her": here}, theirs, costly=costly, within=within, onward=onward, unsure=unsure)
    return replace(seen, routed_arrivals=routed)


def a_safer_place(seen: Overlay | None, size: tuple[float, float],
                  stays: Iterable[tuple[float, float]]) -> tuple[float, float] | None:
    """Where something that costs her could be where she stands within the moment: of the places she can be and has
    stood still on before, the one where the most time would pass before anything costly could be there too, where
    that is more than where she stands. None where she is in nothing's path, or nowhere she can stay is safer."""
    if seen is None or not seen.in_its_path.get("her"):
        return None
    here = next((cell for cell, when in seen.hers.items() if when == 0.0), None)
    stood = set(cells_of(size, *map(np.array, zip(*stays, strict=True)))) if stays else set()
    choices = [cell for cell in seen.margin if cell in stood or cell == here]
    if not choices:
        return None
    best = max(choices, key=lambda cell: (seen.margin[cell], seen.ways_out.get(cell, 0), -seen.hers[cell]))
    if here is not None and seen.margin.get(best, -math.inf) <= seen.margin.get(here, -math.inf):
        return None
    width, height = max(float(size[0]), 1.0), max(float(size[1]), 1.0)
    return (best[0] + 0.5) * width, (best[1] + 0.5) * height


def said_of(seen: Overlay | None, describe: Any) -> dict[str, Any]:
    """What she saw over the moment, in words her report keeps: what could be where she stands and how soon, what can
    be nowhere she can, and how much of where she can be is hers before anything costly's."""
    if seen is None:
        return {}

    def named(who: Any) -> str:
        return f"what {describe(who[1])} sends" if isinstance(who, tuple) else describe(who)

    return {
        "could_be_where_she_is": {named(who): round(when, 2)
                                  for who, when in sorted(seen.in_its_path.get("her", {}).items(), key=repr)},
        "can_be_nowhere_she_can": sorted(named(who) for who in seen.out_of_reach),
        "places_she_can_be": len(seen.hers),
        "observed_geometry_route_counts": {describe(number): len(field) for number, field in seen.routed_arrivals.items()},
        "hers_first": len(seen.clean),
        "she_cannot_keep_ahead_of": sorted(named(who) for who in seen.unavoidable),
        "ways_not_yet_known": sorted(named(who) for who in seen.unsure),
    }
