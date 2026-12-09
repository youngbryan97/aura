"""How a meeting comes: from which side of a thing she met it, whether she was ahead of its going or behind it, and
which of the two closed the gap.

Bryan, 9 December 2026, of a walker in a game: what meeting it does may depend on how it is met. Landed on from
above, it is beaten; walked into from the side, it costs a life. A thing with a shield on the way it is going is
beaten from behind. A thing that is harmless to walk into can hurt when it comes into her. Kept as one stance for the
kind, such a thing is a run of gains and losses that settles nowhere (core/agency/meeting_by_what_she_is.py says the
same of what she is when she meets it).

So each meeting is told in a few plain terms that hold in any world where things have places and goings:

- which side of it she was on, in the picture's own frame, with down the way things fall: above it, below it, or
  beside it. The side is the way their boxes touch first, as boxes meet when one sweeps onto the other: the gap
  across and the gap up and down each close at how fast they close that way, and the later to close is the side;
- whether she was ahead of the way it was going, or behind it, where it was going at all: the side of it that faced
  its going, or the side that faced away;
- which of the two closed the gap: she came onto it, or it came onto her, by which of their goings was the more
  toward the other.

The terms are taken from the last picture before the two touched, as touching changes how both are going. Which of
them matters for a kind is not said here. A kind's meetings are kept with these terms, and a term that splits them
into gains on one side and losses on the other is found from her own record (meeting_by_what_she_is). Where the term
that pays names a side of the thing, that side is a place to go: just above it, or behind it (``where_to_meet_it``).

Nothing here knows a game, a walker or a shield.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

__all__ = ["ABOVE", "AHEAD", "BEHIND", "BELOW", "BESIDE", "HOW_MET", "IT_CAME", "SHE_CAME", "TOLD_APART",
           "Approaches", "down_by_the_pull", "how_it_met", "where_to_meet_it"]

ABOVE, BELOW, BESIDE = "she above it", "she below it", "she beside it"
AHEAD, BEHIND = "she ahead of it", "she behind it"
SHE_CAME, IT_CAME = "she came onto it", "it came onto her"

#: Every term this tells a meeting by.
HOW_MET = frozenset({ABOVE, BELOW, BESIDE, AHEAD, BEHIND, SHE_CAME, IT_CAME})

#: Whether meetings are told apart by how they came. Off, every meeting is told by the rest of its terms alone: the
#: arm a measure of this is held against.
TOLD_APART = True

#: The share of a whole turn within which one direction is taken to be along another: where it is nearer the one than
#: the other of two directions at right angles. A thing met from halfway between ahead and beside is neither.
_ALONG = math.cos(math.pi / 4)


def how_it_met(her_at: tuple[float, float], her_size: tuple[float, float], her_going: tuple[float, float],
               its_at: tuple[float, float], its_size: tuple[float, float], its_going: tuple[float, float],
               down: tuple[float, float] = (0.0, 1.0)) -> frozenset[str]:
    """The terms that tell how she and a thing meet, from where each stands (its middle), how big each is, and how
    each is going, just before they touch. ``down`` is the way things fall in the picture, a unit vector; where no
    pull is known the picture's own down is used."""
    if not TOLD_APART:
        return frozenset()
    reach_x = max(1e-6, (float(her_size[0]) + float(its_size[0])) / 2)
    reach_y = max(1e-6, (float(her_size[1]) + float(its_size[1])) / 2)
    # Where she stands from it, each way counted in how far their boxes reach that way.
    off_x = (float(her_at[0]) - float(its_at[0])) / reach_x
    off_y = (float(her_at[1]) - float(its_at[1])) / reach_y
    terms = set()
    down_x, down_y = down
    length = math.hypot(down_x, down_y) or 1.0
    down_x, down_y = down_x / length, down_y / length
    its_vx, its_vy = float(its_going[0]), float(its_going[1])
    side = _side_touched((off_x, off_y), ((float(her_going[0]) - its_vx) / reach_x, (float(her_going[1]) - its_vy) / reach_y))
    along = side[0] * down_x + side[1] * down_y
    across = abs(side[0] * -down_y + side[1] * down_x)
    if along or across:
        terms.add(BESIDE if across >= abs(along) else (BELOW if along > 0 else ABOVE))
    # Ahead of its going or behind it: the side of it facing the way it goes.
    its_speed = math.hypot(its_vx, its_vy)
    apart = math.hypot(off_x, off_y)
    if its_speed > 0.0 and apart > 0.0:
        facing = (off_x * its_vx / reach_x + off_y * its_vy / reach_y) / (
            apart * math.hypot(its_vx / reach_x, its_vy / reach_y))
        if facing >= _ALONG:
            terms.add(AHEAD)
        elif facing <= -_ALONG:
            terms.add(BEHIND)
    # Which closed the gap: how fast each was going toward the other, along the line between them.
    gap_x, gap_y = float(its_at[0]) - float(her_at[0]), float(its_at[1]) - float(her_at[1])
    gap = math.hypot(gap_x, gap_y)
    if gap > 0.0:
        toward_x, toward_y = gap_x / gap, gap_y / gap
        hers = float(her_going[0]) * toward_x + float(her_going[1]) * toward_y
        its = -(its_vx * toward_x + its_vy * toward_y)
        if max(hers, its) > 0.0 and hers != its:
            terms.add(SHE_CAME if hers > its else IT_CAME)
    return frozenset(terms)


def _side_touched(off: tuple[float, float], closing: tuple[float, float]) -> tuple[float, float]:
    """Where she stands from it along the one way their boxes touch first, as boxes meet when one sweeps onto the
    other (the swept-box test of collision): each way's gap closes in its own time at how fast they close that way,
    and the boxes touch when the later of the two has closed. Counted in their two sizes, as ``off``; ``closing`` is
    her going less its, in the same counting. Where neither gap is closing, the way she stands furthest out."""
    times = []
    for axis in (0, 1):
        gap = abs(off[axis]) - 1.0
        if gap <= 0.0:
            times.append(0.0)
        elif off[axis] * closing[axis] < 0.0:
            times.append(gap / abs(closing[axis]))
        else:
            times.append(math.inf)
    if all(math.isinf(t) for t in times) or times[0] == times[1]:
        axis = 0 if abs(off[0]) >= abs(off[1]) else 1
    else:
        axis = 0 if times[0] > times[1] else 1
    return (math.copysign(1.0, off[0]), 0.0) if axis == 0 else (0.0, math.copysign(1.0, off[1]))


def _box(thing: Any) -> tuple[float, float, float, float]:
    return thing.box()


def _apart(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def _state(thing: Any) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    return ((float(thing.x), float(thing.y)), (float(thing.w), float(thing.h)),
            (float(getattr(thing, "vx", 0.0)), float(getattr(thing, "vy", 0.0))))


class Approaches:
    """Where each thing near her stood from her, and how both were going, at the last picture they were apart: a
    meeting is told by that, not by the picture in which they already overlap."""

    def __init__(self) -> None:
        self._last: dict[int, tuple[tuple, tuple]] = {}
        #: The way things fall in the picture, where her world says (core/agency/what_the_place_does_to_her.py).
        self.down: tuple[float, float] = (0.0, 1.0)

    def saw(self, mine: Any, things: Iterable[Any]) -> None:
        """One picture: each thing within a size of hers, and apart from her, is kept as it stood."""
        if mine is None:
            self._last.clear()
            return
        hers = _box(mine)
        near = max(float(mine.w), float(mine.h))
        kept: dict[int, tuple[tuple, tuple]] = {}
        for thing in things:
            if thing.number == mine.number:
                continue
            theirs = _box(thing)
            close = (theirs[0] - near < hers[2] and hers[0] < theirs[2] + near
                     and theirs[1] - near < hers[3] and hers[1] < theirs[3] + near)
            if not close:
                continue
            if _apart(hers, theirs):
                kept[thing.number] = (_state(mine), _state(thing))
            elif thing.number in self._last:
                # Overlapping now: what it was before is what it came as.
                kept[thing.number] = self._last[thing.number]
        self._last = kept

    def terms(self, number: int, mine: Any = None, thing: Any = None) -> frozenset[str]:
        """How the thing numbered ``number`` came to meet her: from the last picture they were apart, else from now."""
        kept = self._last.get(number)
        if kept is None:
            if mine is None or thing is None:
                return frozenset()
            kept = (_state(mine), _state(thing))
        (her_at, her_size, her_going), (its_at, its_size, its_going) = kept
        return how_it_met(her_at, her_size, her_going, its_at, its_size, its_going, self.down)

    def forget(self) -> None:
        self._last.clear()


def where_to_meet_it(term: str, its_at: tuple[float, float], its_size: tuple[float, float],
                     its_going: tuple[float, float], her_at: tuple[float, float], her_size: tuple[float, float],
                     down: tuple[float, float] = (0.0, 1.0)) -> tuple[float, float] | None:
    """Where she would stand to meet a thing as ``term`` says: just above it, below it, beside it on her own side,
    ahead of its going or behind it, touching. None for a term that names no place (which of the two closes the gap),
    and for ahead or behind where it is not going."""
    reach_x = (float(her_size[0]) + float(its_size[0])) / 2
    reach_y = (float(her_size[1]) + float(its_size[1])) / 2
    down_x, down_y = down
    length = math.hypot(down_x, down_y) or 1.0
    down_x, down_y = down_x / length, down_y / length
    if term in (ABOVE, BELOW):
        way = (-down_x, -down_y) if term == ABOVE else (down_x, down_y)
    elif term == BESIDE:
        across = (-down_y, down_x)
        her_side = (float(her_at[0]) - float(its_at[0])) * across[0] + (float(her_at[1]) - float(its_at[1])) * across[1]
        way = across if her_side >= 0 else (-across[0], -across[1])
    elif term in (AHEAD, BEHIND):
        speed = math.hypot(float(its_going[0]), float(its_going[1]))
        if speed <= 0.0:
            return None
        way = (float(its_going[0]) / speed, float(its_going[1]) / speed)
        if term == BEHIND:
            way = (-way[0], -way[1])
    else:
        return None
    apart = abs(way[0]) * reach_x + abs(way[1]) * reach_y
    return float(its_at[0]) + way[0] * apart, float(its_at[1]) + way[1] * apart


def down_by_the_pull(physics: Any, kind: int | None) -> tuple[float, float]:
    """The way things fall where her ``kind`` is, as her physics measured it in free flight
    (core/perception/how_things_move_here.py): above a thing is against that pull. Where no pull is known, the
    picture's own down."""
    gravity = getattr(physics, "gravity", None)
    if kind is None or not callable(gravity):
        return 0.0, 1.0
    try:
        ax, ay = gravity(int(kind))
    except (TypeError, ValueError, KeyError):
        return 0.0, 1.0
    length = math.hypot(float(ax), float(ay))
    return (float(ax) / length, float(ay) / length) if length > 0.0 else (0.0, 1.0)
