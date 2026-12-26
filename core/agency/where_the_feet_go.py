"""Bringing what is carried by several others to a place: which of them is put where, one after another.

A body that hangs between its feet goes a share of the way each foot goes. It is not taken hold of itself, and it may have to rest
on the way where it can, as each foot has to. This looks for the fewest feet to move: one that brings it there, two that do, and
where two do not, the moves first that bring it nearest to where two would.

Nothing here knows a game.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place

__all__ = ["Foot", "feet_to_move"]

#: How many beginnings are kept at each move, and how many places of one foot are looked at from each.
KEPT = 24
OF_EACH = 6
#: The most feet moved one after another.
MOST_MOVES = 7

Spot = tuple[float, float]


@dataclass(frozen=True)
class Foot:
    """One that carries: where its middle is, what share of its way the body goes, and where on the picture it can be put."""

    at: Spot
    share: float
    free: np.ndarray


def _lands(free: np.ndarray, down: np.ndarray, across: np.ndarray) -> np.ndarray:
    """Whether each of the spots is a place that is free."""
    down, across = np.rint(down).astype(int), np.rint(across).astype(int)
    inside = (down >= 0) & (down < free.shape[0]) & (across >= 0) & (across < free.shape[1])
    lands: np.ndarray = np.zeros(down.shape, bool)
    lands[inside] = free[down[inside], across[inside]]
    return lands


def _rests(free: np.ndarray, down: np.ndarray, across: np.ndarray) -> np.ndarray:
    """Whether the body can be at each of the spots. One between two places may be drawn at either, down and across, so all are to be free."""
    rests: np.ndarray = np.ones(np.shape(down), bool)
    for one in (np.floor, np.ceil):
        for two in (np.floor, np.ceil):
            rests &= _lands(free, one(down), two(across))
    return rests


def _with_two(body: Spot, to: Spot, feet: list[Foot], rests: np.ndarray, last: int | None) -> list[tuple[int, Place]] | None:
    """One foot, or else two, that bring the body there: of all ways the one that goes the least far."""
    best: tuple[float, list[tuple[int, Place]]] | None = None
    for number, foot in enumerate(feet):
        want = foot.at[0] + (to[0] - body[0]) / foot.share, foot.at[1] + (to[1] - body[1]) / foot.share
        if number != last and _lands(foot.free, np.array([want[0]]), np.array([want[1]]))[0]:
            far = float(np.hypot(want[0] - foot.at[0], want[1] - foot.at[1]))
            if best is None or far < best[0]:
                best = far, [(number, (round(want[0]), round(want[1])))]
    if best is not None:
        return best[1]
    for number, foot in enumerate(feet):
        if number == last:
            continue
        downs, acrosses = np.nonzero(foot.free)
        then = body[0] + foot.share * (downs - foot.at[0]), body[1] + foot.share * (acrosses - foot.at[1])
        can = _rests(rests, *then)
        far = np.hypot(downs - foot.at[0], acrosses - foot.at[1])
        for other, second in enumerate(feet):
            if other == number:
                continue
            wants = second.at[0] + (to[0] - then[0]) / second.share, second.at[1] + (to[1] - then[1]) / second.share
            ends = can & _lands(second.free, *wants) & ((np.abs(np.rint(wants[0]) - downs) > 2) | (np.abs(np.rint(wants[1]) - acrosses) > 2))
            if not ends.any():
                continue
            whole = np.where(ends, far + np.hypot(wants[0] - second.at[0], wants[1] - second.at[1]), np.inf)
            one = int(whole.argmin())
            if best is None or whole[one] < best[0]:
                best = float(whole[one]), [(number, (int(downs[one]), int(acrosses[one]))), (other, (round(float(wants[0][one])), round(float(wants[1][one]))))]
    return None if best is None else best[1]


def feet_to_move(body: Spot, to: Spot, feet: list[Foot], rests: np.ndarray) -> list[tuple[int, Place]]:
    """Which foot to put where, in order, for the body to come to ``to``; ``rests`` says where the body can come to rest. Nothing
    where no way is found."""
    begun: list[tuple[Spot, list[Foot], list[tuple[int, Place]]]] = [(body, feet, [])]
    for _move in range(MOST_MOVES - 1):
        for at, now, moved in begun:
            ends = _with_two(at, to, now, rests, moved[-1][0] if moved else None)
            if ends is not None:
                return moved + ends
        further = []
        for at, now, moved in begun:
            for number, foot in enumerate(now):
                if moved and moved[-1][0] == number:
                    continue
                downs, acrosses = np.nonzero(foot.free)
                then = at[0] + foot.share * (downs - foot.at[0]), at[1] + foot.share * (acrosses - foot.at[1])
                left = np.where(_rests(rests, *then), np.hypot(then[0] - to[0], then[1] - to[1]), np.inf)
                for one in _spread(left, then):
                    place = int(downs[one]), int(acrosses[one])
                    feet_then = [Foot((float(place[0]), float(place[1])), foot.share, foot.free) if which == number else other for which, other in enumerate(now)]
                    further.append((float(left[one]), (float(then[0][one]), float(then[1][one])), feet_then, [*moved, (number, place)]))
        further.sort(key=lambda one: one[0])
        begun = [(at, now, moved) for _left, at, now, moved in further[:KEPT]]
        if not begun:
            break
    return []


def _spread(left: np.ndarray, then: tuple[np.ndarray, np.ndarray]) -> list[int]:
    """The nearest few, no two of them beside each other."""
    chosen: list[int] = []
    left = left.copy()
    while len(chosen) < OF_EACH and np.isfinite(left).any():
        one = int(left.argmin())
        chosen.append(one)
        left[np.hypot(then[0] - then[0][one], then[1] - then[1][one]) < 3] = np.inf
    return chosen
