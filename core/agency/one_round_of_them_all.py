"""In what order to go to several places, so that the whole round takes the fewest acts, with an end to come to last and only so much to go on with.

What is nearest first is often not the shortest round. The rounds are looked through from the shortest on (Dijkstra, 1959), each by which places it has been
to, where it stands and how things lie then, so that a gate that something on the way opens is open for the rest of it. A round that would run out of what
there is to go on with, before it comes to what fills that again, is none.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from heapq import heappop, heappush
from itertools import count
from typing import Any, NamedTuple

__all__ = ["MOST_IN_A_ROUND", "Round", "the_shortest_round"]

#: So many places are looked through in every order. The orders of more than this are too many.
MOST_IN_A_ROUND = 8
#: The most ways from one place to another that are worked out for one round.
MOST_WAYS = 240

Way = list[tuple[str, Any]]


class Round(NamedTuple):
    """The first way of it, how many acts all of it takes, and whether the end can still be come to after it."""

    first: Way
    acts: int
    whole: bool


def the_shortest_round(start: Any, places: Sequence[Hashable], fills: Sequence[Hashable], way: Callable[[Any, Hashable], Way | None],
                       comes_by: Callable[[Way], set[Hashable]], as_it_is: Callable[[Any], Hashable], last: Callable[[Any], int | None],
                       left: int | None = None, full: int | None = None, by: Sequence[Hashable] = ()) -> Round | None:
    """From ``start`` to every one of ``places``, and to as many of ``fills`` as it takes, ``by`` others where that serves. ``way`` leads from how things stand to a place, ``comes_by`` says
    which places lie on a way, ``as_it_is`` tells what of a standing matters for what comes, ``last`` how many acts it is from there to the end, or nothing
    where it can no more be come to: a round after which it can goes before every one after which it cannot. ``left`` is the act at which there is nothing left to go on with, and ``full`` the same with it full."""
    if not places or len(places) + len(fills) + len(by) > MOST_IN_A_ROUND:
        return None
    turn, all_of_them, ways = count(), frozenset(places), 0
    known: dict[tuple[Hashable, Hashable], Way | None] = {}
    best: dict[tuple[frozenset[Hashable], Hashable], list[tuple[int, int]]] = {}
    cut_off: Round | None = None
    rounds: list[tuple[int, int, Any, frozenset[Hashable], int, Way, bool]] = [(0, next(turn), start, frozenset(), left or 0, [], False)]
    while rounds:
        acts, _turn, stands, been, still, first, ended = heappop(rounds)
        if ended:
            return Round(first, acts, True)
        here = been, as_it_is(stands)
        if any(before <= acts and more >= still for before, more in best.get(here, ())):
            continue
        best.setdefault(here, []).append((acts, still))
        if all_of_them <= been:
            if (to_the_end := last(stands)) is None:
                cut_off = cut_off or Round(first, acts, False)
            elif left is None or to_the_end <= still:
                heappush(rounds, (acts + to_the_end, next(turn), stands, been, still, first, True))
        for place in (*places, *by, *(fills if left is not None else ())):
            if place in been:
                continue
            if (key := (here[1], place)) not in known:
                ways += 1
                if ways > MOST_WAYS:
                    return cut_off
                known[key] = way(stands, place)
            leg = known[key]
            if not leg or (left is not None and (len(leg) > still or (len(leg) == still and place not in fills))):
                continue
            came_by = comes_by(leg)
            after = still - len(leg) if place not in fills else (full or 0) - 1
            heappush(rounds, (acts + len(leg), next(turn), leg[-1][1], been | {place} | came_by, after, first or leg, False))
    return cut_off
