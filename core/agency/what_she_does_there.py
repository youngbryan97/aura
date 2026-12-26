"""What a key that takes her nowhere does, by how she looks as she presses it and by what she is standing on.

Such a key takes a thing up, sets it down, sows, waters, opens. What comes of it hangs on two things: what she has about her, which
shows on her, and what is under her. Both are read as they look. What it made of the two is kept, and so is how things were as it
ended a stage. From that she knows how to come to where it ends: what has to be fetched first, and what it has to be used on before.
What it made of the place under her shows only once she has gone from there.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place

__all__ = ["MOST", "DoesThere", "Look", "look_at", "way_lengths"]

Look = tuple[tuple[int, int], bytes]
How = tuple[str, Look, Look]
#: So many ways things may stand she looks through, at the most.
MOST = 1500


def look_at(picture: np.ndarray, at: Place, size: tuple[int, int]) -> Look:
    part = picture[max(at[0], 0):at[0] + size[0], max(at[1], 0):at[1] + size[1]]
    return part.shape, part.astype(np.int32).tobytes()


def _in_one_colour(look: Look) -> int | None:
    colours = np.unique(np.frombuffer(look[1], np.int32))
    return int(colours[0]) if len(colours) == 1 else None


@dataclass
class DoesThere:
    """What came of each such key, and what the place is like where she stands."""

    did: dict[How, tuple[Look, Look]] = field(default_factory=dict)
    ended: set[How] = field(default_factory=set)
    #: Those after which she has seen the place again.
    seen: set[How] = field(default_factory=set)
    #: The keys that came to nothing on bare ground: what they do they do to what she is on. And those that did something to it.
    idle: set[str] = field(default_factory=set)
    does: set[str] = field(default_factory=set)
    #: The place as it was last seen without her, and whether what is under her now may have changed since.
    under: np.ndarray | None = None
    unsure: bool = False
    #: What was done where she stands, the place not having been seen since.
    waits: tuple[How, Place] | None = None

    def begin(self, picture: np.ndarray | None = None, at: Place | None = None, size: tuple[int, int] = (0, 0), ground: int = 0) -> None:
        self.under, self.unsure, self.waits = None, False, None
        if picture is not None:
            self.under = picture.copy()
            if at is not None:
                self.under[max(at[0], 0):at[0] + size[0], max(at[1], 0):at[1] + size[1]] = ground

    def here(self, picture: np.ndarray, at: Place, size: tuple[int, int]) -> tuple[Look, Look] | None:
        """How she looks, and what she stands on, where both are known."""
        if self.under is None or self.unsure:
            return None
        return look_at(picture, at, size), look_at(self.under, at, size)

    def saw(self, key: str, stays: bool, was: Place, now: Place, size: tuple[int, int], before: np.ndarray, after: np.ndarray, ground: int,
            counts: np.ndarray) -> None:
        """An act of hers. ``stays`` says that the key is one that takes her nowhere."""
        if self.under is None or self.under.shape != after.shape:
            self.begin(before, was, size, ground)
        assert self.under is not None
        if was == now and stays and (looks := self.here(before, was, size)) is not None:
            how, mine = (key, *looks), look_at(after, was, size)
            anything = bool(((before != after) & ~counts).any())
            if _in_one_colour(looks[1]) == ground:
                (self.does if anything and key not in self.idle else self.idle).add(key)
            elif anything and key in self.idle:
                self.does.add(key)
            if how in self.seen and self.did[how][0] == mine:
                # It has done with her what it did before, so with the place too.
                shape, squares = self.did[how][1]
                self.under[max(was[0], 0):was[0] + size[0], max(was[1], 0):was[1] + size[1]] = np.frombuffer(squares, np.int32).reshape(shape)
            else:
                self.did[how], self.waits = (mine, looks[1]), (how, was)
                self.unsure = anything
        hidden = self.under[max(now[0], 0):now[0] + size[0], max(now[1], 0):now[1] + size[1]].copy()
        self.under = after.copy()
        self.under[max(now[0], 0):now[0] + size[0], max(now[1], 0):now[1] + size[1]] = hidden
        if was != now:
            if self.waits is not None and self.waits[1] == was and not (abs(now[0] - was[0]) < size[0] and abs(now[1] - was[1]) < size[1]):
                self.did[self.waits[0]] = self.did[self.waits[0]][0], look_at(after, was, size)
                self.seen.add(self.waits[0])
            self.waits, self.unsure = None, False

    def ends(self, key: str, before: np.ndarray, at: Place, size: tuple[int, int], ground: int) -> None:
        """The stage has ended by such a key. On bare ground that says nothing of the place."""
        if (looks := self.here(before, at, size)) is not None and _in_one_colour(looks[1]) != ground:
            self.ended.add((key, *looks))

    def _changes(self, how: How) -> bool:
        return how not in self.did or self.did[how] != (how[1], how[2])

    def untried(self, picture: np.ndarray, at: Place, size: tuple[int, int], keys: Iterable[str], ground: int) -> str | None:
        """A key that has not been pressed on what she stands on, she looking as she does."""
        if (looks := self.here(picture, at, size)) is None or _in_one_colour(looks[1]) == ground:
            return None
        return next((key for key in keys if key in self.idle and (key, *looks) not in self.did and (key, *looks) not in self.ended), None)

    def next(self, picture: np.ndarray, at: Place, size: tuple[int, int], keys: list[str], ground: int, beside: Mapping[Place, Iterable[Place]],
             counts: np.ndarray, to_the_end: bool) -> tuple[Place, str] | None:
        """Where to go now and which key to press there: the first step of the shortest way to what ended a stage, or, not
        ``to_the_end``, to what has not been tried."""
        keys = [key for key in keys if key in self.idle & self.does]
        if self.under is None or not keys or (to_the_end and not self.ended):
            return None
        spots = {place: look for place in beside if _in_one_colour(look := look_at(self.under, place, size)) != ground
                 and not counts[max(place[0], 0):place[0] + size[0], max(place[1], 0):place[1] + size[1]].any() and not (self.unsure and place == at)}
        far, turn = way_lengths(beside), count()
        met: set[tuple[Place, Look, tuple[tuple[Place, Look], ...]]] = set()
        # How far she has gone, where she is, how she looks, what is otherwise by then, the first thing she did, and whether that is all.
        ahead: list[tuple[int, int, Place, Look, tuple[tuple[Place, Look], ...], tuple[Place, str] | None, bool]] = [
            (0, next(turn), at, look_at(picture, at, size), (), None, False)]
        while ahead and len(met) < MOST:
            gone, _turn, here, mine, changed, first, all_done = heappop(ahead)
            if all_done:
                return first
            if (here, mine, changed) in met:
                continue
            met.add((here, mine, changed))
            for place, look in {**spots, **dict(changed)}.items():
                if (away := far(here).get(place)) is None:
                    continue
                for key in keys:
                    how, step = (key, mine, look), first or (place, key)
                    known = how in self.did or how in self.ended
                    if (how in self.ended and self._changes(how)) if to_the_end else not known:
                        heappush(ahead, (gone + away + 1, next(turn), place, mine, changed, step, True))
                    elif how in self.did and self._changes(how):
                        to, left = self.did[how]
                        heappush(ahead, (gone + away + 1, next(turn), place, to, tuple(sorted({**dict(changed), place: left}.items())), step, False))
        return None


def way_lengths(beside: Mapping[Place, Iterable[Place]]) -> Callable[[Place], dict[Place, int]]:
    """How many steps it is from a place to every other, worked out once for each place that is asked of."""
    known: dict[Place, dict[Place, int]] = {}

    def far(start: Place) -> dict[Place, int]:
        if start not in known:
            came, edge = {start: 0}, [start]
            for here in edge:
                for to in beside.get(here, ()):
                    if to not in came:
                        came[to] = came[here] + 1
                        edge.append(to)
            known[start] = came
        return known[start]

    return far
