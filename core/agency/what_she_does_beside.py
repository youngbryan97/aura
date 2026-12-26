"""What a key that takes her nowhere does to what is beside her, and what it uses up.

A plant is watered, a rock is broken, a pail is filled at the well. What the key made of a thing is kept by how the thing looked. Often
she has only so much to do it with, and marks at the edge of the place show how much: how many of them go at each use, and what brings
them back, is kept too. From that she knows how to come to what ended a stage: which thing is to be worked on, how often, and when she
has to fetch more.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.agency.what_she_does_there import MOST, Look, look_at, way_lengths
from core.perception.a_picture_that_waits import patches

__all__ = ["DoesBeside"]

#: The most squares a speck has.
A_SPECK = 2
#: A key and how the thing looked that it was used on.
Use = tuple[str, Look]


@dataclass
class DoesBeside:
    """What came of each such key beside each look of a thing."""

    did: dict[Use, Look] = field(default_factory=dict)
    ended: set[Use] = field(default_factory=set)
    harmed: set[Use] = field(default_factory=set)
    #: What has come to nothing, though there was something left to do it with.
    nothing: set[Use] = field(default_factory=set)
    #: How a mark looks that shows how much she has, how many go at a use, and to how many a use brings them.
    mark: tuple[Any, ...] | None = None
    takes: dict[Use, int] = field(default_factory=dict)
    fills: dict[Use, int] = field(default_factory=dict)
    #: What was still where it was, and as the key had left it, once she had gone a step: she has not taken hold of it.
    stays: set[Use] = field(default_factory=set)
    #: What she has just used a key on, by where it stood.
    just_now: dict[Place, Use] = field(default_factory=dict)
    #: How far each key takes her.
    steps: tuple[tuple[int, int], ...] = ()

    def around(self, at: Place, size: tuple[int, int], shape: tuple[int, ...]) -> list[Place]:
        """The places that a step from hers would take her to."""
        return [(at[0] + down, at[1] + across) for down, across in self.steps
                if 0 <= at[0] + down <= shape[0] - size[0] and 0 <= at[1] + across <= shape[1] - size[1]]

    def _beside(self, key: str, picture: np.ndarray, at: Place, size: tuple[int, int], things: np.ndarray) -> dict[Place, Use]:
        """What of all that stands about lies beside her there, as a key would be used on it. ``things`` says where anything stands: a wall does not."""
        return {place: (key, self._look(picture, place, size)) for place in self.around(at, size, picture.shape)
                if things[place[0]:place[0] + size[0], place[1]:place[1] + size[1]].any()}

    @staticmethod
    def _look(picture: np.ndarray, at: Place, size: tuple[int, int]) -> Look:
        """How a place looks but for specks: a tuft of the floor beside a thing is no part of it."""
        from scipy import ndimage

        part = picture[at[0]:at[0] + size[0], at[1]:at[1] + size[1]]
        colours, often = np.unique(part, return_counts=True)
        most = colours[often.argmax()]
        numbered, many = ndimage.label(part != most)
        if many > 1:
            small = np.bincount(numbered.ravel()) <= A_SPECK
            part = np.where(small[numbered], most, part)
        return look_at(part, (0, 0), size)

    def many(self, picture: np.ndarray) -> int:
        """How much she has, by the marks."""
        return 0 if self.mark is None else sum(one.kind == self.mark for one in patches(picture, [self.mark[0]]))

    def saw(self, key: str, before: np.ndarray, after: np.ndarray, at: Place, size: tuple[int, int], things: np.ndarray, counts: np.ndarray) -> None:
        """Such a key, she staying where she was."""
        uses = self.just_now = self._beside(key, before, at, size, things)
        if not uses or before.shape != after.shape:
            return
        changed = {place: (use, now) for place, use in uses.items() if (now := self._look(after, place, size)) != use[1]}
        away = (before != after) & ~counts
        for place in (at, *uses):
            away[place[0]:place[0] + size[0], place[1]:place[1] + size[1]] = False
        # Where it has neither ended the stage nor done anything to the thing, it was not by this that the last one ended.
        self.ended -= {use for place, use in uses.items() if place not in changed}
        had, has = self._marks(before, after, away, size)
        for use, now in changed.values():
            self.did[use] = now
            self.nothing.discard(use)
        if has < had:
            for use, _now in changed.values():
                self.takes[use] = max((had - has) // len(changed), 1)
        elif has > had:
            brought = [use for place, use in uses.items() if place not in changed and use not in self.nothing]
            if len(brought) == 1:
                self.fills[brought[0]] = has
        elif not changed and not away.any() and (self.mark is None or had):
            self.nothing |= {use for use in uses.values() if use not in self.did and use not in self.fills}

    def went(self, picture: np.ndarray, at: Place, size: tuple[int, int]) -> None:
        """She has gone a step to ``at``."""
        for place, use in self.just_now.items():
            clear = abs(place[0] - at[0]) >= size[0] or abs(place[1] - at[1]) >= size[1]
            if clear and self._look(picture, place, size) == self.did.get(use, use[1]):
                self.stays.add(use)
        self.just_now = {}

    def knows(self, key: str, picture: np.ndarray, at: Place, size: tuple[int, int], things: np.ndarray) -> bool:
        """Whether she has seen before what the key does to all that is beside her there, and that none of it goes with her from then on."""
        uses = set(self._beside(key, picture, at, size, things).values())
        return any(use in self.did or use in self.fills for use in uses) and uses <= self.stays | self.nothing

    def _marks(self, before: np.ndarray, after: np.ndarray, away: np.ndarray, size: tuple[int, int]) -> tuple[int, int]:
        """How many marks there were and are: of the ones she knows, or else of those of one look that have become more or fewer."""
        if self.mark is None and away.any():
            was, now = (Counter(one.kind for one in patches(picture, np.unique(picture[away]).tolist())
                                if one.size < size[0] * size[1]) for picture in (before, after))
            other = [kind for kind in was.keys() | now.keys() if was[kind] != now[kind]]
            if other:
                self.mark = max(other, key=lambda kind: (max(was[kind], now[kind]), str(kind)))
        return self.many(before), self.many(after)

    def ends(self, key: str, before: np.ndarray, at: Place, size: tuple[int, int], things: np.ndarray) -> None:
        """The stage has ended by such a key: by what has not come to nothing, and most likely by what is not known to do anything else."""
        uses = {use for use in self._beside(key, before, at, size, things).values() if use not in self.nothing and use not in self.fills}
        if not uses & self.ended:
            self.ended |= {use for use in uses if use not in self.did} or uses

    def lost(self, key: str, before: np.ndarray, at: Place, size: tuple[int, int], things: np.ndarray) -> None:
        """The stage was lost by it."""
        self.harmed |= {use for use in self._beside(key, before, at, size, things).values() if use not in self.did and use not in self.nothing}

    def next(self, picture: np.ndarray, at: Place, size: tuple[int, int], keys: list[str], things: np.ndarray, beside: Mapping[Place, Iterable[Place]]) -> tuple[Place, str] | None:
        """Where to go now and which key to press there: the first step of the shortest way to use one where that ended a stage."""
        known = {use for use in {*self.did, *self.ended, *self.fills} if use[0] in keys}
        if not known or not self.ended:
            return None
        looks = {use[1] for use in known}
        there = {place: {one: use[1] for one, use in self._beside("", picture, place, size, things).items()} for place in beside}
        there = {place: here for place, here in there.items() if not looks.isdisjoint(here.values())}
        far, turn = way_lengths(beside), count()
        met: set[tuple[Place, int, tuple[tuple[Place, Look], ...]]] = set()
        ahead: list[tuple[int, int, Place, int, tuple[tuple[Place, Look], ...], tuple[Place, str] | None, bool]] = [(0, next(turn), at, self.many(picture), (), None, False)]
        while ahead and len(met) < MOST:
            gone, _turn, here, many, changed, first, all_done = heappop(ahead)
            if all_done:
                return first
            if (here, many, changed) in met:
                continue
            met.add((here, many, changed))
            now = dict(changed)
            for place, beside_it in there.items():
                if (away := far(here).get(place)) is None:
                    continue
                for key in keys:
                    uses = {one: (key, now.get(one, look)) for one, look in beside_it.items()}
                    if any(use in self.harmed for use in uses.values()):
                        continue
                    left = many - sum(self.takes.get(use, min(self.takes.values(), default=0) if use in self.ended else 0) for use in uses.values())
                    if left < 0:
                        continue
                    step = first or (place, key)
                    if any(use in self.ended for use in uses.values()):
                        heappush(ahead, (gone + away + 1, next(turn), place, left, changed, step, True))
                        continue
                    left = max([left, *(self.fills[use] for use in uses.values() if use in self.fills)])
                    then = tuple(sorted({**now, **{one: self.did[use] for one, use in uses.items() if use in self.did}}.items()))
                    if left != many or then != changed:
                        heappush(ahead, (gone + away + 1, next(turn), place, left, then, step, False))
        return None
