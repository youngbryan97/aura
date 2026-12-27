"""One that is left in her place: a key puts her back to where the stage began, and something cut like her goes the way she had gone and
comes to stand where she stood.

A gate that is open only while she stands on a plate is no use to her alone. Where a key has once left one in her place, she can have it stand
there for her: she goes to the plate by the shortest way, presses that key, and goes to the gate while the other is on its way. What is
learned is what is seen, that something cut like her came to stand where she had pressed the key. How it comes there is its own affair.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from core.agency.the_rules_of_a_waiting_world import WAYS, Place, Shape

__all__ = ["InHerPlace"]

#: It may set out a little later than she did, and be told of by the act after.
A_LITTLE_LATER = 3


class _Due(NamedTuple):
    key: str
    #: What lies there while nobody stands there.
    bare: dict[Place, int]
    #: How many acts it took her. Before so many it may be there and go away once more, as she did.
    took: int
    #: How many others stood there for her as the key was pressed.
    beside: int
    #: Where she had been on her way there, which is the way it goes.
    way: frozenset[Place]
    #: It has stood there before, and sets out again with every one that is left after it.
    again: bool = False


@dataclass
class InHerPlace:
    """Which key has left one, and where one stands now or is to come to."""

    #: By the key and how many stood there already: how often one more has come to stand, and how often none.
    left: Counter[tuple[str, int]] = field(default_factory=Counter)
    none: Counter[tuple[str, int]] = field(default_factory=Counter)
    #: The keys that have never taken her anywhere but to where the stage began.
    sets_back: set[str] = field(default_factory=set)
    not_so: set[str] = field(default_factory=set)
    #: Whether her last act has put her back.
    called_back: bool = False
    due: dict[Place, _Due] = field(default_factory=dict)
    stand: dict[Place, _Due] = field(default_factory=dict)
    tried: Counter[Place] = field(default_factory=Counter)
    #: Where one stands and she has made use of it.
    used: set[Place] = field(default_factory=set)
    #: Where one has come to stand or has gone from by the last act, or she was called away from.
    just_now: set[Place] = field(default_factory=set)
    #: Where she has been since then.
    been: set[Place] = field(default_factory=set)
    #: Her acts since she last set out from where the stage began.
    since: int = 0

    def begin(self, another_stage: bool) -> None:
        self.due.clear()
        self.stand.clear()
        self.used.clear()
        self.been.clear()
        self.since = 0
        if another_stage:
            self.tried.clear()

    @property
    def key(self) -> str | None:
        return next((one[0] for one, often in self.left.most_common() if often > self.none[one]), None)

    def where_they_go(self) -> set[Place]:
        """Where one that is on its way may be now, and where one stands."""
        return {*self.stand, *self.just_now, *(place for due in self.due.values() for place in due.way)}

    def leaves_another(self) -> bool:
        """Whether it is still thought to leave one more beside those that stand there. What is not known yet is taken to be so."""
        return self.key is not None and self.left[self.key, len(self.stand)] >= self.none[self.key, len(self.stand)]

    def set_her_back(self, key: str, step: Place | None, was: Place, at: Place, first: Place | None) -> bool:
        """Whether the key has only put her back to where the stage began, and so takes her no way of its own."""
        if key in WAYS or key in self.not_so or was == at or first is None or (step is not None and key not in self.sets_back):
            return False
        (self.sets_back if at == first else self.not_so).add(key)
        self.sets_back -= self.not_so
        self.called_back = at == first
        return self.called_back

    def saw(self, key: str, was: Place, at: Place, hers: Shape, bare: np.ndarray, after: np.ndarray, ground: int) -> None:
        """One act of hers, with the picture ``bare`` of her before it and the picture after it."""
        self.since += was != at
        self.just_now = set()
        for place, due in list(self.due.items()):
            if self.since >= due.took and place != at and _is_there(hers, place, due.bare, after, ground):
                self.left[due.key, due.beside] += not due.again
                self.stand[place] = self.due.pop(place)
                self.just_now.add(place)
            elif self.since > due.took + A_LITTLE_LATER:
                self.none[due.key, due.beside] += not due.again
                del self.due[place]
        if self.called_back:
            # Those that stand for her go their way once more from where the stage began, and the last that was left after them.
            others = {**self.due, **self.stand}
            self.due = {place: one._replace(again=True) for place, one in others.items() if place != was}
            self.stand.clear()
            self.due[was] = _Due(key, {one: int(bare[one]) for one in hers.squares(was)}, self.since - 1, len(others), frozenset({*self.been, was}))
            self.been.clear()
            self.since = 0
            self.just_now = {was, *others}
        for place, one in list(self.stand.items()):
            if place != at and not _is_there(hers, place, one.bare, after, ground):
                del self.stand[place]
                self.used.discard(place)
                self.just_now.add(place)
        self.been.add(at)


def _is_there(hers: Shape, at: Place, bare: dict[Place, int], picture: np.ndarray, ground: int) -> bool:
    """Whether something cut like her is there, in whatever colour, that was not."""
    shows = {place: (int(picture[place]), colour) for place, colour in hers.squares(at).items()
             if 0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1]}
    now = {one for one, colour in shows.values() if colour == hers.main}
    return len(now) == 1 and ground not in now and any(one != bare[place] for place, (one, colour) in shows.items() if colour == hers.main)
