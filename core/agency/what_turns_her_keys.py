"""What turns the keys about, so that each takes her another way than it did.

She has found out which way each key goes. Then one takes her back where nothing stood before her, or two of them take her as they
would if all were turned a quarter or seen in a glass. It began where she last came onto something, so that is taken to be what did it,
and the next of its kind will do as much. In her head a key keeps the name of the way it goes, and only her hand has to know which one
that is now. A stage begins with the keys as they were at first.

Nothing here knows a game.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.agency.the_rules_of_a_waiting_world import WAYS, Place

__all__ = ["SAME", "WhatTurnsHerKeys", "go_by", "key_for"]

#: Down and across, each as so much of the way down and of the way across that a key was for.
Turn = tuple[int, int, int, int]
SAME: Turn = (1, 0, 0, 1)
BACK: Turn = (-1, 0, 0, -1)
#: All other ways that four keys can go and stay opposite and beside each other as they were: back, in a glass, a quarter round.
TURNS: tuple[Turn, ...] = (BACK, (1, 0, 0, -1), (-1, 0, 0, 1), (0, 1, -1, 0), (0, -1, 1, 0), (0, 1, 1, 0), (0, -1, -1, 0), SAME)
NAMED = {way: name for name, way in WAYS.items()}
#: By so many keys it has to be told, where none of them took her back.
BY_KEYS = 2


def _apply(turn: Turn, way: Place) -> Place:
    return turn[0] * way[0] + turn[1] * way[1], turn[2] * way[0] + turn[3] * way[1]


def _after(turn: Turn, first: Turn) -> Turn:
    down, across = _apply(turn, (first[0], first[2])), _apply(turn, (first[1], first[3]))
    return down[0], across[0], down[1], across[1]


def go_by(turn: Turn, key: str) -> str:
    """The key by the way it goes under the turn."""
    return NAMED[_apply(turn, WAYS[key])] if key in WAYS else key


def key_for(turn: Turn, way: str) -> str:
    """The key that goes the way under the turn."""
    return next((key for key in WAYS if go_by(turn, key) == way), way)


@dataclass
class WhatTurnsHerKeys:
    now: Turn = SAME
    #: By how it looks: what coming onto it does to the keys.
    by: dict[bytes, Turn] = field(default_factory=dict)
    #: What she last came onto that was not the bare floor, from which act on it would count, how the keys went until then, and which
    #: way each has gone since.
    onto: bytes | None = None
    begun: int = 0
    until_then: Turn = SAME
    since: list[tuple[str, str]] = field(default_factory=list)

    def begins(self, act: int) -> None:
        """A stage begins, or begins again."""
        self.now, self.onto, self.begun, self.until_then, self.since = SAME, None, act, SAME, []

    def saw(self, act: int, key: str, went: str, onto: bytes | None, was_open: bool) -> bool:
        """Takes in which way a key took her and what she came onto by it, None for the bare floor. ``was_open`` is whether nothing kept
        her from going as the key was taken to go. Whether the keys turn out to have gone otherwise since ``begun``."""
        meant, otherwise = go_by(self.now, key), False
        self.since.append((key, went))
        if went != meant:
            fits = [turn for turn in TURNS if all(go_by(turn, one) == way for one, way in self.since)]
            if fits and (was_open and went == go_by(BACK, meant) or len({one for one, _way in self.since}) >= BY_KEYS):
                self.now, otherwise = fits[0], True
                if self.onto is not None:
                    self.by[self.onto] = _after(fits[0], _back_from(self.until_then))
        if onto is not None and not otherwise:
            self.comes_onto(act, onto)
        return otherwise

    def comes_onto(self, act: int, onto: bytes) -> None:
        self.onto, self.begun, self.until_then, self.since = onto, act + 1, self.now, []
        self.now = _after(self.by.get(onto, SAME), self.now)


def _back_from(turn: Turn) -> Turn:
    """The turn that undoes it."""
    return next(one for one in TURNS if _after(one, turn) == SAME)
