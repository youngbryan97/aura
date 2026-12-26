"""What shows at each act of a stage whatever she does: lights that go on and off, floor that is there at every other act, a guard on
its round and all it sees.

She keeps what showed at every act since the stage began, but for where she was herself. What another try showed otherwise at the same
act was no clock's doing and is left out. Once the pictures come round again she knows them for good. And of a colour that lay under
her each time she lost, and never when she did not, she knows that it must not lie under her: after one loss where nothing else that
lay there can have been it, after two otherwise.

Nothing here knows a game.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["ByTheClock"]

Place = tuple[int, int]
NOT_SEEN = -1
#: How many losses a colour has to account for.
LOST_ON = 2
#: The longest round she looks for, and how much of what changes has to come round again in it.
LONGEST = 64
NEARLY_ALL = 0.95


@dataclass
class ByTheClock:
    """One stage by its clock, over all the tries at it."""

    shown: dict[int, np.ndarray] = field(default_factory=dict)
    #: The squares that showed one thing in one try and another in the next, at the same act.
    loose: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    #: At which act she was where, and whether the stage was lost there.
    stood: list[tuple[int, frozenset[Place], bool]] = field(default_factory=list)
    moment: int = 0
    #: What has been found out about colours, on this stage and those before.
    harms: set[int] = field(default_factory=set)
    #: The squares that only count her acts. They go by the clock too, and never come round.
    counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    _round: tuple[tuple[int, int], int | None] = ((0, 0), None)
    #: The squares that did not come round with the rest: a pit that was filled, a door that was opened.
    _out_of_it: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    _perils: tuple[int, tuple[Any, ...] | None] = (-1, None)
    #: The squares that in one try have shown one thing, then another and then a third or the first again. A pit that was filled is not of them.
    comes_and_goes: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    _seen_last: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int16))
    _changed: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))

    def begin(self, picture: np.ndarray, hers: set[Place], again: bool) -> None:
        """A stage as it begins, for the first time or ``again``."""
        if not again or self.loose.shape != picture.shape:
            self.shown.clear()
            self.stood.clear()
            self.loose, self.comes_and_goes = np.zeros(picture.shape, bool), np.zeros(picture.shape, bool)
        self.moment, self._perils = 0, (-1, None)
        self._seen_last, self._changed = np.full(picture.shape, NOT_SEEN, np.int16), np.zeros(picture.shape, bool)
        if hers:
            self._keep(picture, hers)

    def acted(self, picture: np.ndarray, hers: set[Place], own: set[Place], lost: bool) -> None:
        """An act after which she covers the squares ``hers``, or would have, had the stage not been lost. ``own`` are all the squares
        whose look is her own doing."""
        self.moment += 1
        self.stood.append((self.moment, frozenset(hers), lost))
        if hers and (not lost or self._still_shows_the_place(picture)):
            self._keep(picture, own | hers)

    def _still_shows_the_place(self, picture: np.ndarray) -> bool:
        """Whether what shows as the stage is lost is still the stage, and not something put up in its place."""
        last = self.shown.get(self.moment - 1)
        return last is not None and last.shape == picture.shape and float((last == picture)[last != NOT_SEEN].mean()) >= NEARLY_ALL

    def _keep(self, picture: np.ndarray, own: set[Place]) -> None:
        seen: np.ndarray = picture.astype(np.int16)
        for down, across in own:
            if 0 <= down < seen.shape[0] and 0 <= across < seen.shape[1]:
                seen[down, across] = NOT_SEEN
        if seen.shape == self._seen_last.shape:
            there = seen != NOT_SEEN
            otherwise = there & (self._seen_last != NOT_SEEN) & (seen != self._seen_last)
            self.comes_and_goes |= otherwise & self._changed
            self._changed |= otherwise
            self._seen_last = np.where(there, seen, self._seen_last)
        before = self.shown.get(self.moment)
        if before is not None:
            both = (before != NOT_SEEN) & (seen != NOT_SEEN)
            self.loose |= both & (before != seen)
            seen = np.where(seen == NOT_SEEN, before, seen)
        self.shown[self.moment] = seen

    def _changing(self) -> np.ndarray:
        """The squares that have shown more than one thing in this stage, whatever she did."""
        pictures = np.stack(list(self.shown.values()))
        most, least = pictures.max(0), np.where(pictures == NOT_SEEN, np.iinfo(np.int16).max, pictures).min(0)
        changing: np.ndarray = (most != least) & (most != NOT_SEEN) & ~self.loose
        if self.counts.shape == changing.shape:
            changing &= ~self.counts
        return changing

    def round(self) -> int | None:
        """After how many acts all of it comes round again, once it has."""
        so_far = len(self.shown), int(self.loose.sum())
        if self._round[0] != so_far:
            self._round = so_far, self._found_round()
        return self._round[1]

    def _found_round(self) -> int | None:
        last, changing = max(self.shown), self._changing()
        if not changing.any():
            return None
        lines = np.stack([self.shown[moment][changing] if moment in self.shown else np.full(int(changing.sum()), NOT_SEEN) for moment in range(last + 1)])
        for many in range(2, min(LONGEST, last // 2) + 1):
            one, two = lines[:-many], lines[many:]
            both = (one != NOT_SEEN) & (two != NOT_SEEN)
            if both.any() and ((one == two) & both).sum() >= NEARLY_ALL * both.sum():
                self._out_of_it = np.zeros(changing.shape, bool)
                self._out_of_it[changing] = ((one != two) & both).any(0)
                return many
        return None

    def _by_the_clock(self) -> np.ndarray:
        """The squares that change, but for those that have not come round with the rest."""
        changing = self._changing()
        return changing & ~self._out_of_it if self.round() is not None and self._out_of_it.shape == changing.shape else changing

    def at(self, moment: int) -> np.ndarray | None:
        """What shows at an act, as seen then in any try, or a whole number of rounds before or after."""
        many = self.round()
        if many is None:
            return self.shown.get(moment)
        alike = [self.shown[other] for other in range(moment % many, max(self.shown) + 1, many) if other in self.shown]
        found = None
        for picture in alike:
            found = picture if found is None else np.where(found == NOT_SEEN, picture, found)
        return found

    def seen_ahead(self) -> int | None:
        """How many acts from now on another try has shown what comes. None where it comes round, and all of it is known."""
        return max(max(self.shown, default=0) - self.moment, 0) if self.round() is None else None

    def foretold(self, picture: np.ndarray, moment: int) -> set[Place]:
        """The squares that go by the clock and show at that act what it said they would: that is no doing of hers."""
        said = self.at(moment) if self.shown else None
        if said is None or said.shape != picture.shape:
            return set()
        return set(zip(*(axis.tolist() for axis in np.nonzero(self._by_the_clock() & (said == picture))), strict=True))

    def _learn_what_harms(self) -> None:
        lost_on: dict[int, int] = {}
        each: list[set[int]] = []
        never: set[int] = set()
        for moment, hers, lost in self.stood:
            picture = self.at(moment)
            if picture is None:
                continue
            under = {int(picture[place]) for place in hers if 0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1]} - {NOT_SEEN}
            if lost:
                each.append(under)
                for colour in under:
                    lost_on[colour] = lost_on.get(colour, 0) + 1
            else:
                never |= under
        alone = {next(iter(left)) for under in each if len(left := under - never) == 1}
        self.harms = (self.harms - never) | alone | {colour for colour, many in lost_on.items() if many >= LOST_ON and colour not in never}

    def perils(self) -> tuple[tuple[frozenset[Place], ...], int, np.ndarray] | None:
        """From now on, act by act, the squares that must not lie under her, which of those comes after the last, and all the squares
        that go by the clock. None where nothing that does so is known to harm her."""
        if self._perils[0] != self.moment:
            self._perils = self.moment, self._reckoned()
        return self._perils[1]

    def _reckoned(self) -> tuple[tuple[frozenset[Place], ...], int, np.ndarray] | None:
        if not self.shown or not any(lost for _moment, _hers, lost in self.stood) and not self.harms:
            return None
        self._learn_what_harms()
        if not self.harms:
            return None
        changing, many = self._by_the_clock(), self.round()
        harmful = np.isin(np.stack(list(self.shown.values())), list(self.harms)).any(0) & changing
        if not harmful.any():
            return None
        lost_at: dict[int, frozenset[Place]] = {}
        for moment, hers, lost in self.stood:
            if lost:
                lost_at[moment] = lost_at.get(moment, frozenset()) | hers
        frames = []
        for ahead in range(many or LONGEST):
            picture = self.at(self.moment + ahead)
            if picture is None and ahead == 1:
                # What comes next has not been seen. It is hardly another thing than what shows now.
                picture = self.at(self.moment)
            there = frozenset() if picture is None else frozenset(
                zip(*(axis.tolist() for axis in np.nonzero(np.isin(picture, list(self.harms)) & changing)), strict=True))
            frames.append(there | lost_at.get(self.moment + ahead, frozenset()))
        while not many and frames and not frames[-1]:
            frames.pop()
        return (tuple(frames), 0, harmful) if many else ((*frames, frozenset()), len(frames), harmful)
