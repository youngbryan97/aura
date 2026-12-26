"""Places that look otherwise each time she comes onto them, and the walk after which all of them are alike.

A tile may light up as she steps on it and go out as she steps on it again, or lose one of its marks each time, and what lies beside it
may turn with it. What each look of a place becomes is learned by where it lies from the place she comes onto. From then on every walk can
be thought through before it is taken: the fewest keys after which all such places look the same (A*, Hart, Nilsson and Raphael, 1968).

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush

import numpy as np

__all__ = ["TurnsAsSheComes"]

#: How many standings are looked at for one walk.
MOST_STANDINGS = 120_000

Place = tuple[int, int]


@dataclass
class TurnsAsSheComes:
    """What she knows of what her coming makes of the places of one world."""

    #: What each look has become, by how many places down and across it lay from the one she came onto.
    became: dict[tuple[Place, bytes], Counter[bytes]] = field(default_factory=dict)
    #: How the place she is on looked before she came.
    was_here: bytes | None = None
    #: How all of them looked as a stage ended, and what they have all been on this one without its ending.
    ended_as: Counter[bytes] = field(default_factory=Counter)
    been_all: set[bytes] = field(default_factory=set)
    #: How they are all to look by the walk she is on.
    going_for: bytes | None = None

    def ended(self) -> None:
        """The stage ended on the walk she was on."""
        if self.going_for is not None:
            self.ended_as[self.going_for] += 1

    def begin(self) -> None:
        self.been_all.clear()
        self.was_here = self.going_for = None

    @staticmethod
    def _look(picture: np.ndarray, at: Place, size: Place) -> bytes | None:
        """How the place in the middle of which she would stand there looks."""
        down, across = at
        if down < 0 or across < 0 or down + size[0] > picture.shape[0] or across + size[1] > picture.shape[1]:
            return None
        return picture[down:down + size[0], across:across + size[1]].tobytes()

    def came(self, was: Place, now: Place, size: Place, before: np.ndarray, after: np.ndarray, about: set[Place]) -> None:
        """She has come from one place to another. Places are given by their own first squares. ``about`` is every square on which something
        lay that can go, before it or after: how those look says nothing of the place."""
        def lay_bare(at: Place) -> bool:
            return not about or not any((at[0] + down, at[1] + across) in about for down in range(size[0]) for across in range(size[1]))

        for down in (-1, 0, 1):
            for across in (-1, 0, 1):
                at = now[0] + down * size[0], now[1] + across * size[1]
                if at in (was, now) or not lay_bare(at) or (look := self._look(before, at, size)) is None or (then := self._look(after, at, size)) is None:
                    continue
                self.became.setdefault(((down, across), look), Counter())[then] += 1
        left = self._look(after, was, size)
        if self.was_here is not None and left is not None and lay_bare(was):
            self.became.setdefault(((0, 0), self.was_here), Counter())[left] += 1
        self.was_here = self._look(before, now, size) if lay_bare(now) else None

    def _turns(self) -> dict[Place, dict[bytes, bytes]]:
        """What becomes of each look, by where it lies from her, for the places from her at which something is changed. Where one look has
        become now this and now that, it is not her coming that makes the difference."""
        turns: dict[Place, dict[bytes, bytes]] = {}
        for (away, look), then in self.became.items():
            turns.setdefault(away, {})[look] = next(iter(then)) if len(then) == 1 else look
        often = {away: sum(many for (at, look), then in self.became.items() if at == away for one, many in then.items() if one != look) for away in turns}
        # What has turned but once beside her may have done so of itself.
        return {away: become for away, become in turns.items() if often[away] > 1}

    @property
    def turns_something(self) -> bool:
        return bool(self._turns())

    def way(self, start: Place, beside: Mapping[Place, Mapping[str, Place]], size: Place, picture: np.ndarray) -> tuple[list[tuple[str, Place]], bytes] | None:
        """The fewest keys after which all the places that turn look alike, each with where she is after it, and how they look then."""
        turns = self._turns()
        own = turns.get((0, 0), {})
        looks = sorted({look for look, then in own.items() if look != then} | {then for look, then in own.items() if look != then})
        if len(looks) < 2 or self.was_here is None or start not in beside:
            return None
        number, places = {look: one for one, look in enumerate(looks)}, sorted(beside)
        here = own.get(self.was_here)
        lies = tuple(number.get(look or b"", -1) for look in (here if at == start else self._look(picture, at, size) for at in places))
        which = {at: one for one, at in enumerate(places)}
        become = {away: {number[look]: number[then] for look, then in one.items() if look in number and then in number} for away, one in turns.items()}
        # Turning a look that has not been seen to turn is no plan.
        changes = {(at, away): which[to] for at in places for away in become if (to := (at[0] + away[0] * size[0], at[1] + away[1] * size[1])) in which}
        self.been_all |= {look for one, look in enumerate(looks) if all(lie in (one, -1) for lie in lies)}
        likeliest = [number[look] for look, _often in self.ended_as.most_common() if look in number]
        ends = likeliest[:1] or [one for one, look in enumerate(looks) if look not in self.been_all]
        best: tuple[list[tuple[str, Place]], bytes] | None = None
        for end in ends:
            found = self._fewest(start, lies, end, beside, become, changes, len(best[0]) if best else None)
            if found is not None:
                best = found, looks[end]
        self.going_for = best[1] if best else None
        return best

    @staticmethod
    def _fewest(start: Place, lies: tuple[int, ...], end: int, beside: Mapping[Place, Mapping[str, Place]], become: Mapping[Place, Mapping[int, int]],
                changes: Mapping[tuple[Place, Place], int], under: int | None) -> list[tuple[str, Place]] | None:
        def still(all_lie: tuple[int, ...]) -> float:
            return sum(one not in (end, -1) for one in all_lie) / len(become)

        begun = start, lies
        came: dict[tuple[Place, tuple[int, ...]], tuple[tuple[Place, tuple[int, ...]], str] | None] = {begun: None}
        gone, ahead, turn = {begun: 0}, [(still(lies), 0, begun)], 0
        while ahead and len(came) < MOST_STANDINGS:
            far, _turn, now = heappop(ahead)
            if under is not None and far >= under:
                return None
            at, lie = now
            if all(one in (end, -1) for one in lie):
                way: list[tuple[str, Place]] = []
                while (before := came[now]) is not None:
                    way.append((before[1], now[0]))
                    now = before[0]
                return way[::-1] or None
            for key, to in beside.get(at, {}).items():
                then, known = list(lie), to in beside
                for away, turned in become.items():
                    if (one := changes.get((to, away))) is not None and lie[one] >= 0:
                        known = known and lie[one] in turned
                        then[one] = turned.get(lie[one], lie[one])
                after = to, tuple(then)
                if known and gone[now] + 1 < gone.get(after, gone[now] + 2):
                    gone[after], came[after], turn = gone[now] + 1, (now, key), turn + 1
                    heappush(ahead, (gone[after] + still(after[1]), turn, after))
        return None
