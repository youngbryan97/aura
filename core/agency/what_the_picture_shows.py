"""Pieces that lie in one part of a picture as others are to lie, or are to be pressed, in another.

A picture that shows how something is to come out says so by likeness: the same colours, once each or as often, in two groups. The
order one group shows may be the order in which the other's pieces are to be pressed, or how they are to lie. Which it is she finds
out: by what a stage ended after, and by what her presses do, two pieces changing places or one going into a gap beside it. How
they come to lie as shown is then worked out in her head, with the fewest presses.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["Shown"]

#: The fewest and the most pieces of a group that shows something.
FEWEST, MOST = 3, 40
#: The most arrangements looked through for the way to the one shown.
MOST_LOOKED_AT = 20000

#: How much of two pieces has to agree for them to be cut alike. A mark on one of them leaves a hole or a spur.
CUT_ALIKE = 0.8

Lying = tuple[int | None, ...]


def _cut_alike(one: np.ndarray, two: np.ndarray) -> bool:
    return one.shape == two.shape and bool((one == two).mean() >= CUT_ALIKE)


def _groups(picture: np.ndarray, ground: int) -> list[list[Patch]]:
    """Pieces cut alike and standing apart by the same steps, in one group each."""
    cut: list[list[Patch]] = []
    for patch in patches(picture):
        if patch.colour != ground:
            alike = next((alike for alike in cut if _cut_alike(alike[0].mask, patch.mask)), None)
            if alike is None:
                cut.append([patch])
            else:
                alike.append(patch)
    found = []
    for alike in cut:
        left = list(alike)
        if len(left) < FEWEST:
            continue
        # Across one gap between them, and no further.
        step = min(abs(one.top - two.top) + abs(one.left - two.left) for number, one in enumerate(alike) for two in alike[:number])
        near = min(3 * max(alike[0].mask.shape), 2 * step)
        while left:
            group, edge = [], [left.pop()]
            while edge:
                one = edge.pop()
                group.append(one)
                beside = [other for other in left if abs(other.top - one.top) + abs(other.left - one.left) <= near]
                left = [other for other in left if other not in beside]
                edge += beside
            if FEWEST <= len(group) <= MOST:
                found.append(sorted(group, key=lambda one: (one.top, one.left)))
    return found


def _laid(places: list[Place]) -> dict[Place, Place]:
    """Each place by its row and column, from the least step between them."""
    grid: list[dict[int, int]] = []
    for side in (0, 1):
        along = sorted({place[side] for place in places})
        step = min((two - one for one, two in zip(along, along[1:], strict=False)), default=1)
        grid.append({one: round((one - along[0]) / step) for one in along})
    return {place: (grid[0][place[0]], grid[1][place[1]]) for place in places}


@dataclass
class Shown:
    """What she knows in one world of what is shown and how it is brought about."""

    #: The places pieces have stood at that change places, how each is cut, and how a trade is made: by two presses, on the one and
    #: on the other, or by one on the piece beside a gap.
    stands: set[Place] = field(default_factory=set)
    cut: np.ndarray | None = None
    by_two: bool | None = None
    furthest: int = 0
    #: The colours of the last pieces pressed, and whether a stage ended after they were pressed as another group shows.
    pressed_last: list[tuple[Place, int]] = field(default_factory=list)
    in_order: bool | None = None
    tried: set[tuple[Any, ...]] = field(default_factory=set)
    #: How the pieces are cut a press on which last did nothing.
    silent: set[tuple[Any, ...]] = field(default_factory=set)

    def begin(self) -> None:
        self.stands.clear()
        self.pressed_last.clear()
        self.tried.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, ground: int) -> None:
        """What a press did to the places pieces stand at."""
        on = next((patch for patch in patches(before) if patch.colour != ground and _holds(patch, at)), None)
        if on is not None:
            self.pressed_last.append(((on.top, on.left), on.colour))
            if np.array_equal(before, after):
                self.silent.add(on.shape)
            else:
                self.silent.discard(on.shape)
        was = {(patch.top, patch.left): patch for patch in patches(before) if patch.colour != ground}
        now = {(patch.top, patch.left): patch for patch in patches(after) if patch.colour != ground}
        other = [place for place in was.keys() | now.keys() if _kind(was.get(place)) != _kind(now.get(place))]
        for one in other:
            for two in other:
                if one < two and _kind(was.get(one)) == _kind(now.get(two)) and _kind(was.get(two)) == _kind(now.get(one)):
                    self._traded(one, two, was, on)

    def _traded(self, one: Place, two: Place, was: dict[Place, Patch], on: Patch | None) -> None:
        pieces = [was[place] for place in (one, two) if place in was]
        here = None if on is None else (on.top, on.left)
        if here not in (one, two) and not (len(pieces) == 1 and len(self.pressed_last) > 0):
            return
        if not all(_cut_alike(pieces[0].mask, piece.mask) for piece in pieces):
            return
        self.cut = pieces[0].mask
        self.by_two = len(pieces) == 2
        self.stands |= {one, two}
        self.furthest = max(self.furthest, abs(one[0] - two[0]) + abs(one[1] - two[1]))

    def ended(self, picture: np.ndarray, ground: int) -> None:
        """A stage ended: whether the presses before it went through a group as another group shows."""
        for shown, pieces in self._alike(picture, ground):
            order = [piece.colour for piece in shown]
            last = [colour for place, colour in self.pressed_last[-len(order):] if place in {(piece.top, piece.left) for piece in pieces}]
            if last == order:
                self.in_order = True
                return
        if self.pressed_last and self.in_order is None and self.by_two is not None:
            self.in_order = False

    @staticmethod
    def _alike(picture: np.ndarray, ground: int) -> Iterator[tuple[list[Patch], list[Patch]]]:
        """Two groups of the same colours, the one of smaller pieces, or the one above, taken for what is shown."""
        groups = sorted(_groups(picture, ground), key=lambda group: (group[0].size, group[0].top, group[0].left))
        for number, shown in enumerate(groups):
            for pieces in groups[number + 1:]:
                if Counter(piece.colour for piece in shown) == Counter(piece.colour for piece in pieces) and len({piece.colour for piece in shown}) > 1:
                    yield shown, pieces

    def next(self, picture: np.ndarray, ground: int, taken: Patch | None) -> tuple[list[Place], str] | None:
        """Where to press, one after another, and why. ``taken`` is a piece that is taken hold of already."""
        for shown, pieces in self._alike(picture, ground):
            for one, two in ((shown, pieces), (pieces, shown)):
                if two[0].shape in self.silent and self.in_order is None and self.by_two is None:
                    continue
                if self.by_two is not None and self.in_order is not True:
                    way = self._to_lie_as(one, two, picture, ground)
                    if way and self.by_two and taken is not None:
                        # The first trade is with that one, where it has to go anywhere; or else it is let go of first.
                        held = next((number for number, at in enumerate(way) if _holds(taken, at)), None)
                        first = None if held is None else held // 2
                        if held is not None and first is not None and not {*way[2 * first:2 * first + 2]} & {at for number, at in enumerate(way[:2 * first])}:
                            way = [way[held ^ 1], *way[:2 * first], *way[2 * first + 2:]]
                        else:
                            way = [taken.middle, *way]
                    if way:
                        return way, f"{len(two)} pieces to lie as {len(one)} others do"
                    continue
                if self.in_order is not False and len({piece.colour for piece in one}) == len(one):
                    where = {piece.colour: piece.middle for piece in two}
                    order = tuple(where[piece.colour] for piece in one)
                    if order not in self.tried:
                        self.tried.add(order)
                        return list(order), f"{len(two)} pieces pressed in the order others stand in"
        return None

    def _to_lie_as(self, shown: list[Patch], pieces: list[Patch], picture: np.ndarray, ground: int) -> list[Place] | None:
        """The fewest presses that bring the pieces to lie as the others do."""
        if self.cut is None or not _cut_alike(pieces[0].mask, self.cut):
            return None
        here = {(piece.top, piece.left): piece.colour for piece in pieces}
        gaps = {place for place in self.stands if place not in here and picture[place] == ground} if not self.by_two else set()
        places = sorted(here.keys() | gaps)
        if not self.by_two and not gaps:
            gaps = self._gaps(here, picture, ground)
            places = sorted(here.keys() | gaps)
        grid = _laid(places)
        wanted = _laid([(piece.top, piece.left) for piece in shown])
        start: Lying = tuple(here.get(place) for place in places)
        ends = set()
        for down in range(-MOST, MOST):
            for across in range(-MOST, MOST) if any(at[0] + down in {one[0] for one in grid.values()} for at in wanted.values()) else ():
                to = {(at[0] + down, at[1] + across): piece.colour for piece in shown for at in (wanted[piece.top, piece.left],)}
                if to.keys() <= set(grid.values()):
                    ends.add(tuple(to.get(grid[place]) for place in places))
        if not ends or start in ends:
            return None
        # Two pieces are taken to change places however far apart, until she has tried that and it did not come out so.
        near = not self.by_two or ("far", start) in self.tried
        self.tried.add(("far", start))
        trades = [(one, two) for one in range(len(places)) for two in range(len(places)) if one != two and
                  (not near or abs(places[one][0] - places[two][0]) + abs(places[one][1] - places[two][1]) <= self.furthest)]
        middle = {(piece.top, piece.left): (piece.middle[0] - piece.top, piece.middle[1] - piece.left) for piece in pieces}
        inside = next(iter(middle.values()))
        way = self._fewest(start, ends, trades)
        if way is None:
            return None
        presses = []
        for one, two in way:
            for number in (one, two) if self.by_two else (one,):
                presses.append((places[number][0] + inside[0], places[number][1] + inside[1]))
        return presses

    @staticmethod
    def _gaps(here: dict[Place, int], picture: np.ndarray, ground: int) -> set[Place]:
        """Bare places in the rows and columns the pieces stand in."""
        return {(down, across) for down in {place[0] for place in here} for across in {place[1] for place in here}
                if (down, across) not in here and picture[down, across] == ground}

    def _fewest(self, start: Lying, ends: set[Lying], trades: list[tuple[int, int]]) -> list[tuple[int, int]] | None:
        # A piece is at least so many trades from the nearest place one of its colour is wanted at, and a trade moves two at most.
        steps = _trades_apart(len(start), trades)
        off = [{colour: min(steps[place][to] for to, wanted in enumerate(end) if wanted == colour) for colour in {*end} - {None}} for end in ends for place in range(len(start))]
        each = [off[number * len(start):(number + 1) * len(start)] for number in range(len(ends))]

        def wrong(now: Lying) -> float:
            return min(sum(from_here[colour] for from_here, colour in zip(end, now, strict=True) if colour is not None) for end in each) / (2 if self.by_two else 1)

        came: dict[Lying, tuple[Lying | None, tuple[int, int]]] = {start: (None, (0, 0))}
        gone = {start: 0}
        ahead = [(wrong(start), 0, 0, start)]
        looked = 0
        while ahead and looked < MOST_LOOKED_AT:
            _far, _turn, far, now = heappop(ahead)
            if now in ends:
                way = []
                before, trade = came[now]
                while before is not None:
                    way.append(trade)
                    before, trade = came[before]
                return way[::-1]
            for one, two in trades:
                if now[one] is None or (now[two] is not None) != self.by_two or (self.by_two and one > two):
                    continue
                then = list(now)
                then[one], then[two] = then[two], then[one]
                after = tuple(then)
                if gone.get(after, far + 2) > far + 1:
                    gone[after], came[after] = far + 1, (now, (one, two))
                    looked += 1
                    heappush(ahead, (far + 1 + wrong(after), looked, far + 1, after))
        return None


def _trades_apart(many: int, trades: list[tuple[int, int]]) -> np.ndarray:
    """How many trades at least it takes to come from each place to each other."""
    apart = np.full((many, many), np.inf)
    np.fill_diagonal(apart, 0)
    for one, two in trades:
        apart[one, two] = apart[two, one] = 1
    for by in range(many):
        apart = np.minimum(apart, apart[:, by:by + 1] + apart[by:by + 1])
    return apart


def _holds(patch: Patch, at: Place) -> bool:
    down, across = at[0] - patch.top, at[1] - patch.left
    return 0 <= down < patch.mask.shape[0] and 0 <= across < patch.mask.shape[1] and bool(patch.mask[down, across])


def _kind(patch: Patch | None) -> tuple[Any, ...] | None:
    return None if patch is None else patch.kind
