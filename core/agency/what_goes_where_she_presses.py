"""Worlds played by pressing on them, where a thing comes to where she presses.

Some come from anywhere, some from near by, some once they have been taken by a press on them. And some are joined to one that
comes, and go along by a share of its way, as the middle of a rod goes half as far as the end that is pulled. What she presses,
and what then went, tells her which. What she brings about is the same as with keys: a thing brought to a thing like it.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.agency.how_places_follow import Following, in_line
from core.agency.the_rules_of_a_waiting_world import (
    Place,
    Shape,
    the_same_in_other_colours,
    the_same_painted_anew,
)
from core.agency.what_presses_send import SMALLEST, Goer, SeesWhatPressesSend, _far
from core.agency.where_the_feet_go import Foot, feet_to_move
from core.perception.a_picture_that_waits import Patch, colour_groups, patches

__all__ = ["Pressing"]

#: How near a place a thing's middle has to be to have come to it.
THERE = 0.75
#: The most of the picture one place to bring a thing to covers.
A_PLACE = 0.125
#: How many presses in a row may bring a thing no nearer to where she wants it before she lets it be.
NO_NEARER = 2


@dataclass
class Pressing(SeesWhatPressesSend):
    """What she has found out of pressing in one world, and where she means to press next."""

    # where she presses next

    def next(self, picture: np.ndarray, ground: int, counts: np.ndarray) -> tuple[Place, str] | None:
        """The press that brings a thing nearer to a place like it, and why."""
        self._others_like_them(picture, ground)
        filling = self._fill(picture, ground)
        if filling is not None:
            return filling
        together = self._together(picture, ground)
        if together is not None:
            return together
        pairs = [pair for pair in self._pairs(picture, ground, counts) if pair not in self.given_up]
        # What has come to a place it may be for is left there while there is something else to bring to another.
        there = [(goer, to) for goer, to in pairs if _far(goer.middle, to) <= THERE]
        settled, taken = {goer for goer, _to in there}, {to for _goer, to in there}
        pairs = [(goer, to) for goer, to in pairs if goer not in settled and to not in taken] or pairs
        pairs.sort(key=lambda pair: pair != self.going)
        for goer, to in pairs:
            if self.going != (goer, to):
                self.going, self.nearest, self.stuck = (goer, to), float("inf"), 0
                self.way.clear()
            place = self._toward(goer, to, picture)
            if place is not None:
                self.aimed = place
                return place, f"{len(goer.outline)} squares of {sorted(goer.looks[-1].colours)} to {to}"
            self.let_be()
        return None

    def cannot_be_done(self, picture: np.ndarray, ground: int) -> bool:
        """Whether some of what is to be brought together has been lost, and no two alike are left."""
        return bool(self.becoming.lost) and not self.becoming.to_bring_together(picture, ground)

    def _together(self, picture: np.ndarray, ground: int) -> tuple[Place, str] | None:
        """The press that brings two alike nearer to each other, where that has made something of another kind."""
        pairs = [pair for pair in self.becoming.to_bring_together(picture, ground) if not self.fast & {(pair[0], pair[1]), (pair[0], pair[2])}]
        # The one she has begun to move is moved on, until it is there.
        moving = self.going[0].at if self.going is not None else None
        pairs = sorted(((look, two, one) if two == moving else (look, one, two) for look, one, two in pairs), key=lambda pair: pair[1] != moving)
        for look, one, two in pairs:
            goer = next((goer for goer in self.goers if goer.at == one and goer.stands(picture)), None)
            if goer is None or not goer.pulled:
                # Until she knows better, it comes from as far as others have come. That it went along with one says little of it.
                self.goers = [other for other in self.goers if other is not goer]
                goer = Goer([look], one, came_from=self.came_from, stayed_from=self.stayed_from, pulled=True)
                self.goers.append(goer)
            other = Goer([look], two)
            if (goer, two) in self.given_up:
                continue
            if self.going != (goer, two):
                self.going, self.nearest, self.stuck = (goer, two), float("inf"), 0
                self.way.clear()
            place = self._toward(goer, (round(other.middle[0]), round(other.middle[1])), picture)
            if place is not None:
                return place, f"two of {len(look.drawn)} squares of {sorted(look.colours)} to be brought together"
            self.let_be()
        return None

    def _fill(self, picture: np.ndarray, ground: int) -> tuple[Place, str] | None:
        """Where there are several places of the kind one has been put on: one thing to each. Where the stage shows as many
        things in the same order, each place gets the one of the colour shown there. Where a thing comes to rest anywhere, no place is
        for it more than another."""
        pieces, self.filled = patches(picture), False
        # As the stage began: what looks like a place now may be no more than where a thing came from.
        places = sorted({patch.middle for patch in self.first if self.landings[patch.kind]})
        if len(places) < 2 or self.rests_on[ground] or not self.moved_nothing:
            return None
        goers = [goer for goer in self.goers if goer.pulled]
        places = sorted({*places, *(place for place in self.laid if in_line(place, places, self.first, ground))})
        put, shown = self._what_belongs_where(pieces, places, goers, ground)
        there = {place: next((goer for goer in goers if goer.lies_at(place)), None) for place in places}

        def belongs(goer: Goer, place: Place) -> bool:
            return (goer in put) == (place in put.values()) and (put[goer] == place if goer in put else shown.get(place) in goer.looks[-1].colours)

        def right(place: Place) -> bool:
            goer = there[place]
            return goer is not None and (not shown or belongs(goer, place))

        self.filled = all(right(place) for place in places)
        settled = {there[place] for place in places if right(place)}
        # The places that are free come first: what lies in a wrong one is best put where it belongs before anything takes its place.
        for place in sorted((place for place in places if not right(place)), key=lambda place: (there[place] is not None, place)):
            fits = [goer for goer in goers if goer not in settled and goer is not there[place]
                    and (belongs(goer, place) if shown else goer not in there.values())]
            goer = min(fits, key=lambda goer: goer not in there.values(), default=None)
            if goer is None or (goer, place) in self.given_up:
                continue
            if self.going != (goer, place):
                self.going, self.stuck = (goer, place), 0
            self.stuck += 1
            if self.stuck > 2 * NO_NEARER:
                self.let_be()
                continue
            colours = sorted(goer.looks[-1].colours)
            if self.taken is not goer:
                return self._on(goer), f"takes {colours} for the place at {place}"
            return place, f"puts {colours} at {place}"
        return None

    def _what_belongs_where(self, pieces: list[Patch], places: list[Place], goers: list[Goer], ground: int) -> tuple[dict[Goer, Place], dict[Place, int]]:
        """Where each thing that leads into a frame is to be put, and the colour each other place is to have, by what is shown. Of
        several ways it may be meant, the one that most of what lies there already agrees with."""
        follow = Following.of(places, self.first, ground)
        frames = {self.first[frame].colour for frame in follow.held if frame is not None} if len(follow.held) > 1 else set()
        leading = [goer for goer in goers if goer.looks[0].hollow and len(goer.looks[0].colours) == 1 and goer.looks[0].colours <= frames]
        rows = self._rows_shown(pieces, goers, ground)
        best: tuple[int, dict[Goer, Place], dict[Place, int]] = (-1, {}, {})
        lies = {place: goer for place in places for goer in goers if goer.lies_at(place)}
        for put in follow.ways_to_put([next(iter(goer.looks[0].colours)) for goer in leading]):
            orders = {many: follow.order(put, many) or (sorted(places) if not put else []) for many in set(map(len, rows))}
            fits = [dict(pairs) for row in rows if len(row) == len(order := orders[len(row)]) and len(pairs := set(zip(order, row, strict=True))) == len(set(order))]
            shown = max(fits, key=lambda one: len(set(one.values())), default=None)
            if shown and frozenset(shown.items()) not in self.refused:
                put_at = dict(zip(leading, put, strict=True))
                right = sum(put_at[goer] == place if goer in put_at else shown.get(place) in goer.looks[-1].colours for place, goer in lies.items())
                best = max(best, (right, put_at, shown), key=lambda one: one[0])
        self.arranged = frozenset(best[2].items())
        return best[1], best[2]

    def refuse(self) -> bool:
        """Everything lies where it was thought to belong, and nothing came of it. Whether there is another way they may belong."""
        if not self.arranged:
            return False
        self.refused.add(self.arranged)
        return True

    @staticmethod
    def _rows_shown(pieces: list[Patch], goers: list[Goer], ground: int) -> list[list[int]]:
        """The colours of like things in the order they stand, where every one is a colour of a thing that can be put."""
        colours = {colour for goer in goers for colour in goer.looks[-1].colours if colour != ground}
        rows: dict[tuple[Any, ...], list[tuple[Place, int]]] = {}
        for patch in pieces:
            if patch.colour in colours and not any(goer.lies_at(patch.middle) for goer in goers):
                rows.setdefault(patch.shape, []).append(((patch.top, patch.left), patch.colour))
        return [[colour for _at, colour in sorted(row)] for row in rows.values()]

    def _others_like_them(self, picture: np.ndarray, ground: int) -> None:
        """What is made like one that goes may go too, once it is taken."""
        self.goers = [goer for goer in self.goers if not goer.supposed or goer.stands(picture)]
        for goer in [goer for goer in self.goers if (goer.pulled or goer.share < 1) and not goer.supposed]:
            for look, at in (*the_same_in_other_colours(goer.looks[0], picture, ground), *the_same_painted_anew(goer.looks[0], picture, ground), *(self._frames_beside(goer, picture, ground) if self.fresh else ())):
                supposed = Goer([look], at, goer.share, goer.came_from, pulled=goer.pulled, supposed=True, times=goer.times)
                if any(place in supposed.squares and picture[place] == colour for place, colour in self.quiet):
                    self.drawn_only.add(look)
                if not any(other.at == at for other in self.goers) and not self._stands_fast(supposed):
                    self.goers.append(supposed)
        if self.fresh:
            self.fresh, self.laid = False, [(goer.at[0] + (goer.looks[0].tall - 1) // 2, goer.at[1] + (goer.looks[0].wide - 1) // 2)
                                            for goer in self.goers if goer.pulled]
        self.goers = [goer for goer in self.goers if not goer.supposed or goer.looks[0] not in self.drawn_only]

    @staticmethod
    def _frames_beside(goer: Goer, picture: np.ndarray, ground: int) -> list[tuple[Shape, Place]]:
        """What is as large as one that goes, stands in one row with it, and is drawn as a frame round nothing."""
        look = goer.looks[0]
        beside = [patch for patch in patches(picture) if patch.colour != ground and patch.mask.shape == (look.tall, look.wide) and patch.top == goer.at[0]]
        shapes = [Shape.of({(int(down), int(across)): patch.colour for down, across in zip(*patch.places, strict=True)}) for patch in beside]
        return [(shape, at) for shape, at in shapes if shape.hollow]

    def _pairs(self, picture: np.ndarray, ground: int, counts: np.ndarray) -> list[tuple[Goer, Place]]:
        """Every thing that goes with every place it might be for, the likeliest first: what has gone more than once, to a
        place of its own colour and about its size."""
        without = picture.copy()
        for goer in self.goers:
            for place in goer.squares if not goer.supposed else ():
                without[place] = ground

        def places(seen: np.ndarray) -> Iterator[tuple[frozenset[int], int, Place, frozenset[Place]]]:
            for mark, squares in colour_groups(seen):
                down, across = [place[0] for place in squares], [place[1] for place in squares]
                size = max(max(down) - min(down), max(across) - min(across)) + 1
                if mark != ground and size <= A_PLACE ** 0.5 * max(picture.shape) and 2 * sum(bool(counts[place]) for place in squares) <= len(squares):
                    yield (frozenset(int(picture[place]) for place in squares), size, ((min(down) + max(down)) // 2, (min(across) + max(across)) // 2), squares)

        by_colour = list(places(without))
        # What is made like one that goes is more likely another of them than a place for one, or shows her what is wanted.
        made_like = {place for goer in self.goers if goer.supposed for place in goer.squares} | {place for look, at in self.fast for place in look.squares(at)}
        #: Marks of several colours that one thing has too, close together: a ring that is half red, half blue is one place.
        of_several: dict[frozenset[int], list[tuple[frozenset[int], int, Place, frozenset[Place]]]] = {}
        joined = any(goer.share < 1 for goer in self.goers)
        pairs = []
        for goer in self.goers:
            if not goer.pulled and goer.share == 1.0 or self._stands_fast(goer):
                continue
            size, own_squares = max(goer.looks[0].tall, goer.looks[0].wide), goer.squares
            colours = frozenset().union(*(look.colours for look in goer.looks)) - {ground}
            if colours not in of_several:
                of_several[colours] = [place for place in places(np.where(np.isin(without, list(colours)), min(colours), ground)) if len(place[0]) > 1]
            can = [place for place in (*by_colour, *of_several[colours]) if not place[3] & own_squares]
            # A place that has all the colours of it that any place has comes before one that has some of them.
            most = max((len(there & colours) for there, *_rest in can), default=0)
            pairs += [((joined and goer.share == 1.0, goer.times < 2, goer.supposed, not there & self.ended_on.keys(), not there & colours, bool(squares & made_like), most - len(there & colours),
                        abs(wide - size) / size, _far(middle, goer.middle)), goer, middle) for there, wide, middle, squares in can]
        return [(goer, middle) for _worth, goer, middle in sorted(pairs, key=lambda pair: pair[0])]

    def _toward(self, goer: Goer, to: Place, picture: np.ndarray) -> Place | None:
        """Where to press so that the thing comes to the place, or as far on its way as one press brings it."""
        if self.way:
            return self._go_on_with_it()
        left = _far(goer.middle, to)
        learned = sum(self.kept_off.values()), sum(other.stayed_from for other in self.goers if other.stayed_from < float("inf")), sum(
            other.stayed_from < float("inf") for other in self.goers), len(self.carried_off) + len(self.not_there)
        if left >= self.nearest - 0.5 and not self.took and learned == self.learned:
            self.stuck += 1
        self.took, self.learned = False, learned
        self.nearest = min(self.nearest, left)
        if left <= THERE or self.stuck > NO_NEARER:
            return None
        if goer.share < 1:
            return self._by_a_joined_one(goer, to, picture)
        # Where only what is near comes, there is nothing to take hold of first.
        if not self.not_from_everywhere and self.taken is not goer and (self.goes_untaken is not True or self.last not in (None, goer)):
            return self._on(goer)
        off = goer.off(to)
        # A little less far than it did not come from, where it has come from as far before; much less where it has not come yet.
        nearer = goer.stayed_from - 1 if goer.gone else goer.stayed_from / 2
        known = max(goer.came_from, self.came_from)
        if self.not_from_everywhere and goer.stayed_from > known > 0:
            # Known to have an end, and not where: a step further than the furthest yet, until that is too far. One that has not
            # come yet is tried from where others have come for certain, so that it shows whether it goes at all.
            further = known + 1 if min(goer.stayed_from, self.stayed_from) > known + 1 else known
            return self._free(to, goer, picture, within=min(off, further if goer.gone else max(known - 1, 1.0)))
        reach = off if goer.stayed_from > off else min(max(goer.came_from, min(goer.stayed_from / 2, off)), max(nearer, 1.0))
        return self._free(to, goer, picture, within=reach)

    def _by_a_joined_one(self, goer: Goer, to: Place, picture: np.ndarray) -> Place | None:
        """Pull one it is joined to: that one has to go further, by as much as the share is short of the whole."""
        ways: list[tuple[int, bool, int, Goer, Place]] = []
        pullers = [puller for puller in self.goers if puller.pulled and puller not in goer.stays_from]
        colours = goer.looks[-1].colours
        # Those it has gone along with, or else those that are drawn in a colour of its own.
        pullers = [puller for puller in pullers if puller in goer.along_with or any(look.colours & colours for look in puller.looks)] or pullers
        for puller in pullers:
            want = puller.middle[0] + (to[0] - goer.middle[0]) / goer.share, puller.middle[1] + (to[1] - goer.middle[1]) / goer.share
            place = self._free(want, puller, picture)
            if place is not None and _far(place, puller.middle) > 1:
                ways.append((round(_far(place, want)), self.last is not puller, len(ways), puller, place))
        if not ways:
            return None
        _off, _again, _turn, puller, place = min(ways, key=lambda way: way[:3])
        closed = np.isin(picture, list(self.carried_off))
        for own in goer.squares:
            closed[own] = False
        if self.carried_off:
            rests = ~self._no_room(goer, closed)
            for other, barred in self.not_there:
                if other is goer and rests.shape[0] > barred[0] >= 0 <= barred[1] < rests.shape[1]:
                    rests[barred] = False
            feet = [Foot(puller.middle, goer.share, ~self._shut(puller, picture)) for puller in pullers]
            self.way = [(pullers[number], put) for number, put in feet_to_move(goer.middle, to, feet, rests)]
            if self.way:
                return self._go_on_with_it()
        return self._on(puller) if self.last is not puller and self.taken is not puller else place

    def _go_on_with_it(self) -> Place:
        puller, place = self.way[0]
        if self.last is not puller and self.taken is not puller:
            return self._on(puller)
        self.way.pop(0)
        return place

    def _free(self, want: tuple[float, float], goer: Goer, picture: np.ndarray, within: float = float("inf")) -> Place | None:
        """The nearest place to the one wanted where the thing can come to rest."""
        shut = self._shut(goer, picture)
        if within < float("inf"):
            (top, left), look = goer.at, goer.looks[0]
            ys, xs = np.indices(shut.shape)
            down, across = np.maximum(np.maximum(top - ys, ys - top - look.tall + 1), 0), np.maximum(np.maximum(left - xs, xs - left - look.wide + 1), 0)
            shut |= np.hypot(down, across) > max(within, 1.0) + 1e-6
            if self.not_from_everywhere:
                shut = self._by_itself(want, goer, shut)
        ys, xs = np.nonzero(~shut)
        if not len(ys):
            return None
        nearest = int(np.argmin((ys - want[0]) ** 2 + (xs - want[1]) ** 2))
        return int(ys[nearest]), int(xs[nearest])

    def _by_itself(self, want: tuple[float, float], goer: Goer, shut: np.ndarray) -> np.ndarray:
        """As little else as can be comes along: closed too is every place that others would come to, if one that brings it on is left."""
        ys, xs = np.indices(shut.shape)
        with_others = shut | (np.hypot(ys - want[0], xs - want[1]) > _far(goer.middle, want) - 1)
        for other in self.goers:
            if other is not goer and other.pulled and not self._stands_fast(other) and other.off(want) > 0:
                (top, left), look = other.at, other.looks[0]
                down, across = np.maximum(np.maximum(top - ys, ys - top - look.tall + 1), 0), np.maximum(np.maximum(left - xs, xs - left - look.wide + 1), 0)
                with_others |= np.hypot(down, across) <= self.came_from + 1
        return shut if with_others.all() else with_others

    def _shut(self, goer: Goer, picture: np.ndarray) -> np.ndarray:
        """Where the thing cannot come to rest, or would lie on another one that goes: a press on that would take it, and one that
        is covered is lost from sight."""
        closed = np.isin(picture, [colour for colour, many in self.kept_off.items() if not self.rests_on[colour]])
        for other in self.goers:
            for place in other.squares if other is not goer else ():
                if 0 <= place[0] < closed.shape[0] and 0 <= place[1] < closed.shape[1]:
                    closed[place] = True
        for place in goer.squares:
            closed[place] = False
        return self._no_room(goer, closed)

    @staticmethod
    def _no_room(goer: Goer, closed: np.ndarray) -> np.ndarray:
        """The places where the thing's middle cannot be, for some of it would lie on what is closed or past the edge."""
        rows, columns = closed.shape
        shut = np.zeros_like(closed)
        for down, across in goer.outline:
            off = down - (goer.looks[0].tall - 1) // 2, across - (goer.looks[0].wide - 1) // 2
            ys, xs = np.nonzero(closed)
            ys, xs = ys - off[0], xs - off[1]
            inside = (ys >= 0) & (ys < rows) & (xs >= 0) & (xs < columns)
            shut[ys[inside], xs[inside]] = True
        ys, xs = np.indices(shut.shape)
        half = goer.looks[0].tall // 2, goer.looks[0].wide // 2
        past = (ys < half[0]) | (ys >= rows - half[0]) | (xs < half[1]) | (xs >= columns - half[1])
        both: np.ndarray = shut | past
        return shut if both.all() else both

    def by_the_side_of(self, things: list[tuple[Shape, Place]], picture: np.ndarray, ground: int) -> Place | None:
        """Where nothing has gone to a press yet: a press on the ground a thing's own size away from it, on the side with most room."""
        if any(goer.pulled for goer in self.goers):
            return None
        rows, columns = picture.shape
        for kind, at in sorted(things, key=lambda thing: len(thing[0].drawn)):
            if self.beside[kind] or len(kind.drawn) < SMALLEST:
                continue
            self.beside[kind] += 1
            size = max(kind.tall, kind.wide) + 1
            middle = at[0] + (kind.tall - 1) // 2, at[1] + (kind.wide - 1) // 2
            places = [(middle[0] + down * size, middle[1] + across * size) for down, across in ((-1, 1), (-1, -1), (1, 1), (1, -1), (-1, 0), (0, 1), (0, -1), (1, 0))]
            places = [place for place in places if 0 <= place[0] < rows and 0 <= place[1] < columns and picture[place] == ground]
            if places:
                return min(places, key=lambda place: _far(place, (rows / 2, columns / 2)))
        return None

    def _on(self, goer: Goer) -> Place:
        self.took = True
        middle = goer.middle
        return min(goer.squares, key=lambda place: _far(place, middle))
