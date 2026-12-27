"""What lies where in a world that waits, as she runs it on in her head: the floor for one shape, what it lets in there, and what goes along
with what.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from core.agency.how_another_goes import BEATS, Free
from core.agency.how_she_looks_by_then import OneLook
from core.agency.the_rules_of_a_waiting_world import (
    EDGE,
    WAYS,
    Place,
    Rules,
    Shape,
    Standing,
    how_it_looks,
)
from core.agency.what_an_act_swings import Swings
from core.agency.what_opens_it import Taken

if TYPE_CHECKING:
    from core.agency.how_a_waiting_world_goes import World

__all__ = ["THING", "Floor", "Held", "LiesThere", "nothing_worked_out"]

#: In a floor's picture, a square of the thing with this number and its own added together.
THING = 1000
#: What she holds, and how far from her it lies, or nothing.
Held = tuple[Shape, Place] | None


def _lies_at(there: np.ndarray, place: Place) -> bool:
    """Whether it is drawn there. A thing partly covered, or partly off the picture, has squares that are not."""
    return 0 <= place[0] < there.shape[0] and 0 <= place[1] < there.shape[1] and bool(there[place])


@dataclass
class Floor:
    """What stands still, for one shape going about on it. What each place would meet is read once. ``picture`` holds the
    colour of each square, and where a thing stands ``THING`` and the thing's number."""

    picture: np.ndarray
    shape: Shape
    ground: int
    rules: Rules
    kinds: dict[int, Shape] = field(default_factory=dict)
    has: frozenset[int] = frozenset()
    #: How many steps every place is from one that it has been asked of, for what goes about by itself.
    off: dict[tuple[Place, int], dict[Place, int]] = field(default_factory=dict)
    _met: dict[Place, frozenset[int]] = field(default_factory=dict)
    _answers: list[list[int]] | None = None

    @cached_property
    def taken(self) -> Taken:
        """What she has taken once what she is to take by then is taken too."""
        return self.rules.taken_now.and_so(Counter(self.kinds[what] for what in self.has)) if self.has else self.rules.taken_now

    def met(self, at: Place) -> frozenset[int]:
        known = self._met.get(at)
        if known is None:
            rows, columns = self.picture.shape
            known = self._met[at] = frozenset(
                int(self.picture[place]) if 0 <= place[0] < rows and 0 <= place[1] < columns else EDGE for place in self.shape.squares(at))
        return known

    def holds(self, at: Place) -> bool:
        """Whether all of it would lie in the picture there."""
        return 0 <= at[0] <= self.picture.shape[0] - self.shape.tall and 0 <= at[1] <= self.picture.shape[1] - self.shape.wide

    def opens(self, at: Place) -> bool | None:
        """Whether it can stand there: yes, no, or not known."""
        if self._answers is None:
            self._answers = self._everywhere()
        if not (0 <= at[0] < len(self._answers) and 0 <= at[1] < len(self._answers[0])):
            return False
        return (False, None, True)[self._answers[at[0]][at[1]]]

    def lets_in(self, what: int) -> bool | None:
        """Whether it can come into what a square of the picture is: a colour, or a part of a thing."""
        if self.shape in self.rules.others_onto:
            seen = self.rules.others_onto[self.shape].get(self.kinds[what] if what >= THING else what)
            if seen is not None:
                return seen
        if self.shape in self.rules.seen_on and (self.kinds[what].colours if what >= THING else {what}) <= self.rules.seen_on[self.shape]:
            return True
        if what in self.rules.deadly and what != EDGE and (self.shape in self.rules.pushed or self.shape in self.rules.carried):
            # What would be the end of her says nothing of what she pushes.
            return None
        return self.rules.lets_onto(self.kinds[what], self.taken) if what >= THING else self.rules.opens(what, self.ground, self.taken)

    def _everywhere(self) -> list[list[int]]:
        """The answer for every place it could stand at: the worst that any square of it meets there."""
        one = np.zeros(self.picture.shape, np.int8)
        for what in np.unique(self.picture):
            answer, there = self.lets_in(int(what)), self.picture == what
            one[there] = 1 if answer is None else 2 * answer
            if answer is False and what >= THING:
                self._what_she_has_not_come_against(self.kinds[int(what)], there, one)
        rows, columns = one.shape[0] - self.shape.tall + 1, one.shape[1] - self.shape.wide + 1
        if rows < 1 or columns < 1:
            return [[0]]
        return self.shape.least_under(one).tolist()

    def _what_she_has_not_come_against(self, kind: Shape, there: np.ndarray, one: np.ndarray) -> None:
        """What may be two things that lie against each other, a goal beside water, is shut where it has the colours that have kept her
        out. Of the others that is not known. Of two that a line joins, a plate and its gate, the one says nothing of the other."""
        if (parts := kind.at_the_ends_of_lines) and (met := self.rules.came_against_there.get(kind)):
            down, across = np.nonzero(there)
            shut = {place for part in parts if not part.isdisjoint(met) for place in part} | met
            for place in kind.squares((top := int(down.min()), left := int(across.min()))):
                if (place[0] - top, place[1] - left) not in shut and _lies_at(there, place):
                    one[place] = 1
        against = self.rules.came_against.get(kind.colours)
        if not against or against >= kind.colours or kind in self.rules.deadly:
            return
        down, across = np.nonzero(there)
        for place, colour in kind.squares((int(down.min()), int(across.min()))).items():
            if colour not in against and not self.rules.kept_out[colour] and _lies_at(there, place):
                one[place] = 1


def nothing_worked_out() -> dict[str, Any]:
    """What a world is given that is like another but for something in it: nothing the other has worked out holds in it."""
    return {"_alone": None, "_bare": None, "_root": None, "_swung": {}, "_worn": {}, "_look": {}, "_fills": {}, "_floors": {}, "_steps": {}}


@dataclass
class LiesThere:
    """What lies where in one such world, and what of it goes about by itself."""

    rules: Rules
    floor: Floor
    kinds: tuple[Shape, ...]
    #: The squares that are taken by what the stage is lost on, now and after each act to come, and where that begins again.
    perils: tuple[frozenset[Place], ...] = ()
    round_from: int = 0
    #: Whether every place she leaves is closed to her from then on.
    closes_behind: bool = False
    #: Colours that a thing may be pushed into to see what comes of it.
    into: frozenset[int] = frozenset()
    #: The picture without what can be moved, every other square in the colour it has.
    looks: np.ndarray | None = None
    #: From where which key has been seen to take her nowhere, with what it was that she held and how it lay from her, what is
    #: there looking as it did then.
    stopped: frozenset[tuple[Place, str, Held]] = frozenset()
    #: What her acts swing elsewhere, how the pieces look now, and the floor as it would be with them looking otherwise.
    swings: Swings | None = None
    shows: tuple[int, ...] = ()
    redrawn: Callable[[tuple[int, ...]], tuple[Floor, np.ndarray]] | None = None
    #: The places her thing has come to on this stage, by which key, and how each looked as it did.
    came_onto: dict[tuple[Place, str], bytes] = field(default_factory=dict)
    #: The squares that only count her acts: how they look says nothing of whether she can come onto them.
    counts: np.ndarray | None = None
    #: The kinds of thing that go about by themselves as she knows them to.
    movers: tuple[Shape, ...] = ()
    #: What something here opens by, once it is taken.
    opens_by: frozenset[Shape] = frozenset()
    #: Whether the perils are things, that she cannot change places with, or only what shows there.
    are_things: bool = True
    #: Which of her looks the floor is read for.
    look: int = 0
    #: The squares that have shown one thing, then another and then the first again.
    comes_and_goes: np.ndarray | None = None
    #: Where she comes out by coming to a place, where that is somewhere else.
    leads_to: dict[Place, Place] = field(default_factory=dict)
    #: Where a thing would come out as something else than it is to be.
    makes_another: frozenset[Place] = frozenset()
    #: Where a key has taken her from a place, all but her standing as it does now, and where what can be moved lies as it stands so.
    has_gone: dict[tuple[Place, str], Place | None] = field(default_factory=dict)
    lie_now: tuple[Place, ...] = ()
    #: The squares of what is worth more to her later: she steps round it where that takes her little longer.
    spares: frozenset[Place] = frozenset()
    #: By which keys she has not come against each kind that has kept her out, where that is to be an open question.
    not_tried: dict[Shape, frozenset[str]] = field(default_factory=dict)
    #: The keys that the stage has been lost by, all standing as it does now: that is no way of staying where she is.
    ends_it: frozenset[str] = frozenset()
    stands_at: Place | None = None
    #: Whether she keeps from going at what may keep her out where staying would be the end of her, and whether that has come up.
    wary: bool = True
    #: Whether a place that looks just as one did that has let her in is taken to let her in too.
    by_its_look: bool = True
    #: The looks that something there gives her, the one she has first; the places she comes to have one at; and the one this is read for.
    wears: tuple[OneLook, ...] = ()
    puts_on: dict[Place, int] = field(default_factory=dict)
    worn: int = 0
    _worn: dict[int, World] = field(default_factory=dict)
    _was_wary: bool = field(default=False, repr=False)
    _alone: World | None = None
    #: The same with nothing in it that can be moved.
    _bare: World | None = None
    #: The one this is a like of, with something looking otherwise.
    _root: World | None = None
    _swung: dict[tuple[tuple[int, ...], frozenset[int], int], World] = field(default_factory=dict)
    _look: dict[Place, bytes] = field(default_factory=dict)
    #: Whether each movable thing, lying there, has made ground of what it lies in.
    _fills: dict[tuple[int, Place], bool] = field(default_factory=dict)
    _floors: dict[Shape, Floor] = field(default_factory=dict)
    _steps: dict[str, Place | None] = field(default_factory=dict)

    def _floor_of(self, shape: Shape) -> Floor:
        if shape not in self._floors:
            self._floors[shape] = replace(self.floor, shape=shape, _met={}, _answers=None)
        return self._floors[shape]

    def _on(self, at: Place, shape: Shape, things: tuple[Place, ...], but: Iterable[int]) -> list[int]:
        """The movable things a shape standing there would lie over."""
        own: set[Place] | None = None
        found: list[int] = []
        if not things:
            return found
        for number, (where, kind) in enumerate(zip(things, self.kinds, strict=True)):
            if number in but or where[0] >= at[0] + shape.tall or at[0] >= where[0] + kind.tall or where[1] >= at[1] + shape.wide \
                    or at[1] >= where[1] + kind.wide:
                continue
            if self.rules.filled and self._has_filled(number, where):
                continue
            own = own or set(shape.squares(at))
            if own & set(kind.squares(where)):
                found.append(number)
        return found

    def _others_go(self, now: Standing, then: Standing, key: str) -> Standing | None:
        """The same with what goes about by itself a step on; None where that would lose the stage."""
        body = self.floor.shape
        if then.at != now.at and any(kind not in self.rules.deadly and self.rules.lets_onto(kind) is not True and body.meets(then.at, kind, at)
                                     for kind, at in zip(self.movers, now.others, strict=True)):
            then = now._replace(facing=key)
        others: list[Place] = []
        for kind, at in zip(self.movers, now.others, strict=True):
            hunts, floor, seen = kind in self.rules.deadly, self._floor_of(kind), self.rules.ways[kind]
            if hunts and body.meets(then.at, kind, at):
                return None

            beside = [(other, where) for other, where in (*zip(self.movers, others, strict=False), *list(zip(self.movers, now.others, strict=True))[len(others) + 1:])]

            def free(to: Place, kind: Shape = kind, hunts: bool = hunts, floor: Floor = floor, beside: list[tuple[Shape, Place]] = beside) -> bool:
                return floor.opens(to) is not False and (hunts or not body.meets(then.at, kind, to) and not any(kind.meets(to, *one) for one in beside))

            ways = Free(free, floor.off) if hunts else free
            to = at if seen.way is None else seen.way.goes(at, now.at, then.at, self.rules.step(key) or (0, 0), seen.far, ways, now.beat, key)
            if hunts and body.meets(then.at, kind, to):
                return None
            others.append(to)
        in_time = any(way is not None and way.every > 1 for way in (self.rules.ways[kind].way for kind in self.movers))
        return then._replace(others=tuple(others), beat=(now.beat + 1) % BEATS if in_time else now.beat)

    def where_others_are(self, now: Standing) -> set[Place]:
        """The squares that what goes about by itself fills then, as far as she knows how it goes."""
        filled = set(self.perils[now.moment]) if now.moment < len(self.perils) else set()
        return filled.union(*(kind.squares(at) for kind, at in zip(self.movers, now.others, strict=True)))

    def _go_together(self, now: Standing, number: int, step: Place, own: tuple[int, ...], key: str = "") -> list[int] | None:
        """What goes when this one is run against: it alone, or the row it stands in. Nothing does where one of them has no room."""
        row: list[int] = []
        ahead = [number]
        while ahead:
            one = ahead.pop()
            if one in row:
                continue
            kind, to = self.kinds[one], (now.things[one][0] + step[0], now.things[one][1] + step[1])
            if self.stopped and (now.things[one], key, (kind, (0, 0))) in self.stopped:
                return None
            if kind not in self.rules.pushed or to in self.makes_another or (
                    self._floor_of(kind).opens(to) is False and not self.lies_in(one, to, self.rules.filled | self.into) and not self._has_let_her_in(to)):
                return None
            beyond = self._on(to, kind, now.things, (one, *own))
            if beyond and not self.rules.in_a_row:
                return None
            row.append(one)
            ahead += beyond
        return row

    def _sent_on(self, now: Standing, number: int, step: Place, own: tuple[int, ...]) -> tuple[Place, bool]:
        """Where a thing comes to rest that goes on until something stops it, and whether all of its way is known."""
        kind, at, sure = self.kinds[number], now.things[number], True
        floor = self._floor_of(kind)
        for _step in range(max(self.floor.picture.shape)):
            to = at[0] + step[0], at[1] + step[1]
            opens = floor.opens(to)
            if opens is False or self._on(to, kind, now.things, (number, *own)):
                break
            at, sure = to, sure and opens is not None
        return at, sure

    def _opens(self, at: Place, to: Place, key: str) -> bool | None:
        """Whether the key takes her there. Where she has come to that very place by it, with it looking as it does, it does again,
        though something that looks like it has kept her out. A gate lets her through by some keys and not by others."""
        looks = self._looks_at(to)
        if looks is not None and self.came_onto.get((to, key)) == looks:
            return True
        if looks is not None and self.rules.gates and (how := (self.floor.shape, looks, self._looks_at(at))) in self.rules.gates and not self._opens_by_something(to):
            return self.rules.by_way[how].get(key)
        if looks is not None and any(self.came_onto.get((to, other)) == looks for other in WAYS if other != key):
            return True
        opens = self.floor.opens(to)
        if opens is None and self.by_its_look and looks is not None and self.rules.onto.get((self.floor.shape, looks)) and not self._opens_by_something(to):
            # A place that looked just so has let her in, here or in another stage: a gate that something holds open.
            return True
        return None if opens is False and self.not_tried and self._may_open_by(to, key) else opens

    def _may_open_by(self, to: Place, key: str) -> bool:
        """Whether nothing there has kept her out by that key, but only by others."""
        return all(self.floor.lets_in(what) is not False or key in self.not_tried.get(self.floor.kinds.get(what), ()) for what in self.floor.met(to))

    def _has_let_her_in(self, to: Place) -> bool:
        """Whether she has come to that very place with it looking as it does, by whatever key."""
        looks = self._looks_at(to)
        return looks is not None and any(at == to and one == looks for (at, _key), one in self.came_onto.items())

    def _opens_by_something(self, at: Place) -> bool:
        """Whether what stands there lets her in by what she has, and so by no way she comes."""
        return any(self.rules.opening.opened_by(kind) for what in self.floor.met(at) if (kind := self.floor.kinds.get(what)) is not None)

    def _looks_at(self, at: Place) -> bytes | None:
        if self.looks is None:
            return None
        if at not in self._look:
            self._look[at] = how_it_looks(self.looks, self.floor.shape, at, self.counts)
        return self._look[at]

    def _has_filled(self, number: int, at: Place) -> bool:
        """Whether a thing lies in what it makes ground of."""
        if (number, at) not in self._fills:
            self._fills[number, at] = self.lies_in(number, at, self.rules.filled)
        return self._fills[number, at]

    def lies_in(self, number: int, at: Place, colours: set[int] | frozenset[int]) -> bool:
        """Whether the whole of a movable thing, standing there, lies in the colours."""
        if not colours or self.looks is None:
            return False
        rows, columns = self.looks.shape
        return all(0 <= down < rows and 0 <= across < columns and int(self.looks[down, across]) in colours
                   for down, across in self.kinds[number].squares(at))

    def lies_over(self, number: int, at: Place, colours: frozenset[int]) -> bool:
        """Whether any of a movable thing, standing there, lies over the colours."""
        if self.looks is None:
            return False
        rows, columns = self.looks.shape
        return any(0 <= down < rows and 0 <= across < columns and int(self.looks[down, across]) in colours for down, across in self.kinds[number].squares(at))

    def _over_what_is_filled(self, to: Place, things: tuple[Place, ...]) -> bool | None:
        """Whether she can stand there, where things that were pushed in have made ground of what kept her out."""
        filled = [(self.kinds[number], at) for number, at in enumerate(things) if self._has_filled(number, at)]
        if not any(self.floor.shape.meets(to, kind, at) for kind, at in filled):
            return False
        ground = {place for kind, at in filled for place in kind.squares(at)}
        rows, columns = self.floor.picture.shape
        answers = [True if place in ground else self.floor.lets_in(int(self.floor.picture[place]))
                   if 0 <= place[0] < rows and 0 <= place[1] < columns else False for place in self.floor.shape.squares(to)]
        return False if False in answers else None if None in answers else True

    def _used(self, now: Standing, key: str) -> tuple[Standing, bool]:
        if now.held is not None:
            return now._replace(held=None), True
        ahead = self.ahead(now)
        if ahead is not None and self.rules.carried.get(self.kinds[ahead]) == key:
            return now._replace(held=ahead), True
        # It does nothing, and a turn has gone by: a way to wait.
        return now._replace(), True

    def within_reach(self, now: Standing, keys: Iterable[str]) -> dict[Place, int]:
        """Where the one thing that is to be moved could come to at all, and in how many steps, as if she could always get to the
        side of it that she needs. Where it cannot come even so, there is no way to look for."""
        kind, start, steps = self.kinds[0], now.things[0], [step for key in keys if (step := self.rules.step(key))]
        hers, floor = self._goes_about(now.at, steps), self._floor_of(kind)
        alike = (kind.tall, kind.wide) == (self.floor.shape.tall, self.floor.shape.wide)
        carried, sides = kind in self.rules.carried or self.rules.clings[kind] > 0, [(-down, -across) for down, across in steps]
        came, edge = {start: 0}, deque([start])
        while edge:
            at = edge.popleft()
            for step in steps:
                to = at[0] + step[0], at[1] + step[1]
                if to in came or (floor.opens(to) is False and not self.lies_in(0, to, self.rules.filled | self.into) and not self._has_let_her_in(to)):
                    continue
                from_there = sides if carried else [(-step[0], -step[1])]
                if alike and not any((at[0] + side[0], at[1] + side[1]) in hers and (to[0] + side[0], to[1] + side[1]) in hers for side in from_there):
                    continue
                came[to] = came[at] + 1
                edge.append(to)
        return came

    def _goes_about(self, at: Place, steps: list[Place]) -> set[Place]:
        """Everywhere she knows she can walk to, were there nothing in her way that can be moved."""
        been, edge = {at}, [at]
        while edge:
            here = edge.pop()
            for step in steps:
                to = here[0] + step[0], here[1] + step[1]
                if to not in been and self.floor.opens(to):
                    been.add(to)
                    edge.append(to)
                    if (out := self.leads_to.get(to)) is not None and out not in been:
                        been.add(out)
                        edge.append(out)
        return been

    def ahead(self, now: Standing) -> int | None:
        """The movable thing she faces, where one is."""
        step = self.rules.step(now.facing) if now.facing else None
        if step is None:
            return None
        on = self._on((now.at[0] + step[0], now.at[1] + step[1]), self.floor.shape, now.things, ())
        return on[0] if len(on) == 1 else None
