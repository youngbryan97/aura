"""The rules of a world that waits, as she has found them, and the world run on in her head by them.

A key takes a thing of hers a set step. What stands in the way keeps it out, lets it in, is pushed along or is carried. A key
that moves nothing may take hold of what she faces. Each of these is found by doing it once, kept by the colours met, and from
then on it is foreseen (``Rules.after``). A way to an end is then searched for in her head, where a try costs nothing, and is
taken in the world, where every act is counted.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property
from heapq import heappop, heappush
from math import inf

import numpy as np

from core.agency.how_another_goes import BEATS, Free
from core.agency.the_rules_of_a_waiting_world import (
    EDGE,
    WAYS,
    Place,
    Rules,
    Shape,
    Standing,
    how_it_looks,
)
from core.agency.what_an_act_swings import INTO, LAID, LIFTED, OFF, ONTO, Swings
from core.agency.what_opens_it import Taken

__all__ = ["THING", "Floor", "World", "LiesThere"]

#: In a floor's picture, a square of the thing with this number and its own added together.
THING = 1000
#: The most standings looked through for one way.
MOST_LOOKED_AT = 30000
#: What she holds, and how far from her it lies, or nothing.
Held = tuple[Shape, Place] | None
#: So many places to be at are room enough to keep clear of what comes.
ROOM_ENOUGH = 12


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
        worst = np.full((rows, columns), 2, np.int8)
        for (down, across), _colour in self.shape.drawn:
            np.minimum(worst, one[down:down + rows, across:across + columns], out=worst)
        return [[int(one) for one in row] for row in worst.tolist()]

    def _what_she_has_not_come_against(self, kind: Shape, there: np.ndarray, one: np.ndarray) -> None:
        """What may be two things that lie against each other, a goal beside water, is shut where it has the colours that have kept her
        out. Of the others that is not known."""
        against = self.rules.came_against.get(kind.colours)
        if not against or against >= kind.colours or kind in self.rules.deadly:
            return
        down, across = np.nonzero(there)
        for place, colour in kind.squares((int(down.min()), int(across.min()))).items():
            if colour not in against and not self.rules.kept_out[colour] and there[place]:
                one[place] = 1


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
    #: Where a thing would come out as something else than it is to be.
    makes_another: frozenset[Place] = frozenset()
    _alone: World | None = None
    #: The one this is a like of, with something looking otherwise.
    _root: World | None = None
    _swung: dict[tuple[tuple[int, ...], frozenset[int], int], World] = field(default_factory=dict)
    _look: dict[Place, bytes] = field(default_factory=dict)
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

    def _go_together(self, now: Standing, number: int, step: Place, own: tuple[int, ...]) -> list[int] | None:
        """What goes when this one is run against: it alone, or the row it stands in. Nothing does where one of them has no room."""
        row: list[int] = []
        ahead = [number]
        while ahead:
            one = ahead.pop()
            if one in row:
                continue
            kind, to = self.kinds[one], (now.things[one][0] + step[0], now.things[one][1] + step[1])
            if kind not in self.rules.pushed or to in self.makes_another or (self._floor_of(kind).opens(to) is False and not self.lies_in(one, to, self.rules.filled | self.into)):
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
        return self.floor.opens(to)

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
        return self.lies_in(number, at, self.rules.filled)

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
        ground = {place for number, at in enumerate(things) if self._has_filled(number, at) for place in self.kinds[number].squares(at)}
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
        return now, True

    def within_reach(self, now: Standing, keys: Iterable[str]) -> dict[Place, int]:
        """Where the one thing that is to be moved could come to at all, and in how many steps, as if she could always get to the
        side of it that she needs. Where it cannot come even so, there is no way to look for."""
        kind, start, steps = self.kinds[0], now.things[0], [step for key in keys if (step := self.rules.step(key))]
        hers, floor = self._goes_about(now.at, steps), self._floor_of(kind)
        alike = (kind.tall, kind.wide) == (self.floor.shape.tall, self.floor.shape.wide)
        carried, sides = kind in self.rules.carried, [(-down, -across) for down, across in steps]
        came, edge = {start: 0}, deque([start])
        while edge:
            at = edge.popleft()
            for step in steps:
                to = at[0] + step[0], at[1] + step[1]
                if to in came or (floor.opens(to) is False and not self.lies_in(0, to, self.rules.filled | self.into)):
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
        return been

    def ahead(self, now: Standing) -> int | None:
        """The movable thing she faces, where one is."""
        step = self.rules.step(now.facing) if now.facing else None
        if step is None:
            return None
        on = self._on((now.at[0] + step[0], now.at[1] + step[1]), self.floor.shape, now.things, ())
        return on[0] if len(on) == 1 else None


@dataclass
class World(LiesThere):
    """One stage of it, in her head: the still things, her thing, and the things that can be moved."""

    def after(self, now: Standing, key: str) -> tuple[Standing, bool]:
        """How things stand once the key is pressed, as far as she knows, and whether she knows it. An act that would lose the
        stage to what goes about by itself is one she does not reckon with: it comes back as no act."""
        world = self if (now.shows, now.has, now.look) == (self.shows, self.floor.has, self.look) else self._with(now.shows, now.has, now.look)
        then, sure = world._after(now, key)
        if self.opens_by:
            then = then._replace(has=now.has | (self._takes(then.at) if then.at != now.at else frozenset()))
        if now.shows:
            then = self._swings(now, then, key)
        if self.movers:
            going = world._others_go(now, then, key)
            if going is None:
                return now, True
            then = going
        if not self.perils:
            return then, sure
        moment = now.moment + 1 if now.moment + 1 < len(self.perils) else self.round_from
        was, own = self.hers(now).keys(), self.hers(then).keys()
        there, here = self.perils[moment], self.perils[now.moment]
        if not there.isdisjoint(own) or (self.are_things and not here.isdisjoint(own) and (self.rules.met_where_it_was or not there.isdisjoint(was))):
            return now, True
        return then._replace(moment=moment), sure

    def _takes(self, at: Place) -> frozenset[int]:
        """What she takes by coming there, of what something opens by."""
        return frozenset(what for what in self.floor.met(at) if self.floor.kinds.get(what) in self.opens_by)

    def hers(self, now: Standing) -> dict[Place, int]:
        """The squares she is on."""
        return (self.floor.shape if now.look == self.look else self.rules.by_look.looks[now.look]).squares(now.at)

    def _with(self, shows: tuple[int, ...], has: frozenset[int], look: int) -> World:
        """The same with what her acts have swung elsewhere looking so, with what she has taken, and with her looking so. Where a key was
        stopped may be open then."""
        if self._root is not None:
            return self._root._with(shows, has, look)
        if (shows, has, look) == (self.shows, self.floor.has, self.look):
            return self
        if look != self.look:
            if (shows, has, look) not in self._swung:
                one = self._with(shows, has, self.look)
                self._swung[shows, has, look] = replace(one, floor=replace(one.floor, shape=self.rules.by_look.looks[look], _met={}, _answers=None), look=look,
                                                        stopped=frozenset(), _root=self, _swung={}, _look={}, _floors={}, _steps={})
            return self._swung[shows, has, look]
        if (shows, has, look) not in self._swung:
            floor, looks = (self.floor, self.looks) if shows == self.shows or self.redrawn is None else self.redrawn(shows)
            floor = replace(floor, has=has, _met={}, _answers=None)
            others = {place for number, look in enumerate(shows) if look != self.shows[number]
                      for place in (self.swings.pieces[number] if self.swings is not None else ())}
            others |= {place for what, kind in floor.kinds.items() if has != self.floor.has and self.rules.lets_onto(kind, floor.taken) is not False
                       for place in zip(*np.nonzero(floor.picture == what), strict=True)}
            stopped = frozenset(one for one in self.stopped if (step := self.rules.step(one[1])) is None
                                or others.isdisjoint(self.floor.shape.squares((one[0][0] + step[0], one[0][1] + step[1]))))
            self._swung[shows, has, look] = replace(self, floor=floor, looks=looks, stopped=stopped, shows=shows,
                                                    _root=self, _swung={}, _look={}, _floors={}, _steps={})
        return self._swung[shows, has, look]

    def _swings(self, now: Standing, then: Standing, key: str) -> Standing:
        """What the act swings elsewhere: a key at what she faces, or her coming onto a place, leaving it or running against it."""
        shows, step = now.shows, self.rules.step(key)
        if self.swings is None:
            return then
        if step is None:
            if now.facing and (step := self.rules.step(now.facing)):
                shows = self.swings.after(shows, (key, (now.at[0] + step[0], now.at[1] + step[1])))
        elif then.at == now.at:
            shows = self.swings.after(shows, (INTO, (now.at[0] + step[0], now.at[1] + step[1])))
        else:
            went = [(self.floor.shape.in_the_middle_of(kind, was), self.floor.shape.in_the_middle_of(kind, to))
                    for kind, was, to in zip(self.kinds, now.things, then.things, strict=True) if was != to]
            for done in [(OFF, now.at), *((LIFTED, was) for was, _to in went), (ONTO, then.at), *((LAID, to) for _was, to in went)]:
                shows = self.swings.after(shows, done)
        return then if shows == now.shows else then._replace(shows=shows)

    def _as_she_looks(self, now: Standing, key: str) -> tuple[Standing, bool]:
        """A key where it hangs on her look what comes of it."""
        known = self.rules.by_look.comes_to(now.look, key)
        if known is None:
            return now, True
        (down, across), look = known
        to = now.at[0] + down, now.at[1] + across
        if (to, look) == (now.at, now.look) or (now.at, key, self._held(now)) in self.stopped:
            return now, True
        turned = self if look == self.look else self._with(self.shows, self.floor.has, look)
        if turned.floor.opens(to) is False:
            return now, True
        then, sure = turned._stepped(now, key, (down, across))
        return (now, True) if then.at != to else (then._replace(look=look), sure)

    def _after(self, now: Standing, key: str) -> tuple[Standing, bool]:
        if self.rules.by_look.holds:
            return self._as_she_looks(now, key)
        step = self._steps[key] if key in self._steps else self._steps.setdefault(key, self.rules.step(key))
        if step is None:
            return self._used(now, key)
        if self.rules.bears.way is not None:
            return self._borne(now, key, step)
        if self.rules.slides:
            return self._slid(now, key, step)
        return self._stepped(now, key, step)

    def _borne(self, now: Standing, key: str, step: Place) -> tuple[Standing, bool]:
        """A key and what bears her after it. Where that would bring her into what the stage is lost on it comes back as no act."""
        way, then, sure, lost = self.rules.bears.way, now._replace(facing=key), True, False
        if way is None:
            return self._stepped(now, key, step)

        def free(to: Place) -> bool:
            nonlocal sure, lost
            opens = self.floor.opens(to)
            lost |= opens is False and any(self.floor.kinds.get(what, what) in self.rules.deadly for what in self.floor.met(to))
            sure &= opens is not None
            return opens is not False and not self._on(to, self.floor.shape, then.things, ())

        if way.against(step) or step == (0, 0):
            then = then._replace(at=way.sent(now.at, step, free))
        else:
            then, sure = self._stepped(now, key, step)
        then = then._replace(at=way.borne(now.at, then.at, step, free))
        return (now, True) if lost else (then, sure)

    def _stepped(self, now: Standing, key: str, step: Place) -> tuple[Standing, bool]:
        turned = now._replace(facing=key)
        if self.stopped and (now.at, key, self._held(now)) in self.stopped:
            return turned, True
        to = now.at[0] + step[0], now.at[1] + step[1]
        opens = self._opens(now.at, to, key)
        if opens is False and now.things and self.rules.filled:
            opens = self._over_what_is_filled(to, now.things)
        if opens is False:
            return turned, True
        trail = now.trail
        if self.closes_behind or isinstance(trail, tuple):
            # The end of a tail has gone from where it is by the time she is there.
            shut = trail[1:] if isinstance(trail, tuple) else trail
            if any(abs(to[0] - down) < self.floor.shape.tall and abs(to[1] - across) < self.floor.shape.wide for down, across in shut):
                return turned, True
            trail = (*trail[1:], now.at) if isinstance(trail, tuple) else trail | {now.at}
        if not now.things:
            return Standing(to, key, now.held, (), now.moment, trail, now.shows, now.others), opens is True
        things, sure = list(now.things), opens is True
        own = () if now.held is None else (now.held,)
        if now.held is not None:
            carried = things[now.held][0] + step[0], things[now.held][1] + step[1]
            kind = self.kinds[now.held]
            if self._floor_of(kind).opens(carried) is False or self._on(carried, kind, now.things, own):
                return turned, True
            things[now.held] = carried
        for number in self._on(to, self.floor.shape, now.things, own):
            kind = self.kinds[number]
            if kind not in self.rules.pushed:
                if kind in self.rules.entered and kind not in self.rules.solid:
                    # What she takes up from under her she walks onto.
                    continue
                return turned, True
            if kind in self.rules.sent:
                things[number], knows = self._sent_on(now, number, step, own)
                if things[number] == now.things[number]:
                    return turned, True
                sure &= knows
                if not self.rules.sent[kind]:
                    return turned._replace(things=tuple(things)), sure
                continue
            row = self._go_together(now, number, step, own)
            if row is None:
                return turned, True
            for one in row:
                things[one] = now.things[one][0] + step[0], now.things[one][1] + step[1]
        return Standing(to, key, now.held, tuple(things), now.moment, trail, now.shows, now.others), sure

    def _slid(self, now: Standing, key: str, step: Place) -> tuple[Standing, bool]:
        """Where she comes to rest, going on over what carries her on until something stops her or it is left behind."""
        slick, then = self.rules.slick, now
        for _step in range(max(self.floor.picture.shape)):
            on, sure = self._stepped(then, key, step)
            if on.at == then.at or not sure:
                return on, sure
            then = on
            met = {int(self.floor.picture[place]) for place in self.floor.shape.squares(then.at)}
            # What lies all over the floor there carries her on or does not, as far as its colours tell.
            under = {what for what in met if what < THING} or {colour for what in met for colour in self.floor.kinds[what].colours}
            if not under <= slick:
                break
        return then, True

    def _held(self, now: Standing) -> Held:
        if now.held is None:
            return None
        lies = now.things[now.held]
        return self.kinds[now.held], (lies[0] - now.at[0], lies[1] - now.at[1])

    def _without_others(self) -> World:
        """The same with nothing in it that goes about by itself."""
        if self._alone is None:
            self._alone = replace(self, movers=(), perils=(), _alone=None, _root=None, _swung={}, _look={}, _floors={}, _steps={})
        return self._alone

    def _as_it_goes(self, start: Standing, way: list[tuple[str, Standing]]) -> list[tuple[str, Standing]] | None:
        """How things stand along a way found without what goes about by itself, or nothing where that is in the way."""
        now = start
        found: list[tuple[str, Standing]] = []
        for key, meant in way:
            now, sure = self.after(now, key)
            if now.at != meant.at or now.things != meant.things or not (sure or len(found) == len(way) - 1):
                return None
            found.append((key, now))
        return found

    def way_there(self, start: Standing, keys: Iterable[str], there: Callable[[Standing, Standing, str, bool], bool]) -> list[tuple[str, Standing]] | None:
        """The same where she only wants to come somewhere: past what she could shove, if there is a way past it. What is shoved on the
        way to something else may lie where it can never be brought out again."""
        keys = tuple(keys)
        return (self.way(start, keys, there, stays=True) if start.things else None) or self.way(start, keys, there)

    @staticmethod
    def _has_shoved(now: Standing, then: Standing) -> bool:
        return then.things != now.things and any(was != is_at for number, (was, is_at) in enumerate(zip(now.things, then.things, strict=True)) if number != now.held)

    def _there_is_no_way_on(self, start: Standing, keys: tuple[str, ...]) -> bool:
        """Whether she would be lost within the acts she can foresee, whatever she did from there."""
        if not self.perils:
            return False
        alive = {start}
        for _act in range(len(self.perils) - 1 - start.moment):
            alive = {then for now in alive for key in keys if (then := self.after(now, key)[0]) is not now}
            if not alive or len(alive) > ROOM_ENOUGH:
                break
        return not alive

    def way(self, start: Standing, keys: Iterable[str], there: Callable[[Standing, Standing, str, bool], bool],
            most: int = MOST_LOOKED_AT, left: Callable[[Standing], float] | None = None, leads: bool = False,
            stays: bool = False) -> list[tuple[str, Standing]] | None:
        """The fewest keys after which ``there`` holds, of the standing before, the one after, the key and whether she knows what
        it does, each with how things should stand after it. She plans through nothing she does not know. ``left`` says how many
        keys there are still to go at the least: with it, what lies nearer is looked at first (A*, Hart, Nilsson and Raphael, 1968).
        Where something goes about by itself, and what is wanted is not to lead it, it is first left out: what cannot be come to even
        so cannot be come to, and a way that keeps clear of it as it is needs no other looked for."""
        keys = tuple(keys)
        if (self.movers or self.perils) and not leads:
            alone = self._without_others().way(start._replace(others=(), beat=0, moment=0), keys, there, most, left, stays=stays)
            if alone is None:
                return None
            if (clear := self._as_it_goes(start, alone)) is not None and not self._there_is_no_way_on(clear[-1][1], keys):
                return clear
        if left is not None and left(start) == inf:
            return None
        came: dict[Standing, tuple[Standing | None, str]] = {start: (None, "")}
        gone = {start: 0}
        ahead: list[tuple[float, int, Standing]] = [(0.0, 0, start)]
        looked = 0
        while ahead and len(came) < most:
            _far, _turn, now = heappop(ahead)
            for key in keys:
                then, sure = self.after(now, key)
                if then is now and self.rules.step(key) is not None:
                    # The stage would be lost by it: there is nothing to be had by going there now.
                    continue
                if stays and self._has_shoved(now, then):
                    continue
                if there(now, then, key, sure) and not (sure and self._there_is_no_way_on(then, keys)):
                    way = [(key, then)]
                    before, key = came[now]
                    while before is not None:
                        way.append((key, now))
                        now = before
                        before, key = came[now]
                    return way[::-1]
                if sure and gone.get(then, len(came) + 1) > gone[now] + 1 and (more := left(then) if left is not None else 0) != inf:
                    came[then], gone[then] = (now, key), gone[now] + 1
                    looked += 1
                    heappush(ahead, (gone[then] + more, looked, then))
        return None
