"""The rules of a world that waits, as she has found them, and the world run on in her head by them.

A key takes a thing of hers a set step. What stands in the way keeps it out, lets it in, is pushed along or is carried. A key
that moves nothing may take hold of what she faces. Each of these is found by doing it once, kept by the colours met, and from
then on it is foreseen (``Rules.after``). A way to an end is then searched for in her head, where a try costs nothing, and is
taken in the world, where every act is counted.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from math import inf

import numpy as np

from core.agency.how_she_looks_by_then import read_as_she_looks
from core.agency.the_rules_of_a_waiting_world import (
    EDGE,
    Place,
    Shape,
    Standing,
)
from core.agency.what_an_act_swings import INTO, LAID, LIFTED, OFF, ONTO
from core.agency.what_lies_there_then import THING, Held, LiesThere

__all__ = ["World"]

#: The most standings looked through for one way.
MOST_LOOKED_AT = 30000
#: How many acts more a way may take that goes round what is worth more to her later: a step aside and one back.
A_STEP_ASIDE = 2
#: So many places to be at are room enough to keep clear of what comes.
ROOM_ENOUGH = 12


@dataclass
class World(LiesThere):
    """One stage of it, in her head: the still things, her thing, and the things that can be moved."""

    def after(self, now: Standing, key: str) -> tuple[Standing, bool]:
        """How things stand once the key is pressed, as far as she knows, and whether she knows it."""
        if now.worn != self.worn:
            if now.worn not in self._worn:
                self._worn[now.worn] = read_as_she_looks(self, now.worn)
            return self._worn[now.worn].after(now, key)
        then, sure = self._while_she_looks_so(now, key)
        worn = now.worn if then.at == now.at else self.puts_on.get(then.at, now.worn)
        return (then if then.worn == worn else then._replace(worn=worn)), sure

    def _while_she_looks_so(self, now: Standing, key: str) -> tuple[Standing, bool]:
        """That, for as long as she looks as this is read for. An act that would lose the stage to what goes about by itself is one she
        does not reckon with: it comes back as no act."""
        world = self if (now.shows, now.has, now.look) == (self.shows, self.floor.has, self.look) else self._with(now.shows, now.has, now.look)
        then, sure = world._after(now, key)
        if then is now:
            return now, True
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
        # What she shoves off lay there until now, and nothing else did.
        if not there.isdisjoint(own) or (self.are_things and not here.isdisjoint(own) and not self.has_shoved(now, then) and (self.rules.met_where_it_was or not self.rules.passes_them and not there.isdisjoint(was))):
            return now, True
        if self.wary and then.at != now.at and not self.may_stay(now) and self._may_keep_her_out(then.at):
            # Were she kept out after all, she would be met where she stands.
            self._was_wary = True
            return now, True
        return then._replace(moment=moment), sure

    def may_stay(self, now: Standing) -> bool:
        """Whether she can be where she is at the next act too: an act that takes her nowhere leaves her there as others go on."""
        return not self.perils or self.perils[now.moment + 1 if now.moment + 1 < len(self.perils) else self.round_from].isdisjoint(self.hers(now))

    def _may_keep_her_out(self, at: Place) -> bool:
        """Whether anything lies there that has not let her in itself, however much it may be like what has."""
        return any(self.floor.kinds[what] not in self.rules.entered if what in self.floor.kinds else what != self.floor.ground and not self.rules.let_in[what]
                   for what in self.floor.met(at))

    def _opens(self, at: Place, to: Place, key: str) -> bool | None:
        """Whether the key takes her there. What an act of hers swings may let her in as it looks now, though it kept her out as it looks
        otherwise."""
        opens = super()._opens(at, to, key)
        return None if opens is False and self._kept_her_out_only_otherwise(to) else opens

    def _kept_her_out_only_otherwise(self, to: Place) -> bool:
        if self.swings is None or not any(not self.floor.shape.squares(to).keys().isdisjoint(piece) for piece in self.swings.pieces):
            return False
        looked = {self._with(shows, self.floor.has, self.look)._looks_at(to)
                  for done in self.swings.brings if (shows := self.swings.after(self.shows, done)) != self.shows}
        looks, shape = self._looks_at(to), self.floor.shape
        return looks is not None and self.rules.onto.get((shape, looks)) is not False and any(look is not None and self.rules.onto.get((shape, look)) is False for look in looked)

    def _takes(self, at: Place) -> frozenset[int]:
        """What she takes by coming there, of what something opens by."""
        return frozenset(what for what in self.floor.met(at) if self.floor.kinds.get(what) in self.opens_by)

    def opens_otherwise(self, now: Standing, key: str) -> bool:
        """Whether an act of hers that swings something elsewhere makes it so that the key is known to take her on from there, and it stays
        so once she has left the place she did it at."""
        if self.swings is None:
            return False
        ways = {self.swings.after(self.swings.after(now.shows, done), (OFF, done[1])) for done in self.swings.brings} - {now.shows}
        return any(sure and then.at != now.at for then, sure in (self.after(now._replace(shows=shows), key) for shows in ways))

    def hers(self, now: Standing) -> dict[Place, int]:
        """The squares she is on."""
        if now.worn != self.worn:
            return self.wears[now.worn].shape.squares(now.at)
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
                                                        stopped=frozenset(), has_gone={}, _root=self, _bare=None, _swung={}, _look={}, _fills={}, _floors={}, _steps={})
            return self._swung[shows, has, look]
        if (shows, has, look) not in self._swung:
            floor, looks = (self.floor, self.looks) if shows == self.shows or self.redrawn is None else self.redrawn(shows)
            floor = replace(floor, has=has, shape=self.floor.shape, rules=self.rules, _met={}, _answers=None)
            others = {place for number, look in enumerate(shows) if look != self.shows[number]
                      for place in (self.swings.pieces[number] if self.swings is not None else ())}
            others |= {place for what, kind in floor.kinds.items() if has != self.floor.has and self.rules.lets_onto(kind, floor.taken) is not False
                       for place in zip(*np.nonzero(floor.picture == what), strict=True)}
            stopped = frozenset(one for one in self.stopped if (step := self.rules.step(one[1])) is None
                                or others.isdisjoint(self.floor.shape.squares((one[0][0] + step[0], one[0][1] + step[1]))))
            self._swung[shows, has, look] = replace(self, floor=floor, looks=looks, stopped=stopped, shows=shows, has_gone={},
                                                    _root=self, _bare=None, _swung={}, _look={}, _fills={}, _floors={}, _steps={})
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
        if key in self.ends_it and not now.moment and now.at == self.stands_at and now.things == self.lie_now:
            return now, True
        if self.rules.by_look.holds:
            return self._as_she_looks(now, key)
        if now.held is None and not now.trail and now.things == self.lie_now and (went := self.has_gone.get((now.at, key))) is not None:
            return now._replace(at=went, facing=key), True
        step = self._steps[key] if key in self._steps else self._steps.setdefault(key, self.rules.step(key))
        if step is None:
            return self._used(now, key)
        if self.rules.bears.way is not None:
            return self._borne(now, key, step)
        then, sure = self._slid(now, key, step) if self.rules.slides else self._stepped(now, key, step)
        if then.at != now.at and now.held is None and (out := self.leads_to.get(then.at)) is not None:
            then = then._replace(at=out)
        return then, sure

    def _borne(self, now: Standing, key: str, step: Place) -> tuple[Standing, bool]:
        """A key and what bears her after it. Where that would bring her into what the stage is lost on it comes back as no act."""
        way, then, sure, lost = self.rules.bears.way, now._replace(facing=key), True, False
        if way is None:
            return self._stepped(now, key, step)

        def free(to: Place) -> bool:
            nonlocal sure, lost
            opens = self.floor.opens(to)
            lost |= opens is False and self._undoes(to)
            sure &= opens is not None
            return opens is not False and not self._on(to, self.floor.shape, then.things, ())

        if way.against(step) or step == (0, 0):
            then = then._replace(at=way.sent(now.at, step, free))
        else:
            then, sure = self._stepped(now, key, step)
        then = then._replace(at=way.borne(now.at, then.at, step, free))
        return (now, True) if lost else (then, sure)

    def _undoes(self, to: Place) -> bool:
        """Whether something lies there that has been the end of her, and is there to stay."""
        if not any(self.floor.kinds.get(what, what) in self.rules.deadly for what in self.floor.met(to) if what != EDGE):
            return False
        return self.comes_and_goes is None or not any(self.comes_and_goes[place] for place in self.floor.shape.squares(to))

    def _stepped(self, now: Standing, key: str, step: Place) -> tuple[Standing, bool]:
        turned = now._replace(facing=key)
        if self.stopped and (now.at, key, self._held(now)) in self.stopped:
            return turned, True
        to = now.at[0] + step[0], now.at[1] + step[1]
        if key in self.rules.goes_round and not self.floor.holds(to):
            down, across = self.rules.round_by(key, step, self.floor.picture.shape)
            to = to[0] + down, to[1] + across
            opens = self._opens(now.at, to, key) and (self.rules.goes_round[key][0] or None)
        else:
            opens = self._opens(now.at, to, key)
        if opens is False and now.things and self.rules.filled:
            opens = self._over_what_is_filled(to, now.things)
        if opens is False:
            # What keeps her out leaves her where she is, and what would be the end of her does not: going at it is no way to wait.
            return (now if self._undoes(to) else turned), True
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
            row = self._go_together(now, number, step, own, key)
            if row is None:
                return turned, True
            for one in row:
                things[one] = now.things[one][0] + step[0], now.things[one][1] + step[1]
        for number in self._that_cling_to(now, own) if self.rules.clings else ():
            for one in self._go_together(now, number, step, own, key) or ():
                things[one] = now.things[one][0] + step[0], now.things[one][1] + step[1]
        return Standing(to, key, now.held, tuple(things), now.moment, trail, now.shows, now.others), sure

    def _that_cling_to(self, now: Standing, own: tuple[int, ...]) -> list[int]:
        """What lies against her and comes along with her for it."""
        beside = {place for down, across in ((-1, 0), (1, 0), (0, -1), (0, 1)) for place in self.floor.shape.squares((now.at[0] + down, now.at[1] + across))}
        return [number for number, kind in enumerate(self.kinds)
                if self.rules.clings[kind] > 0 and number not in own and not beside.isdisjoint(kind.squares(now.things[number]))]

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
            self._alone = replace(self, movers=(), perils=(), ends_it=frozenset(), _alone=None, _bare=None, _root=None, _swung={}, _look={}, _fills={}, _floors={}, _steps={})
        return self._alone

    def asking(self, not_tried: dict[Shape, frozenset[str]]) -> World:
        """The same with what has kept her out an open question by the keys by which she has ``not_tried`` it."""
        return replace(self.afresh(), not_tried=not_tried, has_gone={})

    def afresh(self) -> World:
        """The same with nothing worked out of it yet, for when what she takes to keep her out has changed."""
        return replace(self, floor=replace(self.floor, _met={}, _answers=None), _alone=None, _bare=None, _root=None, _swung={}, _look={}, _fills={}, _floors={}, _steps={})

    def _as_it_goes(self, start: Standing, way: list[tuple[str, Standing]], may_be: bool = False) -> list[tuple[str, Standing]] | None:
        """How things stand along a way found without what goes about by itself, or nothing where that is in the way."""
        now = start
        found: list[tuple[str, Standing]] = []
        for key, meant in way:
            was = now
            now, sure = self.after(now, key)
            if now is was and self.rules.step(key) is not None:
                # She would be met there.
                return None
            if now.at != meant.at or now.things != meant.things or not (sure or may_be or len(found) == len(way) - 1):
                return None
            found.append((key, now))
        return found

    def way_there(self, start: Standing, keys: Iterable[str], there: Callable[[Standing, Standing, str, bool], bool],
                  somewhere: bool = True) -> list[tuple[str, Standing]] | None:
        """The same where she only wants to come somewhere: past what she could shove, if there is a way past it. What is shoved on the
        way to something else may lie where it can never be brought out again. ``somewhere`` says that what is wanted hangs on where
        she is alone, and not on how things then lie."""
        keys = tuple(keys)
        if somewhere and self._is_shut_off(start, keys, there):
            return None
        way = (self.way(start, keys, there, stays=True) if start.things else None) or self.way(start, keys, there)
        if way and self.spares and any(not self.spares.isdisjoint(self.hers(then)) for _key, then in way):
            aside = self.way(start, keys, there, stays=bool(start.things), past=self.spares)
            return aside if aside and len(aside) <= len(way) + A_STEP_ASIDE else way
        return way

    def _is_shut_off(self, start: Standing, keys: tuple[str, ...], there: Callable[[Standing, Standing, str, bool], bool]) -> bool:
        """Whether she could not come there even with nothing in her way that can be moved: then no shoving brings her there, where what
        is shoved opens nothing."""
        if not start.things or start.held is not None or start.shows or start.trail or self.closes_behind or self.opens_by or self.rules.filled:
            return False
        if self._bare is None:
            self._bare = replace(self, kinds=(), movers=(), perils=(), stopped=frozenset(), _alone=None, _bare=None, _root=None, _swung={}, _look={}, _fills={}, _floors={}, _steps={})
        lie = start.things
        return self._bare.way(start._replace(things=(), others=(), beat=0, moment=0), keys,
                              lambda was, then, key, sure: there(was._replace(things=lie), then._replace(things=lie), key, sure)) is None

    @staticmethod
    def has_shoved(now: Standing, then: Standing) -> bool:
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
            stays: bool = False, past: frozenset[Place] = frozenset(), may_be: bool = False) -> list[tuple[str, Standing]] | None:
        """The fewest keys to there by a way that is safe as far as she knows, and where there is none, by one that is not safe should
        something keep her out that is only like what lets her in."""
        keys, self._was_wary = tuple(keys), False
        way = self._way(start, keys, there, most, left, leads, stays, past, may_be)
        return replace(self, wary=False)._way(start, keys, there, most, left, leads, stays, past, may_be) if way is None and self._was_wary else way

    def _way(self, start: Standing, keys: Iterable[str], there: Callable[[Standing, Standing, str, bool], bool],
            most: int = MOST_LOOKED_AT, left: Callable[[Standing], float] | None = None, leads: bool = False,
            stays: bool = False, past: frozenset[Place] = frozenset(), may_be: bool = False) -> list[tuple[str, Standing]] | None:
        """The fewest keys after which ``there`` holds, of the standing before, the one after, the key and whether she knows what
        it does, each with how things should stand after it. She plans through nothing she does not know, but where a way that only
        ``may_be`` one will do: that one goes through as little of it as can be. ``left`` says how many
        keys there are still to go at the least: with it, what lies nearer is looked at first (A*, Hart, Nilsson and Raphael, 1968).
        Where something goes about by itself, and what is wanted is not to lead it, it is first left out: what cannot be come to even
        so cannot be come to, and a way that keeps clear of it as it is needs no other looked for."""
        keys = tuple(keys)
        if (self.movers or self.perils) and not leads:
            alone = self._without_others()._way(start._replace(others=(), beat=0, moment=0), keys, there, most, left, stays=stays, past=past, may_be=may_be)
            if alone is None:
                return None
            if (clear := self._as_it_goes(start, alone, may_be)) is not None and not self._there_is_no_way_on(clear[-1][1], keys):
                return clear
        if left is not None and left(start) == inf:
            return None
        came: dict[Standing, tuple[Standing | None, str]] = {start: (None, "")}
        gone: dict[Standing, float] = {start: 0}
        ahead: list[tuple[float, int, Standing]] = [(0.0, 0, start)]
        looked = 0
        while ahead and len(came) < most:
            _far, _turn, now = heappop(ahead)
            for key in keys:
                then, sure = self.after(now, key)
                if then is now and self.rules.step(key) is not None:
                    # The stage would be lost by it: there is nothing to be had by going there now.
                    continue
                if (stays and self.has_shoved(now, then)) or (past and not past.isdisjoint(self.hers(then))):
                    continue
                if there(now, then, key, sure) and not (sure and self._there_is_no_way_on(then, keys)):
                    way = [(key, then)]
                    before, key = came[now]
                    while before is not None:
                        way.append((key, now))
                        now = before
                        before, key = came[now]
                    return way[::-1]
                # One step she does not know weighs more than any number that she does.
                far = gone[now] + (1 if sure else most)
                if (sure or may_be) and gone.get(then, inf) > far and (more := left(then) if left is not None else 0) != inf:
                    came[then], gone[then] = (now, key), far
                    looked += 1
                    heappush(ahead, (gone[then] + more, looked, then))
        return None
