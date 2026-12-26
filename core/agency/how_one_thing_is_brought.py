"""How one thing is brought nearer to where it is wanted, met on its way, or got rid of."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from itertools import product

from core.agency.how_a_waiting_world_goes import World
from core.agency.how_many_keys_a_thing_is_away import KeysAway
from core.agency.the_rules_of_a_waiting_world import Place, Shape, Standing
from core.agency.what_an_act_swings import LAID
from core.agency.what_goes_by_itself_there import AHEAD
from core.agency.what_goes_on_there import TRIED_AT
from core.agency.what_is_not_known_yet import FindsOut
from core.agency.what_is_there import Act, End
from core.perception.a_gap_in_a_row import gaps_in_rows

__all__ = ["how_far_from", "BringsOneThing"]

#: How many acts ahead she looks for where she can meet what goes about. Where it will be later than that is a guess.
MEETS_WITHIN = 8


def how_far_from(at: Place, rooms: list[tuple[int, int, int, int]]) -> int:
    """How many squares a thing is from the nearest place it is wanted at."""
    return min((max(top - at[0], at[0] - low, 0) + max(first - at[1], at[1] - last, 0) for top, low, first, last in rooms), default=0)


class BringsOneThing(FindsOut):
    """How one thing is brought nearer to where it is wanted, met on its way, or got rid of."""

    def _ends(self, beside: bool = False, marks: bool = False) -> Iterator[End]:
        """What the stage may be for, the likeliest first: what can be moved brought to what cannot, first to what something has swung
        something elsewhere by lying on, and then the most alike first. What has ended a stage by lying in something of one look is meant for
        nothing else while there is such a thing here, and ``beside`` gives what else there is for it. What is smaller than the thing to be
        brought would be covered by it: ``marks`` gives those, but for the sort that a stage has ended by, which is among the rest."""
        kinds = Counter(kind for kind, _at in self.things)
        moved = [kind for kind in kinds if kind in self.rules.pushed or kind in self.rules.carried]
        stay = [kind for kind in kinds if kind not in moved and kind not in self.rules.alive]
        meant = {one: {end.to.colours for end in self.ended if end.brought == one} & {two.colours for two in stay} for one in moved}
        ended = {(end.brought, end.to.colours) for end in self.ended}
        pairs = [End(one, two) for one in moved for two in stay if (bool(meant[one]) and two.colours not in meant[one]) == beside
                 and marks == ((two.tall, two.wide) != (one.tall, one.wide) and two.tall <= one.tall and two.wide <= one.wide and (one, two.colours) not in ended)]
        swings = {kind for how, kind in self.swings.kinds if how == LAID}
        yield from sorted(pairs, key=lambda end: (end.to not in swings, -len(end.brought.colours & end.to.colours), kinds[end.to], -len(end.to.drawn)))

    def _what_ended_the_last(self) -> Act | None:
        """The nearest there is, in this stage, to what ended an earlier one. Where that very end is here, or one that is only of
        another size, no other is taken for it: once it is brought about, what else ended the last comes next."""
        if (act := self._make_what_is_wanted()) is not None:
            return act
        ends = list(self._ends())
        for ended in reversed(self.ended):
            def unlike(one: End, ended: End = ended) -> tuple[bool, bool, int]:
                return one.brought != ended.brought, one.to != ended.to, -len(one.to.colours & ended.to.colours)

            of_that_sort = [end for end in ends if end.brought == ended.brought and end.to.colours == ended.to.colours]
            for end in [ended] if ended in ends else sorted(of_that_sort or ends, key=unlike):
                act = self._bring(end)
                if act is not None:
                    return act
        return None

    def _close_the_gap(self) -> Act | None:
        """Where one is missing in a row of like marks, the nearest thing she can move is put there."""
        if self.body is None or not (moved := [number for number, (kind, _at) in enumerate(self.things) if kind in self.rules.pushed or kind in self.rules.carried]):
            return None

        def closes(at: Place, kind: Shape, gap: tuple[int, int, int, int]) -> bool:
            top, left, tall, wide = gap
            return at[0] <= top and at[1] <= left and top + tall <= at[0] + kind.tall and left + wide <= at[1] + kind.wide

        gaps = gaps_in_rows(self.still_first, self.ground)
        open_ones = [gap for gap in gaps if not any(closes(self.things[number][1], self.things[number][0], gap) for number in moved)]
        free = [number for number in moved if not any(closes(self.things[number][1], self.things[number][0], gap) for gap in gaps)]
        pairs = sorted(product(free, open_ones), key=lambda one: abs(self.things[one[0]][1][0] - one[1][0]) + abs(self.things[one[0]][1][1] - one[1][1]))
        for number, gap in pairs:
            kind = self.things[number][0]
            world, now, _numbers = self._world(number)
            rooms = [(gap[0] + gap[2] - kind.tall, gap[0], gap[1] + gap[3] - kind.wide, gap[1])]

            def closed(_was: Standing, then: Standing, _key: str, sure: bool, kind: Shape = kind, gap: tuple[int, int, int, int] = gap) -> bool:
                return sure and then.held is None and closes(then.things[0], kind, gap)

            way = world.way(now, self.keys, closed,
                            left=KeysAway.of(world, now, self.keys, rooms) or self._keys_left(kind, rooms))
            if way:
                return self._take(way, "one is missing in a row of like marks")
        return None

    def _make_what_is_wanted(self) -> Act | None:
        """Where a place such as ended an earlier stage has nothing here that belongs in it, one that will be what does, once it has been
        brought onto what makes it so."""
        if not self.comes_out.became:
            return None
        places = []
        for ended, (to, at) in product(reversed(self.ended), self.things):
            of_its_colour = ended.brought.colours == ended.to.colours
            if to.outline == ended.to.outline and (of_its_colour or to == ended.to):
                wanted = Shape(tuple((place, to.main) for place, _colour in ended.brought.drawn)) if of_its_colour else ended.brought
                as_it_lies = wanted, self.comes_out.would_be(wanted, to)
                there = {(kind, where) for kind, where in self.things if kind in as_it_lies and self._within(kind, where, [(to, at)])}
                places.append((wanted, to, there))
        # What is in its place already is made into nothing else.
        self.settled = {one for *_what, there in places for one in there}
        kinds = {kind for kind, at in self.things if (kind, at) not in self.settled}
        for wanted, to, there in places:
            if there:
                continue
            ways = [End(wanted, to)] if wanted in kinds else [End(one, over) for one, over in self.comes_out.how_to_have(wanted, kinds)]
            if (act := next((act for end in ways if (act := self._bring(end)) is not None), None)) is not None:
                return act
        return None

    def _where_it_will_be(self) -> list[Place]:
        """Where the one she is after is likely to be at each of the next acts, the first being where it is: to and fro where it has gone so
        of late, on as it went last where nothing stands there, or else where it is."""
        its = list(self.its_way)
        if len(its) > 2 and its[-1] == its[-3] != its[-2]:
            return [its[-1 - turn % 2] for turn in range(MEETS_WITHIN)]
        down, across = (its[-1][0] - its[-2][0], its[-1][1] - its[-2][1]) if len(its) > 1 else (0, 0)
        return [(its[-1][0] + down * turn, its[-1][1] + across * turn) for turn in range(MEETS_WITHIN)]

    def _meet_it(self, kind: Shape, at: Place, key: str) -> Act | None:
        """The first of the fewest acts after which she faces the one she is after as it comes, and presses the key at it. Where nothing
        is before her the key can be pressed at nothing, to wait for it."""
        things, self.things = self.things, [one for one in self.things if one != (kind, at)]
        try:
            world, now, _numbers = self._world()
        finally:
            self.things = things
        steps = {one: step for one in self.keys if (step := self.rules.step(one))}
        come_to: dict[tuple[Place, str], str] = {(now.at, self.facing): ""}
        for place in self._where_it_will_be():
            further: dict[tuple[Place, str], str] = {}
            for (stood, facing), first in come_to.items():
                if (step := steps.get(facing)) and self.hers.meets((stood[0] + step[0], stood[1] + step[1]), kind, place):
                    return Act(first or key)
                for one, step in steps.items():
                    if self.hers.meets((stood[0] + step[0], stood[1] + step[1]), kind, place):
                        further.setdefault((stood, one), first or one)
                    elif (then := world.after(now._replace(at=stood, facing=facing), one)) and then[1] and then[0].things == now.things:
                        further.setdefault((then[0].at, one), first or one)
                        if one == facing and then[0].at != stood:
                            further.setdefault((stood, facing), first or key)
            come_to = further
        return None

    def _be_rid_of_what_undoes_it(self) -> Act | None:
        """Face what takes things off where she wants them, and press the key that makes such a thing go away, or one that has not been
        pressed at it yet. She keeps to the one she went after first, and leaves them be where she comes no nearer to it."""
        if self.body is None or self.held is not None:
            return None

        def far(one: Place, other: Place) -> int:
            return abs(one[0] - other[0]) + abs(one[1] - other[1])

        them = [one for one in self.things if one[0] in self.rules.takes_off]
        after = self.after if self.after is not None and len(them) >= self.after[3] else None
        if not them or (after is not None and self.acts_here - after[2] > AHEAD):
            return None
        them.sort(key=lambda one: far(one[1], after[0] if after else self.at))
        near = far(them[0][1], self.at)
        if after is None or (self.its_way and far(them[0][1], self.its_way[-1]) > them[0][0].tall + them[0][0].wide):
            self.its_way.clear()
        self.its_way.append(them[0][1])
        self.after = (them[0][1], near, self.acts_here, len(them)) if after is None or near < after[1] else (them[0][1], *after[1:3], len(them))
        for kind, at in them:
            pressed_at = {key for key, met in self.rules.used if kind in met}
            key = self.rules.gone_by.get(kind) or next((key for key in self.keys if not self.rules.step(key) and key not in pressed_at), None)
            if key is None:
                continue

            def faces(was: Standing, _then: Standing, pressed: str, _sure: bool, kind: Shape = kind, at: Place = at) -> bool:
                step = self.rules.step(pressed)
                return step is not None and self.hers.meets((was.at[0] + step[0], was.at[1] + step[1]), kind, at)

            why = "what undoes what she is about is to go away"
            if (kind, at) == them[0] and (act := self._meet_it(kind, at, key)):
                self.why = why
                return act
            if self.facing and faces(now := Standing(self.at, self.facing, None, ()), now, self.facing, True):
                self.why = why
                return Act(key)
            world, now, _numbers = self._world()
            if way := world.way(now, [key for key in self.keys if self.rules.step(key)], faces):
                return self._take([*way, (key, way[-1][1])], why)
        return None

    def _let_the_others_do_it(self) -> Act | None:
        """Where all that she can bring is as near as she can bring it, and others who go about by themselves have moved such things:
        a key that changes nothing, or else one that only takes her a step, as long as they are at it."""
        kinds = ({end.brought for end in self.ended} & self.rules.moved_by_others) - self.taken_off
        if self.body is None or self.held is not None or self.waited >= AHEAD or not (kinds or (self.handed_on and self.rules.goes_alone and not self.taken_off)):
            return None
        world, now, _numbers = self._world()
        meant = {ended.to.colours for ended in self.ended}
        wanted = {place for kind, at in self.things if kind.colours in meant and kind not in kinds for place in kind.squares_within(at)}
        # Where one is to be put she is in the way of it, and so she is where it would have to come by.
        room = max((max(kind.tall, kind.wide) for kind in kinds), default=0)
        by = {(down + one, across + two) for down, across in wanted for one, two in ((0, 0), (-room, 0), (room, 0), (0, -room), (0, room))}
        if not wanted.isdisjoint(self.hers.squares(now.at)):
            off = world.way(now, self.keys, lambda _was, then, _key, sure: sure and then.things == now.things and by.isdisjoint(self._hers_then(then)))
            if off:
                self.waited += 1
                return self._take(off, "others are at it")
        sure = [(not by.isdisjoint(self._hers_then(then[0])), then[0].at != now.at, turn, key) for turn, key in enumerate(self.keys)
                if self.rules.step(key) and (then := world.after(now, key)) and then[1] and then[0] is not now and then[0].things == now.things]
        if not sure:
            return None
        *_how, key = min(sure)
        self.waited += 1
        self.why = "others are at it"
        return Act(key)

    def _bring(self, end: End, all_the_way: bool = False) -> Act | None:
        """The way to one more thing of the kind standing where the end has it, and let go of there. What cannot be brought there
        is brought nearer, but where it is to be ``all_the_way``."""
        if end in self.given_up or self.body is None:
            return None
        count = self._of_those_that_count(end)
        lie = [self._stands_there(end.brought, at, count) for kind, at in self.things if kind == end.brought]
        if len(count) == 1 and lie and all(lie):
            self.came_about.add(end)
        there = [(kind, at) for kind, at in count if not self._is_full(end.brought, kind, at)]
        # One left for another to take on stays where it was left.
        left = [number for number, (kind, at) in enumerate(self.things) if kind == end.brought
                and (number == self.held or not (at in self.handed_on or (kind, at) in self.settled or self._stands_there(kind, at, there)))]
        left.sort(key=lambda number: (number != self.held, abs(self.things[number][1][0] - self.at[0]) + abs(self.things[number][1][1] - self.at[1])))
        if not (rooms := self._rooms(end.brought, there)):
            self.given_up.add(end)
            return None
        self.brought_there[:] = [one for one in self.brought_there if one in self.has_lain]
        nearer = []
        for number in left if self.held is None else left[:1]:
            world, now, _numbers = self._world(number)
            world.makes_another = frozenset(at for what, at in self.things if what != end.to and self.comes_out.would_be(end.brought, what) not in (None, end.brought))
            reach = world.within_reach(now, self.keys)
            nearest = min(reach, key=lambda at: (how_far_from(at, rooms), reach[at]))
            if how_far_from(nearest, rooms):
                # It cannot be brought there at all, at the most nearer.
                if number == self.held or how_far_from(nearest, rooms) < how_far_from(now.things[0], rooms):
                    nearer.append((nearest, world, now))
                continue
            # What has come to nothing in that order from the beginning is not done over.
            way = world.way(now, self.keys, lambda _was, then, _key, sure: sure and then.held is None and self._stands_there(end.brought, then.things[0], there)
                            and (*self.brought_there, (end.brought, then.things[0])) not in self.came_to_nothing, left=KeysAway.of(world, now, self.keys, rooms) or self._keys_left(end.brought, rooms))
            if way:
                if (first := self._see_first_what_it_would_shut_off(world, way[-1][1], end.brought)) is not None:
                    return first
                self.going_for = end
                if self.brought_there[-1:] != [brought := (end.brought, way[-1][1].things[0])]:
                    self.brought_there.append(brought)
                return self._take(way, f"{len(end.brought.drawn)} squares of {sorted(end.brought.colours)} to {sorted(end.to.colours)}")
        act = None if all_the_way else self._bring_nearer(end, nearer, there)
        if act is None:
            self.given_up.add(end)
        return act

    def _see_first_what_it_would_shut_off(self, world: World, then: Standing, brought: Shape) -> Act | None:
        """Onto what she has only likened to what keeps her out, where she can come to it now, and not without shoving anything once things
        lie as they would ``then``: a box brought to where it belongs may stand in the only way there. What it is ``brought`` to is where it
        belongs, and that says enough of what that is for."""
        likened = {(kind, at) for kind, at in self.things if self.rules.is_only_likened(kind) and at not in self.been and not self._stands_there(brought, then.things[0], [(kind, at)])}
        if self.body is None or not likened:
            return None
        known, keys = self.rules.to_be_seen, self._keys_that_go()
        self.rules.to_be_seen = known | {kind for kind, _at in likened}
        here, now, _numbers = self._world()
        later = world.afresh()

        def onto(kind: Shape, at: Place) -> Callable[[Standing, Standing, str, bool], bool]:
            squares = kind.squares(at).keys()
            return lambda was, to, _key, _sure: to.at != was.at and not squares.isdisjoint(self._hers_then(to))

        ways = [way for kind, at in likened if (way := here.way(now, keys, onto(kind, at), stays=True)) and not later.way(then, keys, onto(kind, at), stays=True)]
        self.rules.to_be_seen = known
        return self._take(min(ways, key=len), "a thing only likened to what keeps her out, before the way there is shut") if ways else None

    def _find_out_whether_it_can_be_brought(self) -> Act | None:
        """Where something is known to belong somewhere, and no way that she knows brings it there: the way that goes through the least of
        what she does not know, as far as the first of that. What she learns there tells her whether it is one."""
        if self.body is None or self.held is not None:
            return None
        does = {kind for how, kind in self.swings.kinds if how == LAID}
        done = self.tried.get(self.state(self.picture), {})
        most = max(self.hers.tall, self.hers.wide, self.rules.stride)
        not_tried = {kind: frozenset(self.keys) - self.stayed_put.get((self.hers, kind), set()) for kind, _at in self.things
                     if kind in self.rules.solid - self.rules.pushed - self.rules.deadly and max(kind.tall, kind.wide) <= most and not self._is_of_the_walls(kind)}
        for end in self._ends():
            if end in self.came_about or not (end.to in does or any(one.brought == end.brought and one.to.colours == end.to.colours for one in self.ended)):
                continue
            there = [(kind, at) for kind, at in self.things if kind == end.to and not self._is_full(end.brought, kind, at)]
            if not (rooms := self._rooms(end.brought, there)):
                continue
            for number in [number for number, (kind, at) in enumerate(self.things) if kind == end.brought and not self._stands_there(kind, at, there)]:
                world, now, _numbers = self._world(number)
                world = world.asking(not_tried)
                left = KeysAway.of(world, now, self.keys, rooms) or self._keys_left(end.brought, rooms)

                def lies_there(_was: Standing, then: Standing, _key: str, _sure: bool, end: End = end, there: list[tuple[Shape, Place]] = there) -> bool:
                    return then.held is None and self._stands_there(end.brought, then.things[0], there)

                way = world.way(now, self.keys, lies_there, left=left, may_be=True)
                stands = [now, *(then for _key, then in way or ())]
                first = next((number for number, (key, _then) in enumerate(way or ()) if not world.after(stands[number], key)[1]), None)
                if way and first is not None and not (first == 0 and Act(way[0][0]) in done):
                    return self._take(way[:first + 1], "what it hangs on whether that can be brought there")
        return None

    def _of_those_that_count(self, end: End) -> list[tuple[Shape, Place]]:
        """Where the end has the things be brought. Where all of them lie in such places and the stage goes on, not every one of those
        is meant: one that holds all of them is not, and of the rest it is taken to be the one that most lie in, and the nearest."""
        there = [(kind, at) for kind, at in self.things if kind == end.to]
        lie = [at for kind, at in self.things if kind == end.brought]
        if len(there) < 2 or not lie or self.held is not None or self.missing[end.brought]:
            return [one for one in there if one not in self.not_enough] or there
        self.not_enough |= {one for one in there if all(self._stands_there(end.brought, at, [one]) for at in lie)}
        if all(self._stands_there(end.brought, at, there) for at in lie):
            there = [one for one in there if one not in self.not_enough]
            many = {one: sum(self._stands_there(end.brought, at, [one]) for at in lie) for one in there}
            chosen = min(there, key=lambda one: (-many[one], abs(one[1][0] - self.at[0]) + abs(one[1][1] - self.at[1])), default=None)
            self.not_enough |= {one for one in there if one != chosen}
        return [one for one in there if one not in self.not_enough]

    def _bring_nearer(self, end: End, nearer: list[tuple[Place, World, Standing]], there: list[tuple[Shape, Place]]) -> Act | None:
        """Where what she carries cannot be brought all the way by her, it is left as near as it can be: another may take it on."""
        if end.brought not in self.rules.carried or not self.rules.alive or (self.ended and not any(
                one.brought == end.brought and one.to.colours == end.to.colours for one in self.ended)):
            return None
        for nearest, world, now in nearer:
            to_go = self.on_her_way[2] if self.on_her_way is not None and self.on_her_way[:2] == (end, nearest) else 0
            if not self._may_be_taken_on(end.brought, nearest) or (self.brought_nearer[end, nearest] >= TRIED_AT and not to_go):
                continue
            rooms = [(nearest[0], nearest[0], nearest[1], nearest[1])]

            def laid(_was: Standing, then: Standing, _key: str, sure: bool, nearest: Place = nearest) -> bool:
                return sure and then.held is None and then.things[0] == nearest

            way = world.way(now, self.keys, laid, left=KeysAway.of(world, now, self.keys, rooms) or self._keys_left(end.brought, rooms))
            if way:
                self.going_for = end
                meant = min((one for one in there if self._rooms(end.brought, [one])), key=self._far_from(nearest, end.brought))
                self.handed_on[nearest] = meant
                # Thinking it over on the way there is no other try, as long as she comes nearer.
                self.brought_nearer[end, nearest] += len(way) >= to_go
                self.on_her_way = None if self.brought_nearer[end, nearest] > TRIED_AT else (end, nearest, len(way))
                return self._take(way, f"{len(end.brought.drawn)} squares of {sorted(end.brought.colours)} as near as she can to {sorted(end.to.colours)}")
        return None

    def _may_be_taken_on(self, brought: Shape, at: Place) -> bool:
        """Whether something goes about by itself that might take on what is left there. Where none has been seen to move such a thing,
        what goes to and fro by a way that never comes near it will not."""
        if self.rules.moved_by_others - self.rules.goes_alone:
            return True
        beside = {(down + one, across + two) for down, across in brought.squares(at) for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))}
        ways = [self._its_way(kind, where)[0] for kind, where in self.things if kind in self.rules.alive]
        return any(not frames[-1] or any(not beside.isdisjoint(frame) for frame in frames) for frames in ways)

    def _far_from(self, at: Place, brought: Shape) -> Callable[[tuple[Shape, Place]], float]:
        """How far a place is from where a thing there would have room for what she brings."""
        return lambda one: how_far_from(at, self._rooms(brought, [one]))

    def _is_full(self, brought: Shape, to: Shape, at: Place) -> bool:
        """Whether as many of those as it has room for, side by side, lie in it already or are on their way there."""
        room = max(1, to.tall // brought.tall) * max(1, to.wide // brought.wide)
        lie = [where for number, (kind, where) in enumerate(self.things) if kind == brought and number != self.held]
        going = [where for where in lie if where in self.handed_on and self.handed_on[where] == (to, at)]
        alike = [(kind, where) for kind, where in self.things if kind.colours == to.colours and self._rooms(brought, [(kind, where)])]
        for was in self.gone_from[brought]:
            meant = self.handed_on.get(was) or min(alike, key=self._far_from(was, brought), default=None)
            going += [was] if meant == (to, at) else []
        return 0 < room <= len(going) + sum(self._stands_there(brought, where, [(to, at)]) for where in lie if where not in going)

    @staticmethod
    def _rooms(kind: Shape, there: list[tuple[Shape, Place]]) -> list[tuple[int, int, int, int]]:
        """Where a thing stands within any of those, or over the whole of one that is smaller: from which row to which, and from which
        column."""
        return [(at[0] + min(tall, 0), at[0] + max(tall, 0), at[1] + min(wide, 0), at[1] + max(wide, 0))
                for tall, wide, at in ((to.tall - kind.tall, to.wide - kind.wide, at) for to, at in there) if min(tall, wide) >= 0 or max(tall, wide) <= 0]

    def _stands_there(self, kind: Shape, at: Place, there: list[tuple[Shape, Place]]) -> bool:
        """Whether a thing at that place stands within one of those, or over the whole of it."""
        return any(top <= at[0] <= bottom and left <= at[1] <= right for top, bottom, left, right in self._rooms(kind, there))

    def _keys_left(self, kind: Shape, rooms: list[tuple[int, int, int, int]]) -> Callable[[Standing], float]:
        """The least number of keys that can bring the thing from where it stands to where it is wanted: it goes a step a key at
        the most, and only with her beside it."""
        far = max((abs(step[0]) + abs(step[1]) for key in self.keys if (step := self.rules.step(key))), default=1)
        tall, wide = self.hers.tall, self.hers.wide

        def left(now: Standing) -> float:
            away = how_far_from(now.things[0], rooms)
            if not away:
                return 0.0
            down, across = now.things[0]
            to_it = 0 if now.held is not None else (max(down - now.at[0] - tall, now.at[0] - down - kind.tall, 0)
                                                    + max(across - now.at[1] - wide, now.at[1] - across - kind.wide, 0))
            return (away + to_it) / far

        return left
