"""What goes about by itself where she is, where it will be, and what has come of meeting it."""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
from math import lcm

import numpy as np

from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Shape, Standing
from core.agency.what_is_there import STILL_KNOWN, Act
from core.agency.what_lies_there_then import THING, Floor
from core.agency.what_opens_it import Taken
from core.agency.what_stands_there import StandsThere
from core.perception.a_picture_that_waits import Change

__all__ = ["MeetsWhatGoes"]

#: How many acts ahead she foresees where a thing will be that goes to and fro.
AHEAD = 48


def _in_the_round(number: int, many: int, first: int) -> int:
    """Which of so many comes at that act, where after the last of them the first of the round comes again."""
    return number if number < many else first + (number - first) % (many - first)


class MeetsWhatGoes(StandsThere):
    """What goes about there by itself, where it will be, and what has come of meeting it."""

    def _sent_back(self, before: np.ndarray, picture: np.ndarray, key: str) -> bool:
        """Whether the act set everything back to how the stage began, she having been further on than a step. Where there is a floor that
        carries her on, coming there the way the key goes is going there."""
        if self.rules.slick and self.body is not None and (step := self.rules.step(key)) and any(
                self.body.shows(picture, (self.at[0] + step[0] * far, self.at[1] + step[1] * far)) >= STILL_KNOWN for far in range(1, max(picture.shape))):
            return False
        now = self.state(picture)
        return now == self.began != self.state(before) and Act("restart") not in self.tried.get(self.state(before), {}) and self._far_from_its_beginning(before)

    def _far_from_its_beginning(self, before: np.ndarray) -> bool:
        if self.body is None or not self.first:
            return False
        steps = [abs(step[0]) + abs(step[1]) for key in self.keys if (step := self.rules.step(key))]
        return bool(steps) and abs(self.at[0] - self.first[0]) + abs(self.at[1] - self.first[1]) > max(steps)

    def _came_at_her(self, key: str, change: Change) -> set[Shape]:
        """What goes about by itself and was within a step of her as the stage was lost, where nothing else that she knows of was."""
        if self.body is None:
            return set()
        if self._coming_onto(key) & self.rules.deadly:
            self._was_met_where_it_was(self.rules.step(key) or (0, 0))
            return set()
        went = {Shape.of(thing.drawn)[0] for thing in change.went}
        step = self.rules.step(key) or (0, 0)
        found = set()
        for kind, at in self.things:
            if kind not in self.rules.alive and kind not in went or kind in self.harmless:
                continue
            reach = max((abs(part) for part in self.rules.gaits.get(kind, ())), default=max(kind.tall, kind.wide))
            for hers in (self.at, (self.at[0] + step[0], self.at[1] + step[1])):
                apart = (max(hers[0] - at[0] - kind.tall, at[0] - hers[0] - self.body.tall, 0) + max(hers[1] - at[1] - kind.wide, at[1] - hers[1] - self.body.wide, 0))
                if apart < reach or apart == 0:
                    found.add(kind)
        self.rules.alive |= found
        self._was_met_where_it_was(step)
        return found

    def _may_have_met_her(self, key: str) -> tuple[bool, bool]:
        """Whether a step of something that goes about by itself, on or back the way it went last, would have brought it to where she stood,
        and whether one would have to where she was going. What she was coming onto itself is another matter."""
        if self.body is None:
            return False, False
        step, reached, onto = self.rules.step(key) or (0, 0), set(), self._coming_onto(key)
        for kind, at in self.things:
            gait = self.came_by.get((kind, at)) or self.rules.gaits.get(kind)
            if gait is not None and kind in self.rules.alive - self.harmless and kind not in onto:
                for way in (1, -1):
                    reached |= kind.squares((at[0] + gait[0] * way, at[1] + gait[1] * way)).keys()
        stood, going = (self.hers.squares(at).keys() for at in (self.at, (self.at[0] + step[0], self.at[1] + step[1])))
        return not reached.isdisjoint(stood), not reached.isdisjoint(going)

    def _has_met_unharmed(self) -> None:
        """What was taken for what the stage is lost on, and has her on it: it was something else that lost it."""
        if self.body is not None and (met := {kind for kind in self.rules.deadly if isinstance(kind, Shape) and self._is_on(kind)}):
            self.rules.deadly -= met
            self.harmless |= met

    def _did_not_end(self) -> None:
        """What ended an earlier stage lies under her and this one goes on: there is no more to be had by that as things are."""
        under = {kind for kind, _at in self._is_at(self.hers, self.at)} if self.body is not None else set()
        for onto in self.ended_on:
            if not under.isdisjoint(onto):
                self.not_yet.add((onto, self._as_things_are()))

    def _as_things_are(self) -> tuple[Hashable, ...]:
        """What she has taken on this stage, how she looks, how what her acts swing looks, and where what she can move lies and the others
        that can be hers stand."""
        return (frozenset((self.took + self._takes_here()).items()), self._her_look() if self.rules.by_look.holds else self.hers.colours, self.swings.now(self._but_for_her()),
                frozenset(self.things[number] for number in self.movable()), frozenset(one for one in self.things if one[0] in self.chosen))

    def _a_place(self) -> Place | None:
        """How large the places are that she goes from and to, where every step takes her clear of the one she was on."""
        steps = [step for key in self.keys if (step := self.rules.step(key))]
        down, across = ({abs(step[way]) for step in steps if step[way]} for way in (0, 1))
        if not steps or len(down) > 1 or len(across) > 1:
            return None
        size = max(down, default=self.hers.tall), max(across, default=self.hers.wide)
        return size if size[0] >= self.hers.tall and size[1] >= self.hers.wide else None

    def _place_of(self, at: Place, size: Place) -> Place:
        """The first square of the place in the middle of which she stands there."""
        return at[0] - (size[0] - self.hers.tall) // 2, at[1] - (size[1] - self.hers.wide) // 2

    def _all_of_its_place(self, kind: Shape, at: Place) -> set[Place]:
        """The squares of the whole place that a thing lies in, where it lies in one: whoever comes to that place has come to it, though
        it is drawn as a ring round her, or she round it. Of what lies across several its own."""
        size, own = self._a_place() if self.body is not None and not self.rules.by_look.holds else None, set(kind.squares(at))
        if size is None or kind.tall > size[0] or kind.wide > size[1]:
            return own
        first = self._place_of(self.at, size)
        top, left = (one - (one - start) % by for one, start, by in zip(at, first, size, strict=True))
        if at[0] + kind.tall > top + size[0] or at[1] + kind.wide > left + size[1]:
            return own
        return {(top + down, left + across) for down in range(size[0]) for across in range(size[1])}

    def _is_at(self, kind: Shape, at: Place) -> list[tuple[Shape, Place]]:
        """The things there are whose place she, or another thing, is at when it stands there."""
        squares = kind.squares(at).keys()
        return [one for one in self.things if not squares.isdisjoint(self._all_of_its_place(*one))]

    def _her_look(self) -> int:
        """Which of her looks she has, where her ways hang on that."""
        by_look = self.rules.by_look
        return by_look.now[0] if by_look.holds and by_look.now is not None else 0

    def _hers_then(self, then: Standing) -> dict[Place, int]:
        """The squares she would be on."""
        by_look = self.rules.by_look
        return (by_look.looks[then.look] if by_look.holds else self.hers).squares(then.at)

    def _as_things_would_be(self, then: Standing, numbers: list[int]) -> tuple[Hashable, ...]:
        """The same as she foresees it. What she takes on the way, and how she would look, is left as it is."""
        took, colours, _shows, _lie, others = self._as_things_are()
        if self.rules.by_look.holds:
            colours = then.look
        return took, colours, then.shows, frozenset((self.things[number][0], at) for number, at in zip(numbers, then.things, strict=True)), others

    def _is_on(self, kind: Shape) -> bool:
        """Whether she is on one of that kind, or before it: all of it that she does not cover shows round her."""
        hers, (down, across) = self.hers.squares(self.at).keys(), self.at
        for (one, two), _colour in kind.drawn:
            squares = kind.squares((down - one, across - two))
            shows = squares.keys() - hers
            if len(shows) == len(squares) or not shows or any(self._shows_at(place) != squares[place] for place in shows):
                continue
            if not any(not shows.isdisjoint(own := other.squares(at).keys()) and not own <= squares.keys() or other == kind and not shows.isdisjoint(own)
                       for other, at in self.things):
                return True
        return False

    def _shows_at(self, place: Place) -> int | None:
        rows, columns = self.picture.shape
        return int(self.picture[place]) if 0 <= place[0] < rows and 0 <= place[1] < columns else None

    def _was_met_where_it_was(self, step: Place) -> None:
        """Whether what the stage was lost on was to go on from where she came to, and met her there all the same."""
        frames = self._foreseen_of_what_goes()[0]
        if len(frames) > 1 and step != (0, 0):
            hers = self.hers.squares((self.at[0] + step[0], self.at[1] + step[1])).keys()
            if frames[0].isdisjoint(hers) or not frames[1].isdisjoint(hers):
                return
            if frames[1].isdisjoint(self.hers.squares(self.at).keys()):
                self.rules.met_where_it_was = True
            else:
                # It came to where she was as she came to where it was.
                self.rules.passes_them = False

    def _foreseen_of_what_goes(self, told: tuple[tuple[frozenset[Place], ...], int, np.ndarray] | None = None) -> tuple[tuple[frozenset[Place], ...], int]:
        """Where what the stage is lost on will be, act by act: on by its step until something stops it, and back, and from which of
        those it begins again. Where it is not known which way it goes, only what it may come to by the next act. With what the clock
        has ``told``, that, and of the things only those that stand where it says nothing: something holds them there."""
        ways = [] if told is None else [(list(told[0]), told[1])]
        for kind, at in self.things:
            if kind in self.rules.alive and kind in self.rules.deadly and self.rules.ways[kind].way is None and (
                    told is None or not all(told[2][place] for place in kind.squares(at))):
                ways.append(self._its_way(kind, at))
        if not ways:
            return (), 0
        begins, round_in = max(first for _frames, first in ways), lcm(*(len(frames) - first for frames, first in ways))
        if round_in > AHEAD:
            # So many acts on they are not all where they were: as far as is looked ahead, and nothing after it.
            ways = [([frames[_in_the_round(number, len(frames), first)] for number in range(AHEAD)] + [frozenset()], AHEAD) for frames, first in ways]
            begins, round_in = AHEAD, 1
        return tuple(frozenset().union(*(frames[_in_the_round(number, len(frames), first)] for frames, first in ways)) for number in range(begins + round_in)), begins

    def _its_way(self, kind: Shape, at: Place) -> tuple[list[frozenset[Place]], int]:
        """Where one that goes about will be, act by act, and from which of those it begins again. One that has stood where it is, now or
        on an earlier try, is to be met there later on too, though it may go at any act."""
        sets_out = None if self.acts_here or (kind, at) in self.seen_going else self.sets_out.get((kind, at))
        step = sets_out or self.came_by.get((kind, at), self.rules.gaits.get(kind))
        frames = [frozenset(kind.squares(at))]
        stands = self.acts_here - self.came_at[kind, at] > 1 if (kind, at) in self.came_at else self.stood_for.get((kind, at), 0) > 1
        if step is None:
            return (frames, 0) if stands else ([*frames, frozenset()], 1)
        if (kind, at) not in self.seen_going and sets_out is None:
            both = {place for way in (step, (-step[0], -step[1])) for place in kind.squares((at[0] + way[0], at[1] + way[1]))}
            return ([*frames, frozenset(both) | frames[0], *frames], 2) if stands else ([*frames, frozenset(both), frozenset()], 2)
        came = [(at, step)]
        while len(came) <= AHEAD:
            let_go: set[Place] = set()
            for _side in range(2):
                to, turns = (at[0] + step[0], at[1] + step[1]), (kind, at, step) in self.turned
                if self._bare(kind, to) and not turns:
                    break
                if not turns and self._bare(kind, to, but_for_hers=True):
                    # Only what she can shove holds it. She comes to be there by shoving that off, and then it comes there too.
                    let_go |= kind.squares(to).keys()
                step = -step[0], -step[1]
            else:
                step = 0, 0
            at = at[0] + step[0], at[1] + step[1]
            if (at, step) in came:
                again = came.index((at, step))
                frames[again] |= let_go
                return frames, again
            came.append((at, step))
            frames.append(frozenset(kind.squares(at)) | let_go)
        return [*frames, frozenset()], len(frames)

    def _see_where_it_turns(self, kind: Shape, was: Place, step: Place, picture: np.ndarray) -> None:
        """Whether one that goes about has turned back there though only bare floor showed ahead of it, before and after, or has gone on after all."""
        self.turned.discard((kind, was, step))
        came = self.came_by.get((kind, was))
        if came is None or came == (0, 0) or step != (-came[0], -came[1]):
            return
        on = was[0] + came[0], was[1] + came[1]
        if self._bare(kind, on) and all(shown[place] == self.ground for shown in (self.picture, picture) for place in kind.squares(on)):
            self.turned.add((kind, was, came))

    def _is_due(self) -> dict[tuple[Shape, Place], frozenset[Place]]:
        """Of what goes about by itself and undoes her, by a step that she has seen, the squares it is to be on after the next act."""
        return {(kind, at): self._comes_next(kind, at) for kind, at in self.things if kind in self.rules.alive and kind in self.rules.deadly
                and ((kind, at) in self.seen_going or (kind, at) in self.sets_out) and self.rules.ways[kind].way is None}

    def _to_go_on(self, due: dict[tuple[Shape, Place], frozenset[Place]]) -> set[tuple[Shape, Place]]:
        """Of what is ``due`` somewhere, what is to be off the place where it is."""
        return {(kind, at) for (kind, at), there in due.items() if (kind, at) in self.seen_going and there.isdisjoint(kind.squares(at))}

    def _how_others_went(self, before: list[tuple[Shape, Place]], was: Place, went: Place, key: str) -> None:
        """What each thing that goes about by itself did at an act that took her from one place to another, held against the ways
        it might go."""
        def by_themselves(things: list[tuple[Shape, Place]]) -> list[tuple[int, Shape, Place]]:
            return [(number, kind, at) for number, (kind, at) in enumerate(things)
                    if kind in self.rules.alive and kind not in self.rules.pushed and kind not in self.rules.carried]

        were, are = by_themselves(before), by_themselves(self.things)
        if self.body is None or [kind for _number, kind, _at in were] != [kind for _number, kind, _at in are]:
            self._drop_a_way()
            return
        for (_was, kind, its), (number, _kind, to) in zip(were, are, strict=True):
            def free(at: Place, kind: Shape = kind) -> bool:
                return self._lets(kind, at) and not self.hers.meets(went, kind, at)

            step, seen, onto = self.rules.step(key) or (0, 0), self.rules.ways[kind], self.rules.others_onto[kind]
            should = its if seen.way is None else seen.way.goes(its, was, went, step, seen.far, free, self.acts_here, key)
            if seen.way is not None and should != to:
                self._drop_a_way()
            if to != its:
                if kind in self.rules.deadly and self.hers.meets(went, kind, its) and self.hers.meets(was, kind, to):
                    self.rules.passes_them = True
                onto.update(dict.fromkeys(self._lies_at(kind, to, number), True))
            if should not in (its, to) and len(met := self._lies_at(kind, should, number)) == 1:
                onto.setdefault(next(iter(met)), False)
            seen.saw(its, to, was, went, step, free, self.acts_here, key)

    def _what_it_was_led_to(self, key: str) -> None:
        """What a thing that goes about by itself came onto as the stage ended, as far as she knows how it goes."""
        step = self.rules.step(key)
        if self.body is None or step is None:
            return
        to = self.at[0] + step[0], self.at[1] + step[1]
        now = self.at if self._stops(self.at, step) else to
        for number, (kind, at) in enumerate(self.things):
            if kind in self.rules.alive and (seen := self.rules.ways[kind]).way is not None:
                def free(to: Place, kind: Shape = kind) -> bool:
                    return self._lets(kind, to) and not self.hers.meets(now, kind, to)

                its = seen.way.goes(at, self.at, now, step, seen.far, free, self.acts_here, key)
                onto = self._coming_onto(key)
                self.led += [one for what in self._lies_at(kind, its, number) if (one := (kind, what, onto)) not in self.led]

    def _lies_at(self, kind: Shape, at: Place, but: int | None = None) -> set[Shape | int]:
        """The kinds of thing and, beside those, the colours that a thing standing there would lie on."""
        rows, columns = self.still.shape
        squares = kind.squares(at).keys()
        under = [one for number, one in enumerate(self.things) if number != but and not squares.isdisjoint(self._all_of_its_place(*one))]
        theirs = {place for other, where in under for place in other.squares(where)}
        colours = {int(self.still[place]) for place in kind.squares(at) if place not in theirs and 0 <= place[0] < rows and 0 <= place[1] < columns}
        return colours - {self.ground} | {other for other, _where in under}

    def _bare(self, kind: Shape, at: Place, but_for_hers: bool = False) -> bool:
        """Whether nothing stands there that keeps a thing out. ``but_for_hers`` leaves out what she can shove or take away."""
        rows, columns = self.still.shape
        moved = set() if but_for_hers else {*self.rules.pushed, *self.rules.carried}
        return all(0 <= down < rows and 0 <= across < columns and self.still[down, across] == self.ground for down, across in kind.squares(at)) and not any(
            other in moved and other != kind and kind.meets(at, other, where) for other, where in self.things)

    def _stops(self, at: Place, way: Place) -> bool:
        """Whether she comes to rest there, going that way, as far as she knows."""
        into = self._into(self.hers, at, way)
        return any(self.rules.opens(colour, self.ground) is False for colour in into) or any(
            self.rules.lets_onto(self.things[number][0]) is False for number in self._on_the_way(self.hers, at, way))

    def _coming_onto(self, key: str) -> frozenset[Shape | int]:
        """What her thing comes onto by the key, as far as she knows its step."""
        step = self.rules.step(key)
        if self.body is None or step is None:
            return frozenset()
        if self.rules.by_look.holds:
            if (known := self.rules.by_look.comes_to(self._her_look(), key)) is None:
                return frozenset()
            look, to = self.rules.by_look.looks[known[1]], (self.at[0] + known[0][0], self.at[1] + known[0][1])
            return frozenset({self.things[number][0] for number in self._on_the_way(look, to, (0, 0))} | self._lies_under(look, to) - {self.ground, EDGE})
        way = self.rules.slides.get(key)
        if way is None and step != (0, 0) and (first := self._under_her((self.at[0] + step[0], self.at[1] + step[1]))) and first <= self.rules.slick:
            # By this key she has not slid yet, and what she comes onto carries on whoever is on it.
            way = step
        if way is not None:
            # On, as far as nothing she knows of stops her, and onto what is there that she does not know to. What she slides over she does not come to.
            at = self.at
            while not self._stops(at, way):
                at = at[0] + way[0], at[1] + way[1]
                onto = {self.things[number][0] for number in self._on_the_way(self.body, at, (0, 0))} | self._lies_under(self.body, at) - {self.ground}
                if onto := onto - self.rules.slick:
                    return frozenset(onto)
                if not self._under_her(at) <= self.rules.slick:
                    break
            return frozenset()
        if self.rules.bears.way is not None:
            to = self._borne_to(self.at, step)
            step = to[0] - self.at[0], to[1] - self.at[1]
        met = {self.things[number][0] for number in self._on_the_way(self.body, self.at, step)}
        met |= {kind for kind, _at in self._is_at(self.body, (self.at[0] + step[0], self.at[1] + step[1]))}
        return frozenset(met | self._into(self.body, self.at, step) - {self.ground, EDGE})

    def _drop_a_way(self, has_gone: bool = False) -> None:
        """Another thing is not where she reckoned with it: a way she was going is dropped. Presses do not hang on that. What she was going
        there for has not changed by it, but where something ``has_gone`` there may be more to be had by something else now."""
        if any(at is not None for _act, at in self.plan):
            self.plan.clear()
            self.still_for = "" if has_gone else self.by

    def _what_there_is(self) -> None:
        """The kinds of thing there are now, how many of each, and how many she has taken: what lies under her is hers if such are taken."""
        there, under = Counter(kind for kind, _at in self.things), self._takes_here()
        self.rules.taken_now = Taken(self.took + under, there - under, frozenset() if self.body is None else self.hers.colours)
        self.rules.opening.there_are(self.rules.taken_now)
        self._suppose_the_like_of_it()

    def _takes_here(self) -> Counter[Shape]:
        """What lies under her, of the kinds that go when she comes onto them."""
        hers = self.body.squares(self.at).keys() if self.body is not None else set()
        return Counter(kind for kind, at in self.things if kind in self.rules.taken and kind.squares(at).keys() <= hers)

    def _suppose_the_like_of_it(self) -> None:
        """What is as something she can take hold of but for its colour is taken for such a thing too, until it has been tried. Where nothing
        else is there that could be the place for the one she knows, it may be just that."""
        rules = self.rules
        carried = [kind for kind in rules.carried if len(kind.colours) == 1 and kind not in rules.supposed]
        there = {kind for kind, _at in self.things}
        for kind in there - rules.carried.keys() - rules.not_so:
            like = next((one for one in carried if one.outline == kind.outline), None)
            if like is not None and any(one.outline != like.outline and one.tall >= like.tall and one.wide >= like.wide for one in there - rules.solid) and len(kind.colours) == 1 and not (kind in rules.pushed or kind in rules.taken or kind in rules.alive or kind in rules.entered):
                rules.carried[kind] = rules.carried[like]
                rules.supposed.add(kind)

    def _but_for_her(self) -> np.ndarray:
        """The picture with what lies under her where she is."""
        shown = self.picture.copy()
        for place in self.hers.squares(self.at):
            if 0 <= place[0] < shown.shape[0] and 0 <= place[1] < shown.shape[1]:
                shown[place] = self.still[place]
        return shown

    def _as_all_else_stands(self) -> bytes:
        """How everything looks but her and what only counts her acts."""
        shown = self._but_for_her()
        shown[self.counts] = 0
        return shown.tobytes()

    def _keep_where_it_took_her(self, key: str, was: Place, stood: bytes) -> None:
        """Where a key took her, everything but her standing as it did and does. One that has taken her elsewhere before is not to be told so."""
        if self.at == was or self._as_all_else_stands() != stood:
            return
        kept = self.has_gone.setdefault(stood, {})
        kept[was, key] = self.at if kept.get((was, key), self.at) == self.at else None

    def _floor_with(self, still: np.ndarray, things: list[tuple[Shape, Place]], numbers: list[int], others: list[int] | None = None) -> tuple[Floor, np.ndarray]:
        """What stands still, with each thing that is not to be moved and none of the ``others`` lying in it, and the same with every
        square in its colour."""
        still = still.astype(np.int32)
        shown = still.copy()
        for kind, at in things:
            hides = [place for place, colour in kind.squares(at).items() if still[place] == colour]
            beneath = self._floor_round(kind, at, still) if hides else self.ground
            for place in hides:
                # What she has seen to lie under a thing is there still, and where she has not it is taken for the floor that lies round it.
                still[place] = beneath
        kinds = {}
        # What is small lies on what is large.
        for number in sorted(range(len(things)), key=lambda number: -len(things[number][0].drawn)):
            kind, at = things[number]
            kinds[THING + number] = kind
            goes_about = (kind in self.rules.alive and kind in self.rules.deadly) or number in (others or ())
            # One that would go along is no place to go onto where it is to stay.
            stays = kind in self.rules.pushed and kind not in self.rules.entered
            for place in kind.squares(at) if number not in numbers and not goes_about else ():
                still[place] = EDGE if stays else THING + number
        looks, swung = still.copy(), {place for piece in self.swings.pieces for place in piece}
        for number, (kind, at) in enumerate(things):
            for place, colour in kind.squares(at).items() if number not in numbers else ():
                # Of what her acts swing a part may be gone for now: the middle of a post, with the gate open.
                looks[place] = shown[place] if place in swung else colour
        return Floor(still, self.hers, self.ground, self.rules, kinds), looks

    def _floor_round(self, kind: Shape, at: Place, still: np.ndarray) -> int:
        """The floor that most of what lies against a thing is: ground, where there is no other."""
        floors = self._other_floors()
        if not floors:
            return self.ground
        own, (rows, columns) = kind.squares(at).keys(), still.shape
        beside = {(down + one, across + two) for down, across in own for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1))} - own
        round_it = Counter(int(still[place]) for place in beside if 0 <= place[0] < rows and 0 <= place[1] < columns and still[place] in floors | {self.ground})
        return max(round_it, key=lambda one: (round_it[one], one == self.ground), default=self.ground)
