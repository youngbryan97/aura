"""What each press sent where, and what follows from that for the next."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from math import ceil, floor
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import (
    Place,
    Shape,
    the_same_in_other_colours,
    the_same_painted_anew,
)
from core.agency.what_it_hangs_on import carried_by
from core.agency.what_two_alike_become import Becoming
from core.perception.a_picture_that_waits import Change, Patch, Together, patches

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["Goer", "SeesWhatPressesSend"]

#: How far from the press a thing's middle may come to rest and still have gone to it.
ON_IT = 2.0
#: The most of the picture one can be.
LARGEST = 0.125
#: How much of two outlines has to be one for them to be the same thing's.
SAME = 0.6
#: By how much two goes may differ in the share and still be of one share, for things are drawn on whole squares.
ANOTHER_SHARE = 0.1
#: How much of a thing has to show for it to stand where it is looked for.
SHOWS = 0.8
#: The fewest squares of a thing that is followed. Less is a dot of a line that was drawn anew.
SMALLEST = 4


@dataclass(eq=False)
class Goer:
    """A thing that goes when she presses: how it has looked, where it is, and how far it goes of the way the pulled one goes."""

    looks: list[Shape]
    at: Place
    share: float = 1.0
    #: The furthest it came from, and the nearest it did not come from, counted from its edge.
    came_from: float = 0.0
    stayed_from: float = float("inf")
    #: Whether it has gone to a press itself, and not only along with one that did.
    pulled: bool = False
    #: Taken to go because it is made like one that does.
    supposed: bool = False
    #: How often it has gone, those like it on the stages before too, and whether this one has.
    times: int = 0
    gone: bool = False
    #: How far it has gone along, and how far the pulled one went, one by the other: over many goes the share comes out true.
    along: float = 0.0
    pulls: float = 0.0
    #: Those it has gone along with, and those that went while it stayed.
    along_with: set[Goer] = field(default_factory=set)
    stays_from: set[Goer] = field(default_factory=set)

    @property
    def middle(self) -> tuple[float, float]:
        return self.at[0] + (self.looks[0].tall - 1) / 2, self.at[1] + (self.looks[0].wide - 1) / 2

    def off(self, place: tuple[float, float]) -> float:
        """How far the place is from its edge. A big thing is reached from further off than a small one, by its middle."""
        down = max(self.at[0] - place[0], place[0] - self.at[0] - self.looks[0].tall + 1, 0.0)
        across = max(self.at[1] - place[1], place[1] - self.at[1] - self.looks[0].wide + 1, 0.0)
        return float(np.hypot(down, across))

    @property
    def outline(self) -> frozenset[Place]:
        return frozenset(place for place, _colour in self.looks[0].drawn)

    @property
    def squares(self) -> set[Place]:
        return {(self.at[0] + down, self.at[1] + across) for down, across in self.outline}

    def lies_at(self, place: Place) -> bool:
        """Whether the place is within the box round it."""
        return 0 <= place[0] - self.at[0] < self.looks[0].tall and 0 <= place[1] - self.at[1] < self.looks[0].wide

    def stands(self, picture: np.ndarray) -> bool:
        return any(look.shows(picture, self.at) >= SHOWS for look in self.looks)


def was_on(goer: Goer, step: tuple[float, float], place: Place) -> bool:
    """Whether it lay on the place before it went the step."""
    return goer.lies_at((round(place[0] + step[0]), round(place[1] + step[1])))


def _alone(together: Together, before: np.ndarray, after: np.ndarray, ground: int) -> bool:
    """Whether what went has nothing but ground round it, where it was and where it is now. A dot of a line drawn anew has not."""
    own = set(together.drawn)
    for picture, (down, across) in ((before, (0, 0)), (after, together.by)):
        around = {(y + dy, x + dx) for y, x in own for dy in (-1, 0, 1) for dx in (-1, 0, 1)} - own
        if any(picture[y + down, x + across] != ground for y, x in around if 0 <= y + down < picture.shape[0] and 0 <= x + across < picture.shape[1]):
            return False
    return True


def _far(one: tuple[float, float], two: tuple[float, float]) -> float:
    return float(np.hypot(one[0] - two[0], one[1] - two[1]))


@dataclass
class SeesWhatPressesSend:
    """What each press sent where, and what follows from that for the next."""

    goers: list[Goer] = field(default_factory=list)
    #: The one that went to her press last, and the one she pressed on last.
    last: Goer | None = None
    taken: Goer | None = None
    #: Whether one that was not pressed on first has ever gone.
    goes_untaken: bool | None = None
    #: The colours one that goes has come to rest on, and those it was pressed to and did not go to.
    rests_on: Counter[Any] = field(default_factory=Counter)
    kept_off: Counter[Any] = field(default_factory=Counter)
    #: The colours that what is carried along has come to rest on, and those it may not.
    carried_onto: set[int] = field(default_factory=set)
    carried_off: set[int] = field(default_factory=set)
    #: Where one of them did not come to rest on this stage, whatever lies there.
    not_there: set[tuple[Goer, Place]] = field(default_factory=set)
    #: Which one she takes and where she puts it, one after another, to bring what they carry to its place.
    way: list[tuple[Goer, Place]] = field(default_factory=list)
    #: The kinds of place one has been put on, and what the picture was made of as this stage began.
    landings: Counter[Any] = field(default_factory=Counter)
    first: list[Patch] = field(default_factory=list)
    #: Whether every such place has the thing that belongs there, what that is by what is shown, and what it has turned out not to be.
    filled: bool = False
    arranged: frozenset[Any] = frozenset()
    refused: set[frozenset[Any]] = field(default_factory=set)
    #: Whether nothing has been pressed yet since the stage began, so that all still stands where it was laid out.
    fresh: bool = True
    #: Where the things that go lay then.
    laid: list[Place] = field(default_factory=list)
    #: Where a press changed nothing, with the colour there, and the looks of things that turned out to be no more than drawn.
    quiet: set[tuple[Place, int]] = field(default_factory=set)
    drawn_only: set[Shape] = field(default_factory=set)
    #: The colours a press on which moved nothing.
    moved_nothing: Counter[Any] = field(default_factory=Counter)
    given_up: set[tuple[Goer, Place]] = field(default_factory=set)
    going: tuple[Goer, Place] | None = None
    nearest: float = float("inf")
    stuck: int = 0
    #: Whether her last press was only to take hold of one, and what she knew when she last looked how near it had come.
    took: bool = False
    learned: tuple[Any, ...] = ()
    #: Where she pressed last.
    pressed_on: Place | None = None
    #: The things she has pressed beside.
    beside: Counter[Any] = field(default_factory=Counter)
    #: What comes of bringing two alike together, and the colours of the places a stage ended at when something was brought there.
    becoming: Becoming = field(default_factory=Becoming)
    #: What did not come though others have come from as far, by its look and its place: it is drawn there and does not go.
    fast: set[tuple[Shape, Place]] = field(default_factory=set)
    #: From how far a thing has come to a press, in all stages, the nearest from which one did not, and whether there is such an end.
    came_from: float = 0.0
    stayed_from: float = float("inf")
    not_from_everywhere: bool = False
    ended_on: Counter[Any] = field(default_factory=Counter)
    #: The stage as it was laid out, its ground, and where she meant the last thing to come.
    laid_out: np.ndarray | None = None
    ground: int = 0
    aimed: Place = (0, 0)

    def begin(self, picture: np.ndarray, ground: int, ended: bool = False) -> None:
        """A new stage, begun because the last one has ended or begun again. What went before is known by its look."""
        if ended and self.going is not None and self.laid_out is not None:
            goer = self.going[0]
            down, across = self.aimed if goer.share == 1.0 else (round(self.going[1][0]), round(self.going[1][1]))
            under = {(down + own[0] - (goer.looks[0].tall - 1) // 2, across + own[1] - (goer.looks[0].wide - 1) // 2) for own in goer.outline}
            rows, columns = self.laid_out.shape
            self.ended_on.update({int(self.laid_out[place]) for place in under if 0 <= place[0] < rows and 0 <= place[1] < columns} - {self.ground})
        self.laid_out, self.ground = picture.copy(), ground
        self.becoming.begin(ended)
        self.last = self.taken = self.going = self.pressed_on = None
        self.refused.clear()
        self.way.clear()
        self.not_there.clear()
        self.fresh = True
        self.given_up.clear()
        self.first = patches(picture)
        self.quiet.clear()
        found: dict[Place, Goer] = {}
        # One that only went by the way, at no press of hers and by no share of another's, says nothing of a new stage.
        for goer in [goer for goer in self.goers if not goer.supposed and (goer.pulled or goer.share < 1) and not self._stands_fast(goer)]:
            for look in goer.looks:
                for at in look.alone(picture):
                    found.setdefault(at, Goer([look], at, goer.share, goer.came_from, goer.stayed_from, goer.pulled, times=goer.times))
            # None of it here in colours it has had: what is made like it goes as it did, as far as she knows.
            if not any(look.alone(picture) for look in goer.looks):
                for look, at in (*the_same_in_other_colours(goer.looks[0], picture, ground), *the_same_painted_anew(goer.looks[0], picture, ground)):
                    found.setdefault(at, Goer([look], at, goer.share, goer.came_from, goer.stayed_from, goer.pulled, supposed=True, times=goer.times))
        self.goers = [goer for goer in found.values() if not self._stands_fast(goer)]
        bodies, feet = [goer for goer in self.goers if goer.share < 1], [goer for goer in self.goers if goer.pulled]
        for body, own in zip(bodies, carried_by([body.middle for body in bodies], [foot.middle for foot in feet]) or (), strict=False):
            body.share, body.along_with = 1 / len(own), {feet[number] for number in own}

    def _stands_fast(self, goer: Goer) -> bool:
        return any((look, goer.at) in self.fast for look in goer.looks)

    # what a press did

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, change: Change, ground: int) -> bool:
        """What came of a press. True where something went."""
        made = [Goer([look], place, pulled=True) for look, place in self.becoming.saw(before, after, ground)]
        on = min((goer for goer in self.goers if goer.lies_at(at)), key=lambda goer: len(goer.outline), default=None)
        pressed_on, self.pressed_on = self.pressed_on, at
        if not change:
            self.quiet.add((at, int(before[at])))
        was = {goer: goer.middle for goer in self.goers}
        for together in change.went:
            many, (look, came_of) = len(together.drawn), Shape.of(together.drawn)
            if (came_of[0] + together.by[0], came_of[1] + together.by[1]) in {new.at for new in made}:
                # One went from where this was and another was made there: this has not come so far.
                continue
            if many <= LARGEST * before.size and (many >= SMALLEST or _alone(together, before, after, ground)):
                self._follow(look, came_of, together.by, was)
        # What changed colour where it is went nowhere, though another that looks as it did may stand elsewhere now.
        in_place = {(int(down), int(across)) for one, _two in change.coloured for down, across in zip(*one.places, strict=True)}
        for goer in self.goers:
            if goer.at not in {other.at for other in self.goers if other is not goer} and len(goer.squares & in_place) >= len(goer.squares) / 2:
                self._looks_otherwise(goer, after, ground)
        self._look_for_the_rest(was, at, after, ground, {new.at for new in made})
        self.goers = [goer for goer in self.goers if goer.stands(after)]
        went = {goer: step for goer in self.goers if (step := (goer.middle[0] - was[goer][0], goer.middle[1] - was[goer][1])) != (0, 0)}
        for goer in went:
            goer.gone = True
            # One that goes, and did not come to a press before, was too far from that one.
            self.not_from_everywhere |= goer.pulled and goer.stayed_from < float("inf")
        # Where what she pressed on is still there, a ring or a frame that is drawn round it marks it, and is no thing that went.
        marked = before[at] == after[at] and before[at] != ground
        there = [] if marked else [goer for goer in went if _far(goer.middle, at) <= ON_IT and goer.lies_at(at)]
        if there:
            self._learn(max(there, key=lambda goer: len(goer.outline)), went, was, at, before, pressed_on)
        elif on is None and self.going is not None and self.going[0] in self.goers and not went:
            held = self.taken if self.taken in self.goers else self.last
            goer = held if held is not None and self.going[0].share < 1 and held in self.goers else self.going[0]
            # It did not come: it may not go onto that colour, or, where it has gone onto it before, that was too far, or it was
            # what it carries that may not rest where that would have come. Where things do not come from everywhere, and this was
            # further than any has come from, it was the distance.
            self.way.clear()
            too_far = self.not_from_everywhere and goer.off(at) > self.came_from
            if self._a_carried_one_may_not(goer, at, before, ground):
                pass
            elif before[at] == ground or self.rests_on[int(before[at])] or goer.off(at) <= goer.came_from or too_far:
                goer.stayed_from = min(goer.stayed_from, goer.off(at))
                self.not_from_everywhere |= goer.gone and bool(before[at] == ground)
                if goer.pulled and goer.stayed_from > self.came_from:
                    self.stayed_from = min(self.stayed_from, goer.stayed_from)
                elif goer.pulled and not goer.gone and self.not_from_everywhere and goer.off(at) <= self.came_from - 0.99:
                    self.fast.update((look, goer.at) for look in goer.looks)
            else:
                self.kept_off[int(before[at])] += 1
        for new in made:
            new.came_from, new.stayed_from = self.came_from, self.stayed_from
        self.goers += [new for new in made if new.at not in {goer.at for goer in self.goers}]
        if not went:
            self.moved_nothing[int(before[at])] += 1
        self.taken = on
        return bool(went)

    def _a_carried_one_may_not(self, puller: Goer, at: Place, before: np.ndarray, ground: int) -> bool:
        """Whether something that goes along would have come to rest on what it has never rested on."""
        rows, columns = before.shape
        barred = False
        for goer in self.goers:
            if goer.share >= 1 or puller not in goer.along_with and goer.along_with:
                continue
            known = self.carried_onto | {ground} | {colour for other in self.goers for look in other.looks for colour in look.colours}
            down, across = (at[0] - puller.middle[0]) * goer.share, (at[1] - puller.middle[1]) * goer.share
            # Halfway between two places it may be drawn at either.
            for step in {(one, two) for one in (floor(down), ceil(down)) for two in (floor(across), ceil(across))} if self.rests_on[int(before[at])] else ():
                onto = {int(before[place]) for own in goer.squares if 0 <= (place := (own[0] + step[0], own[1] + step[1]))[0] < rows and 0 <= place[1] < columns}
                if strange := onto - known:
                    self.carried_off |= strange
                    self.not_there.add((goer, (round(goer.middle[0]) + step[0], round(goer.middle[1]) + step[1])))
                    barred = True
        return barred

    def _look_for_the_rest(self, was: dict[Goer, tuple[float, float]], at: Place, after: np.ndarray, ground: int, made: set[Place]) -> None:
        """Where each thing that goes is now: where it was, if it shows there, or at the place left over that is nearest the press.
        What was ``made`` by the act has come from nowhere."""
        there = {goer.at for goer in self.goers if goer.stands(after)} | made
        lost = [goer for goer in self.goers if not goer.stands(after)]
        for goer in lost:
            # Alone if it can be, or else over or against something of its own colour, and then no further off than it could have gone.
            places = [place for look in goer.looks for place in look.alone(after) if place not in there] or [
                place for look in goer.looks for place in look.found(after) if place not in there and _far(place, goer.at) <= _far(at, was[goer])]
            if places:
                goer.at = min(places, key=lambda place: _far(place, at if goer.pulled else goer.at))
                there.add(goer.at)
            else:
                self._looks_otherwise(goer, after, ground)

    def _learn(self, pulled: Goer, went: dict[Goer, tuple[float, float]], was: dict[Goer, tuple[float, float]], at: Place, before: np.ndarray,
               pressed_on: Place | None) -> None:
        pulled.share, pulled.supposed, pulled.pulled = 1.0, False, True
        pulled.came_from = max(pulled.came_from, pulled.off((at[0] + went[pulled][0], at[1] + went[pulled][1])))
        self.came_from = max(self.came_from, pulled.came_from)
        if self.stayed_from <= self.came_from:
            self.stayed_from = float("inf")
        self.rests_on[int(before[at])] += 1
        under = next((patch for patch in patches(before, [int(before[at])]) if at in set(zip(*patch.places, strict=True))), None)
        if under is not None and under.size <= len(pulled.outline) and not was_on(pulled, went[pulled], at):
            self.landings[under.kind] += 1
        step = went[pulled]
        if pressed_on is None or (pressed_on[0] + step[0], pressed_on[1] + step[1]) not in pulled.squares and not pulled.lies_at((pressed_on[0] + round(step[0]), pressed_on[1] + round(step[1]))):
            self.goes_untaken = True
        elif self.goes_untaken is None:
            self.goes_untaken = False
        self.last = pulled
        lead = went[pulled]
        length = lead[0] ** 2 + lead[1] ** 2
        for goer, step in went.items():
            share = (step[0] * lead[0] + step[1] * lead[1]) / length
            if goer is not pulled and 0.05 < share < 0.95:
                if abs(share - goer.share) > ANOTHER_SHARE:
                    goer.along = goer.pulls = 0.0
                goer.along, goer.pulls = goer.along + share * length, goer.pulls + length
                goer.share, goer.pulled, goer.supposed = goer.along / goer.pulls, False, False
                self.carried_onto |= {int(before[place]) for place in goer.squares}
                goer.along_with.add(pulled)
                goer.stays_from.discard(pulled)
        for goer in self.goers:
            if goer.share < 1 and goer not in went:
                goer.stays_from.add(pulled)

    def _follow(self, look: Shape, at: Place, by: Place, was: dict[Goer, tuple[float, float]]) -> None:
        """A thing seen to go: one she knows, or one to know from now on."""
        squares = look.squares(at).keys()
        known = max(self.goers, default=None,
                    key=lambda goer: len(goer.squares & squares) / max(len(goer.squares), len(squares)))
        if known is not None and len(known.squares & squares) < SAME * max(len(known.squares), len(squares)):
            known = None
        if known is None:
            known = Goer([look], at)
            self.goers.append(known)
            was[known] = known.middle
            logger.info("a thing of %d squares went %s at a press", len(look.drawn), by)
        elif look not in known.looks and frozenset(place for place, _ in look.drawn) == known.outline:
            known.looks.append(look)
        known.at = known.at[0] + by[0], known.at[1] + by[1]
        known.times += 1

    @staticmethod
    def _looks_otherwise(goer: Goer, picture: np.ndarray, ground: int) -> None:
        """It is found nowhere: where its outline still stands in place it has another look now."""
        rows, columns = picture.shape
        if all(0 <= down < rows and 0 <= across < columns for down, across in goer.squares):
            look, _at = Shape.of({place: int(picture[place]) for place in goer.squares})
            if len(look.colours) == len(goer.looks[0].colours) and look.colours != {ground}:
                goer.looks = [*(known for known in goer.looks if known != look), look]

    def let_be(self) -> None:
        """What she is after comes to nothing."""
        if self.going is not None:
            self.given_up.add(self.going)
            self.going = None
