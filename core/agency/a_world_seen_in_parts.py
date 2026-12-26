"""A world that waits, of which she may see only a part at once.

Mostly the picture is the whole place, and she plays in it as it is (core/agency/a_world_that_waits.py). Where the view goes along
with her, or a light does, she notices by her first steps, and from then on plays in the place as she has put it together from what
she has seen (core/perception/what_has_been_seen.py). What she did before she noticed she goes through again in her head, so that
nothing she has found out is lost. What has not been seen yet is a kind of place nothing of hers has met, and she goes to it.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.a_world_that_waits import FINDS_OUT, Act, WorldThatWaits, went_wrong
from core.agency.the_rules_of_a_waiting_world import WAYS, Place, goes
from core.agency.what_her_keys_hang_on import HangsOnWhatShows
from core.agency.what_turns_her_keys import SAME, Turn, WhatTurnsHerKeys, go_by, key_for
from core.agency.which_way_a_key_goes import WhichWayAKeyGoes
from core.perception.a_picture_that_waits import ground_of_the_place, the_place, what_changed
from core.perception.what_has_been_seen import Seen, the_dark, view_went
from core.perception.what_is_drawn_together import AsWholes, DrawnTogether, LaidAllOver, Tile
from core.perception.what_is_laid_in_cells import LaidInCells
from core.perception.what_is_only_trim import STRETCH, OnlyTrim

logger = logging.getLogger("Aura.AWorldSeenInParts")

__all__ = ["WorldSeenInParts"]

#: The most of the picture's side that a view goes at one act.
A_STEP = 0.25
#: How many presses on what does not show now she passes over before she takes there to be nothing left.
PASSED_OVER = 64
#: How many moves into a stage a light that goes with her has shown itself at the latest.
SOON = 8
#: What stands for the whole of what shows, where that has gone and no one thing.
THE_VIEW = "the view"


def _kind(drawn: Mapping[Place, int]) -> tuple[frozenset[int], int]:
    """A thing as it is known again however it is turned: by its colours and how many squares it is of."""
    return frozenset(drawn.values()), len(drawn)


@dataclass
class WorldSeenInParts:
    """Her player, with the whole of a place in her head where only a part of it shows."""

    keys: tuple[str, ...]
    presses: bool = False
    world: WorldThatWaits = field(init=False)
    #: The picture as it shows, and the place it is a part of. None where it is the whole.
    picture: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int16))
    seen: Seen | None = None
    dark: int | None = None
    #: How many pictures' worth of room there is on every side of the first.
    around: int = 0
    stage: int = 0
    #: Who is told of a part of her that failed.
    tells: Callable[[Exception, str], None] = went_wrong
    #: Everything that has come to her: the pictures no act of hers led to, with None for the act.
    came: list[tuple[Act | None, np.ndarray, int, bool]] = field(default_factory=list)
    #: What each of them was for.
    meant: list[tuple[Any, ...] | None] = field(default_factory=list)
    #: The squares she knows only to count, as she last went through it all.
    counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    #: Where the place lies in the picture, stage by stage. What is round it stays where it is, and is no part of what goes.
    lies: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    #: The colours that are one to the eye.
    drawn: DrawnTogether = field(default_factory=DrawnTogether)
    #: What the floor is laid with, stage by stage.
    laid: dict[int, LaidAllOver] = field(default_factory=dict)
    #: The cells that a board is laid in, stage by stage.
    cells: LaidInCells = field(default_factory=LaidInCells)
    #: The small marks a wall is drawn with, stage by stage.
    trim: OnlyTrim = field(default_factory=OnlyTrim)
    #: The patterns a press has done nothing on.
    idle: list[Tile] = field(default_factory=list)
    #: Whether a thing of several colours is one to her where she presses.
    wholes: AsWholes = field(default_factory=AsWholes)
    #: Which way each key goes. In her head a key has the name of the way it goes.
    ways: WhichWayAKeyGoes = field(init=False)
    #: What turns them about as she goes, and how they were turned at each act that has come to her.
    about: WhatTurnsHerKeys = field(default_factory=WhatTurnsHerKeys)
    turned: list[Turn] = field(default_factory=list)
    #: What shows elsewhere that her keys go by.
    hangs: HangsOnWhatShows = field(default_factory=HangsOnWhatShows)

    def __post_init__(self) -> None:
        self.ways = WhichWayAKeyGoes(self.keys)
        self.world = self._a_world(self.keys)

    def _a_world(self, keys: tuple[str, ...]) -> WorldThatWaits:
        world = WorldThatWaits(keys=keys, presses=self.presses)
        world.tells = self.tells
        return world

    def _in_her_head(self, act: Act, turned: Turn) -> Act:
        return Act(go_by(turned, self.ways.named(act.key)), act.at)

    @property
    def why(self) -> str:
        return self.world.why

    @property
    def in_parts(self) -> bool:
        return self.dark is not None or self.around > 0

    def see(self, picture: np.ndarray, stage: int = 0) -> None:
        """A picture come to by no act of hers: the first, or the stage begun again."""
        self.came.append((None, picture, stage, False))
        self.meant.append(None)
        self.turned.append(SAME)
        self.about.begins(len(self.came))
        self._looks_at(picture, stage)
        if not self._as_it_was_drawn(picture, stage):
            self._go_through_it_again()
            return
        if self.presses and len(self.came) == 1:
            pieces = self._in_pieces(picture, stage)
            self.wholes.begins(pieces, ground_of_the_place(pieces))
        self.world.comes_as(picture)
        self._saw(self._as_one(picture, stage), stage)

    def _saw(self, picture: np.ndarray, stage: int) -> None:
        again = self.seen is not None and stage == self.stage
        self.world.board = None if self.in_parts else self.cells.boards.get(stage)
        self.picture, self.stage = picture, stage
        if self.in_parts:
            picture = self._inside(picture, stage)
        if not self.in_parts:
            self.world.see(picture, stage)
        elif again and self.seen is not None:
            self.world.see(self.seen.begin_again(picture), stage)
        else:
            self.seen = Seen.begin(picture, self.dark, self.around)
            self.world.see(self.seen.place.copy(), stage)

    def acted(self, act: Act, picture: np.ndarray, stage: int, over: bool = False) -> None:
        """What came of an act of hers, told as it is in the picture."""
        try:
            self._acted(act, picture, stage, over)
        except Exception as fault:  # noqa: BLE001 - told of, and the picture is taken in as it is
            self.tells(fault, "how the picture is to be read after this act")
            if stage != self.stage or not np.array_equal(read := self._as_one(picture, stage), self.picture):
                self.world.comes_as(picture)
                self._did(self._in_her_head(act, self.turned[-1]), read, stage, over)

    def _acted(self, act: Act, picture: np.ndarray, stage: int, over: bool) -> None:
        self.came.append((act, picture, stage, over))
        self.meant.append(self.world.meant)
        self.turned.append(self.about.now)
        if stage != self.stage:
            self.about.begins(len(self.came))
            self._looks_at(picture, stage)
        if not self._as_it_was_drawn(picture, stage):
            self._go_through_it_again()
            return
        if self.presses and stage == self.stage and len(self.came) > 1 and self.world.body is None and self.world.clearing.rule is None and (
                self.world.by in FINDS_OUT) and self.wholes.told_by(self._in_pieces(self.came[-2][1], stage), self._in_pieces(picture, stage), self.world.ground, self.world.counts):
            logger.info("what presses do is told in fewer changes with things %s", "whole" if self.wholes.on else "in their colours")
            self._go_through_it_again()
            return
        picture = self._as_one(picture, stage)
        if stage == self.stage and not over and self._keys_were_turned(act, picture):
            self.turned[self.about.begun:] = [self.about.now] * (len(self.turned) - self.about.begun)
            # What went at a key while it was turned says nothing of what the key is for.
            self.ways.went.clear()
            self.meant = [None] * len(self.came)
            self._go_through_it_again()
            return
        if stage == self.stage and not over and self.about.now == SAME and self._goes_another_way(act, picture):
            self.meant = [None] * len(self.came)
            self._go_through_it_again()
            return
        act = self._in_her_head(act, self.turned[-1])
        if stage == self.stage and not over and self._shows_a_part(act, picture):
            self._go_through_it_again()
            return
        if stage == self.stage and not over and self._did_nothing_on_a_floor(act):
            self._go_through_it_again()
            return
        same, stood, before = stage == self.stage, (self.world.body, self.world.at), self.picture
        if not same:
            self.hangs.begin()
        open_to_her = self._open_to_her() if same and self.ways.goes and self.about.now == SAME else ()
        self.world.comes_as(self.came[-1][1])
        self._did(act, picture, stage, over)
        if same and self.about.now == SAME and stood == (self.world.body, self.world.at) and self.ways.did_nothing(len(self.came), self.ways.key(act.key), open_to_her):
            logger.info("the keys go other ways than was taken: %s", self.ways.goes)
            self.meant = [None] * len(self.came)
            self._go_through_it_again()
            return
        if same and not over and act.at is None and stood == (self.world.body, self.world.at) and self._stopped_by_a_pattern(act):
            self._go_through_it_again()
            return
        if same and not over and act.at is None and self._hangs_on_another_sign(act, stood, before, picture):
            self.meant = [None] * len(self.came)
            self._go_through_it_again()
            return
        if same and (floor := self._walked_on(self.came[-1][1])) is not None and floor != self.trim.ground[self.stage]:
            logger.info("the floor is %d and not %d", floor, self.trim.ground[self.stage])
            if self._trimmed_otherwise(floor):
                self._go_through_it_again()
                return
        if self._knows_what_counts():
            # What she is in the middle of does not hang on what only counts.
            plan, foreseen, why = self.world.plan, self.world.foreseen, self.world.why
            self._go_through_it_again()
            self.world.plan, self.world.foreseen, self.world.why = plan, foreseen, why

    def _hangs_on_another_sign(self, act: Act, stood: tuple[Any, Place], before: np.ndarray, after: np.ndarray) -> bool:
        """Whether this act has shown that what her keys do hangs on what shows elsewhere, or on something else than was taken."""
        (body, was), at = stood, self.world.at
        if self.in_parts or body is None or body != self.world.body and (self.world.body is not None or body.shows(after, was) < 1.0):
            return False
        if self.world.body is None:
            # She has been lost sight of, and stands where she was: it is the sign that has changed.
            at = was
        went, step = (at[0] - was[0], at[1] - was[1]), self.world.rules.step(act.key)
        if step is not None and went != (0, 0) and not goes(went, step) and self.world.goes_onto_something(body, was, step):
            # What she came onto has taken her on. That says nothing of the key.
            return False
        own = {*body.squares(was), *body.squares(at)}
        return self.hangs.saw(act.key, was, at, own, before, after, self.world.counts)

    def _inside(self, picture: np.ndarray, stage: int) -> np.ndarray:
        """The picture without the frame round the place. What is as thick on every side may be the wall of a room: it
        says that the view stays and that far things are lit, and is left on."""
        if stage not in self.lies:
            tall, wide = picture.shape
            top, left, low, right = the_place(picture)
            beside = np.ones(picture.shape, bool)
            beside[top:low, left:right] = False
            # What is only not lit yet is no frame either.
            all_of_it = top == left == tall - low == wide - right or self.dark is not None and bool((picture[beside] == self.dark).all())
            self.lies[stage] = (0, 0, tall, wide) if all_of_it else (top, left, low, right)
        top, left, low, right = self.lies[stage]
        return picture[top:low, left:right]

    def _looks_at(self, picture: np.ndarray, stage: int) -> None:
        """A stage begins: which colours are one to the eye, and what the floor is laid with. Where she presses, a tile of a floor
        may be one to press, and is left as it is."""
        if stage not in self.laid:
            self.trim.begins(picture, stage, self._walked_on(picture))
            picture = self.trim.without(picture, stage)
            self.cells.begins(picture, stage)
            picture = self.cells.as_cells(picture, stage)
            self.laid[stage] = LaidAllOver()
            before = [tile for laid in self.laid.values() for tile in laid.tiles]
            self.laid[stage].begins(picture, self.presses, self.idle if self.presses else before)
            self.drawn.begins(self.laid[stage].as_one(picture))

    def _walked_on(self, picture: np.ndarray) -> int | None:
        """The colour that has let her in the most, where there is enough of it to be a floor."""
        for colour, _often in self.world.rules.let_in.most_common():
            if not self.world.rules.kept_out[colour] and (picture == colour).mean() >= STRETCH:
                return int(colour)
        return None

    def _trimmed_otherwise(self, floor: int) -> bool:
        """Whether other marks are only trim now that the floor is known."""
        first = next(came for _act, came, one, _over in self.came if one == self.stage)
        before = dict(self.trim.there[self.stage])
        self.trim.begins(first, self.stage, floor)
        if self.trim.there[self.stage] == before:
            return False
        del self.laid[self.stage]
        self._looks_at(first, self.stage)
        return True

    def _begins_anew(self) -> None:
        """What each stage began with is looked at again."""
        for begun in list(self.laid):
            del self.laid[begun]
            self._looks_at(next(came for _act, came, one, _over in self.came if one == begun), begun)

    def _as_it_was_drawn(self, picture: np.ndarray, stage: int) -> bool:
        if not self.trim.holds(picture, stage):
            logger.info("marks on a wall are more than trim: %s", self.trim.does)
            self._begins_anew()
            return False
        picture = self.trim.without(picture, stage)
        if not self.cells.holds(picture, stage):
            logger.info("what is there no longer lies in cells")
            return False
        picture = self.cells.as_cells(picture, stage)
        return self.laid[stage].holds(picture) and self.drawn.holds(self.laid[stage].as_one(picture))

    def _in_pieces(self, picture: np.ndarray, stage: int) -> np.ndarray:
        if stage not in self.laid:
            return picture
        return self.drawn.as_one(self.laid[stage].as_one(self.cells.as_cells(self.trim.without(picture, stage), stage)))

    def _as_one(self, picture: np.ndarray, stage: int) -> np.ndarray:
        pieces = self._in_pieces(picture, stage)
        return self.wholes.seen(pieces, ground_of_the_place(pieces), self.counts) if self.wholes.on else pieces

    def _knows_what_counts(self) -> bool:
        """Whether she has found a bar that counts since she last went through it all. What it did while she did not know it for one
        has been put down to what she did, and that is no longer to be believed."""
        now = self.world.counts
        if self.in_parts:
            return False
        new = self.counts.shape != now.shape or bool((now & ~self.counts).any())
        if new and now.any():
            self.counts = now.copy() if self.counts.shape != now.shape else now | self.counts
            return True
        return False

    def _stopped_by_a_pattern(self, act: Act) -> bool:
        """Whether she was kept out by what she took for a mark that a floor is laid with."""
        world = self.world
        if self.in_parts or world.body is None or not self.laid[self.stage].tiles or (step := world.rules.step(act.key)) is None or step == (0, 0):
            return False
        top, left, _low, _right = self.lies[self.stage]
        hers = world.body.squares(world.at)
        before = self.came[-2][1]
        onto = [(down + step[0] + top, across + step[1] + left) for down, across in hers if (down + step[0], across + step[1]) not in hers]
        onto = [(down, across) for down, across in onto if 0 <= down < before.shape[0] and 0 <= across < before.shape[1]]
        if not self.laid[self.stage].kept_her_out(onto, before):
            return False
        logger.info("what kept her out is no mark on a floor")
        return True

    def _did_nothing_on_a_floor(self, act: Act) -> bool:
        """Whether this press was the first on a pattern that is laid all over, and has changed nothing of it."""
        if act.at is None or self.in_parts or not self.laid[self.stage].perhaps:
            return False
        tile = self.laid[self.stage].did_nothing(act.at, self.came[-2][1], self.came[-1][1])
        if tile is None:
            return False
        logger.info("a press on a floor laid with %s does nothing: it is one to her", sorted(set(tile.colours)))
        self.idle.append(tile)
        return True

    def _goes_another_way(self, act: Act, picture: np.ndarray) -> bool:
        """Whether this act has shown that the keys are for other ways than she took them to be for."""
        if act.at is not None or picture.shape != self.picture.shape or self.ways.known(self.world.body is not None):
            return False
        before, now = self._inside(self.picture, self.stage), self._inside(picture, self.stage)
        view = view_went(before, now, [step for way in WAYS for step in self._steps(way)])
        went: list[tuple[Any, Place]] = [(THE_VIEW, view)] if view is not None else [
            (_kind(thing.drawn), thing.by) for thing in what_changed(before, now, ground=self.world.ground).went]
        otherwise, body = self.ways.saw(act.key, went), self.world.body
        by_themselves = [kind for kind in self.ways.by_themselves() if isinstance(kind, tuple)]
        if otherwise:
            logger.info("the keys go other ways than they are named: %s", self.ways.goes)
        # The most of a thing may be one that has gone by itself.
        return otherwise or (body is not None and any(colours <= body.colours and len(body.drawn) <= 2 * many <= 2 * len(body.drawn)
                                                      for colours, many in by_themselves))

    def _keys_were_turned(self, act: Act, picture: np.ndarray) -> bool:
        """Whether this act has shown that something she came onto has turned the keys about."""
        world, key = self.world, self.ways.named(act.key)
        if self.in_parts or world.body is None or key not in WAYS or picture.shape != self.picture.shape or self.ways.goes and not self.ways.known(True):
            return False
        meant, hers = go_by(self.about.now, key), world.body.squares(world.at)
        if (step := world.rules.step(meant)) is None or not world.rules.steps.get(meant) or world.rules.bears.way is not None:
            return False
        went = next((thing.by for thing in what_changed(self.picture, picture, ground=world.ground).went if thing.drawn.keys() == hers.keys()), None)
        if went is None or (way := next((name for name, one in WAYS.items() if goes(went, one)), None)) is None \
                or abs(went[0]) + abs(went[1]) != abs(step[0]) + abs(step[1]):
            return False
        onto = [int(self.picture[place]) for place in world.body.squares((world.at[0] + went[0], world.at[1] + went[1])) if place not in hers]
        turned = self.about.saw(len(self.came) - 1, key, way, bytes(str(onto), "ascii") if set(onto) != {world.ground} else None, meant in self._open_to_her())
        if turned:
            logger.info("the keys have been turned about: %s", self.about.now)
        return turned

    def _open_to_her(self) -> list[str]:
        """The ways that nothing keeps her from: what she would come onto there is of colours that have let her in."""
        world = self.world
        if world.body is None or not (seen := [abs(step[0]) + abs(step[1]) for key in WAYS if (step := world.rules.step(key))]):
            return []
        hers, free = world.body.squares(world.at), []
        for name, (down, across) in WAYS.items():
            onto = [(place[0] + down * by, place[1] + across * by) for place in hers for by in range(1, max(seen) + 1)]
            if all(0 <= at[0] < world.picture.shape[0] and 0 <= at[1] < world.picture.shape[1]
                   and world.rules.opens(int(world.picture[at]), world.ground) for at in onto if at not in hers):
                free.append(name)
        return free

    def _steps(self, key: str) -> list[Place]:
        """The steps a view or a light goes at a key that is named for a way."""
        way = WAYS.get(key)
        far = int(A_STEP * min(self._inside(self.picture, self.stage).shape))
        return [] if way is None else [(way[0] * by, way[1] * by) for by in range(1, far + 1)]

    def _shows_a_part(self, act: Act, picture: np.ndarray) -> bool:
        """Whether this act has shown that she sees less than the whole, or that the place is larger than she had room for."""
        if act.at is not None or picture.shape != self.picture.shape:
            return False
        steps = self._steps(act.key)
        before, picture = self._inside(self.picture, self.stage), self._inside(picture, self.stage)
        if self.world.growing.is_all_that_went(before, picture, self.world.counts):
            return False
        went = view_went(before, picture, steps)
        if went is not None:
            if self.around and self.seen is not None and not self.seen.leaves(went):
                return False
            self.around += 1
            logger.info("the view goes along with her, by %s at %s", went, act.key)
            return True
        if self.dark is None and not self.around and self._gone_about() < SOON and (dark := the_dark(before, picture, steps, self._her_own(before))) is not None:
            self.dark = dark
            logger.info("only what is near her is lit: the dark is of colour %s", dark)
            return True
        return False

    def _her_own(self, before: np.ndarray) -> np.ndarray | None:
        """The squares inside the frame that her figure was on, where she knows it."""
        if self.world.body is None or self.in_parts:
            return None
        top, left, _low, _right = self.lies[self.stage]
        own = np.zeros(before.shape, bool)
        for down, across in self.world.body.squares(self.world.at):
            if 0 <= down - top < own.shape[0] and 0 <= across - left < own.shape[1]:
                own[down - top, across - left] = True
        return own

    def _gone_about(self) -> int:
        """How often a key for a way has changed what shows, on this stage. A light she carries goes with her from the first."""
        gone, last = 0, None
        for act, picture, stage, _over in self.came:
            if last is not None and stage == self.stage and act is not None and self.ways.named(act.key) in WAYS and picture.shape == last.shape and (picture != last).any():
                gone += 1
            last = picture if stage == self.stage else None
        return gone

    def _go_through_it_again(self) -> None:
        """Everything that has come to her, taken in once more as parts of a larger place."""
        known = self.world.her_steps.ways
        self.world, self.seen = self._a_world(tuple(self.ways.named(key) for key in self.keys)), None
        self.world.counts = np.zeros((0, 0), bool) if self.in_parts else self.counts.copy()
        self.world.her_steps.ways |= known
        self.world.not_hers = self.ways.by_themselves()
        self.world.rules.by_look.sign_at = self.hangs.at
        for (act, picture, stage, over), meant, turned in zip(self.came, self.meant, self.turned, strict=True):
            self.world.comes_as(picture)
            picture = self._as_one(picture, stage)
            if act is None:
                self._saw(picture, stage)
            else:
                act = self._in_her_head(act, turned)
                self.world.has_done(act)
                if meant is not None:
                    self.world.meant = meant
                self._did(act, picture, stage, over)

    def _did(self, act: Act, picture: np.ndarray, stage: int, over: bool) -> None:
        self.world.board = None if self.in_parts else self.cells.boards.get(stage)
        if not self.in_parts:
            self.world.acted(act, picture, stage, over)
        elif stage != self.stage or self.seen is None:
            self.seen = Seen.begin(self._inside(picture, stage), self.dark, self.around)
            self.world.acted(self._in_the_place(act), self.seen.place.copy(), stage, over)
        else:
            inside = self._in_the_place(act)
            before, now = self._inside(self.picture, stage), self._inside(picture, stage)
            went = view_went(before, now, self._steps(act.key)) if self.around and act.at is None else None
            if went is not None and self.seen.leaves(went):
                went = None
            if went is not None:
                self.seen.stays_put(before, now, went)
            whole = self.seen.look(now, went or (0, 0))
            self.world.comes_into_view(whole)
            self.world.acted(inside, whole, stage, over)
        self.picture, self.stage = picture, stage

    def _in_the_place(self, act: Act) -> Act:
        if act.at is None or self.seen is None:
            return act
        top, left, _low, _right = self.lies[self.stage]
        return Act(act.key, self.seen.in_the_place((act.at[0] - top, act.at[1] - left)))

    def next(self) -> Act | None:
        """What she does next, told as it is in the picture."""
        for _passed in range(PASSED_OVER):
            act = self.world.next()
            if act is None or act.at is None or not self.in_parts or self.seen is None:
                return None if act is None else Act(self.ways.key(key_for(self.about.now, act.key)), act.at)
            at = self.seen.on_the_picture(act.at)
            if at is not None:
                top, left, _low, _right = self.lies[self.stage]
                return Act(act.key, (at[0] + top, at[1] + left))
            self.world.cannot(act)
        return None
