"""A box that covers the whole of a small mark, and one that comes after her from wherever it lies against her.

LIVE 2026-12-26, games by other people: she brought a thing only to what had room for all of it, so that a box was never meant for the dot
it would have covered. A box that clung to her was a thing to be pushed, and what came after her was forgotten at every step.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.how_one_thing_is_brought import BringsOneThing
from core.agency.the_rules_of_a_waiting_world import Shape

pytestmark = pytest.mark.unit

STEPS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
SIDE, GROUND, WALL, HERS, BOX, MARK = 5, 3, 1, 6, 8, 0


class Boxes:
    """Rooms with boxes, ``$``, that she shoves before her, and small marks, ``G``, each of which is to be covered. Where they cling, a box
    beside her goes with her, whichever way she goes, where it has room."""

    def __init__(self, maps, clings=False):
        self.maps, self.clings, self.stage, self.won = [one.split() for one in maps], clings, 0, False
        self._begin()

    def _begin(self):
        there = {(down, across): what for down, row in enumerate(self.maps[self.stage]) for across, what in enumerate(row)}
        self.walls, self.marks, self.boxes = ({at for at, what in there.items() if what == one} for one in "#G$")
        self.at = next(at for at, what in there.items() if what == "@")

    def draw(self):
        picture = np.full((64, 64), GROUND)
        for places, colour, edge in ((self.walls, WALL, 0), (self.marks, MARK, 1), (self.boxes, BOX, 0), ([self.at], HERS, 0)):
            for down, across in places:
                picture[2 + down * SIDE + edge:2 + (down + 1) * SIDE - edge, 2 + across * SIDE + edge:2 + (across + 1) * SIDE - edge] = colour
        return picture

    def act(self, key):
        if key == "restart":
            return self._begin()
        step = STEPS[key]
        to = self.at[0] + step[0], self.at[1] + step[1]
        beyond = to[0] + step[0], to[1] + step[1]
        if to in self.walls or (to in self.boxes and beyond in self.walls | self.boxes):
            return None
        was = self.at
        if to in self.boxes:
            self.boxes = self.boxes - {to} | {beyond}
        self.at = to
        for down, across in STEPS.values() if self.clings else ():
            box = was[0] + down, was[1] + across
            goes = box[0] + step[0], box[1] + step[1]
            if box in self.boxes and box != to and goes not in self.walls | self.boxes:
                self.boxes = self.boxes - {box} | {goes}
        if self.marks <= self.boxes:
            self.stage += 1
            self.won = self.stage == len(self.maps)
            if not self.won:
                self._begin()
        return None


def _played(world, most):
    her, ends = WorldSeenInParts(keys=tuple(STEPS), presses=False), []
    her.see(world.draw(), 0)
    for acts in range(1, most + 1):
        act = her.next()
        if act is None:
            break
        was = world.stage
        world.act(act.key)
        if world.stage != was:
            ends.append(acts)
        if world.won:
            break
        if act.key == "restart":
            her.see(world.draw(), world.stage)
        else:
            her.acted(act, world.draw(), world.stage, False)
    return ends, her


def test_a_box_is_brought_over_a_mark_smaller_than_itself():
    ends, _her = _played(Boxes(["########## #........# #.@..$...# #........# #......G.# #........# ##########",
                                "########## #........# #......G.# #...$....# #.@......# #........# ##########"]), 80)
    assert len(ends) == 2 and ends[1] - ends[0] <= 14


def test_a_box_that_comes_after_her_is_fetched_from_where_no_push_would_bring_it():
    """The box stands against the wall, and there is no way to its other side: it can be led and not pushed."""
    ends, her = _played(Boxes(["########## ########## #.@.G...$# ########## #........# ##########",
                               "########## #........# #.@.....$# #........# #...G....# ##########"], clings=True), 90)
    assert len(ends) == 2 and ends[0] <= 30, ends
    assert any(often > 0 for often in her.world.rules.clings.values())


def test_the_place_for_a_thing_is_within_what_is_larger_or_over_what_is_smaller():
    def block(tall, wide):
        return Shape(tuple(((down, across), 8) for down in range(tall) for across in range(wide)))

    rooms = BringsOneThing._rooms
    assert rooms(block(5, 5), [(block(5, 5), (10, 20))]) == [(10, 10, 20, 20)]
    assert rooms(block(5, 5), [(block(8, 7), (10, 20))]) == [(10, 13, 20, 22)]
    assert rooms(block(5, 5), [(block(3, 3), (11, 21))]) == [(9, 11, 19, 21)]
    # Neither lies wholly within the other.
    assert rooms(block(5, 5), [(block(8, 3), (10, 20))]) == []
