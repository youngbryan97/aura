"""Things drawn smaller than the places they lie in, or with a hole in the middle: rings, corners, dots.

LIVE 2026-12-26, games by other people: she stood within the four corners the stage was to end in, or had the dot inside the ring that she
is, and had come to nothing as far as she knew, for no square of the one lay on a square of the other. Another ring that did all that she
did stood still in her plans.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.perception.what_is_drawn_together import LaidAllOver

pytestmark = pytest.mark.unit

STEPS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
SIDE, GROUND, WALL, HERS = 5, 3, 1, 6
FULL = ("#####",) * 5
RING = ("#####", "#...#", "#...#", "#...#", "#####")
SMALL = (".....", ".###.", ".###.", ".###.", ".....")
CORNERS = ("##.##", "#...#", ".....", "#...#", "##.##")


class Places:
    """Small rooms: who is ``@`` goes by the arrow keys, and so does everyone who is ``&``, each until a wall stops it. A stage ends with
    every one of them on a mark."""

    def __init__(self, maps, hers, mark, mark_colour):
        self.maps, self.hers, self.mark, self.colour = [one.split() for one in maps], hers, mark, mark_colour
        self.stage, self.won = 0, False
        self._begin()

    def _begin(self):
        there = {(down, across): what for down, row in enumerate(self.maps[self.stage]) for across, what in enumerate(row)}
        self.walls = {at for at, what in there.items() if what == "#"}
        self.marks = {at for at, what in there.items() if what == "G"}
        self.each = [at for at, what in there.items() if what == "@"] + [at for at, what in there.items() if what == "&"]
        self.size = max(there)

    def draw(self):
        picture = np.full((64, 64), GROUND)
        for places, how, colour in ((self.walls, FULL, WALL), (self.marks, self.mark, self.colour), (self.each, self.hers, HERS)):
            for down, across in places:
                for one, row in enumerate(how):
                    for two, what in enumerate(row):
                        if what == "#":
                            picture[2 + down * SIDE + one, 2 + across * SIDE + two] = colour
        return picture

    def act(self, key):
        step = STEPS.get(key, (0, 0))
        self.each = [at if (to := (at[0] + step[0], at[1] + step[1])) in self.walls else to for at in self.each]
        if set(self.each) <= self.marks:
            self.stage += 1
            self.won = self.stage == len(self.maps)
            if not self.won:
                self._begin()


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
        her.acted(act, world.draw(), world.stage, False)
    return ends, her


ROOM = "########## #........# #.@......# #......G.# #........# ##########"
OTHER = "########## #........# #G.......# #......@.# #........# ##########"


@pytest.mark.parametrize(("hers", "mark", "colour"), [(SMALL, CORNERS, WALL), (SMALL, CORNERS, 9), (RING, SMALL, 0)],
                         ids=["within four corners of the walls' colour", "within four corners", "a ring round a dot"])
def test_she_goes_to_what_lies_round_her_or_within_her(hers, mark, colour):
    ends, _her = _played(Places([ROOM, OTHER], hers, mark, colour), 40)
    assert len(ends) == 2 and ends[0] <= 20
    # What the first stage ended at is what she goes for on the second, by the shortest way.
    assert ends[1] - ends[0] <= 8


def test_another_that_goes_as_she_goes_is_brought_onto_one_while_she_is_on_the_other():
    # The other's room is narrower: it is stopped where she goes on, and then has one more step down to go.
    one = "######## #@.....# #....G.# ######## ######## ######## ######## ########"
    two = "######## #......# #@....G# ######## #.&..### #...G### ######## ########"
    ends, her = _played(Places([one, two], RING, SMALL, 0), 60)
    assert len(ends) == 2, ends
    assert her.world.rules.alive


def test_what_shows_of_a_patterned_floor_inside_a_ring_is_floor():
    tile = np.array([[2, 2, 2, 2, 2], [2, 4, 2, 2, 2], [2, 2, 2, 4, 2], [2, 2, 2, 2, 2], [2, 2, 4, 2, 2]])
    picture = np.tile(tile, (8, 8))
    laid = LaidAllOver()
    laid.begins(picture)
    ring = picture.copy()
    ring[10:15, 15:20] = np.where(np.array([[one == "#" for one in row] for row in RING]), 6, ring[10:15, 15:20])
    plain = laid.as_one(ring)
    assert (plain[11:14, 16:19] == 2).all() and (plain == 6).sum() == 16
    # What lies in the ring otherwise than the floor would is a thing of its own.
    ring[12, 17] = 4 if ring[12, 17] == 2 else 2
    assert (laid.as_one(ring)[11:14, 16:19] == 4).any()


def test_she_is_not_found_where_a_part_of_her_would_lie_beyond_the_picture():
    """All but the last row of what is drawn as she is lies along the edge. She does not take herself to be there and half outside: no act
    of hers could be thought through from such a place."""
    _ends, her = _played(Places([ROOM], FULL, SMALL, 0), 3)
    world = her.world
    rows = world.picture.shape[0]
    picture = np.full_like(world.picture, world.ground)
    picture[rows - 4:, 10:15] = HERS
    assert not world._found(picture, (rows - 4, 10))
