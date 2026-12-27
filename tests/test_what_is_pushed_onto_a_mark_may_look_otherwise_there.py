"""A box that is drawn in another colour once it is on its mark was pushed there, the first time she pushes anything too.

Seen on 27 December 2026 in somebody else's puzzle: her first push of all put a box on its mark, where it is drawn in another
colour. She took it to have gone as she came onto it, and went after the rest of the boxes to come onto them as well.
"""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.what_is_there import Act
from tests.fixtures.worlds_that_wait import GROUND, MARK, OTHER, THING, Push, Waits

pytestmark = pytest.mark.unit


class Lit(Push):
    """Boxes with nothing in their middle, which light up on their marks."""

    maps = ("######### #..@.bm.# #.......# #..b..m.# #.......# #########",)

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("m"):
            self.put(picture, cell, MARK, 1)
        for cell in self.boxes:
            self.put(picture, cell, OTHER if cell in self.where("m") else THING)
            self.put(picture, cell, GROUND, 1)
        Waits.over_it(self, picture)


def _after(world: Waits, *keys: str) -> WorldSeenInParts:
    her = WorldSeenInParts(keys=world.keys, presses=False)
    her.see(world.draw(), 0)
    for key in keys:
        world.act(key)
        her.acted(Act(key), world.draw(), world.stage, False)
    return her


def test_the_first_thing_she_pushes_was_pushed_though_it_looks_otherwise_where_it_came() -> None:
    known = _after(Lit(), "left", "right", "right", "right").world
    box, lit = ({kind for kind in known.rules.pushed if colour in kind.colours} for colour in (THING, OTHER))
    assert len(box) == len(lit) == 1
    assert not known.rules.entered & (box | lit)
    assert not known.rules.solid & (box | lit)


def test_the_mark_it_hides_was_not_changed_from_afar() -> None:
    assert not _after(Lit(), "left", "right", "right", "right").world.swings.pieces


def test_it_goes_on_being_the_same_box_as_it_leaves_the_mark() -> None:
    known = _after(Lit(), "left", "right", "right", "right", "right").world
    # One step beyond the mark, which lies in the seventh cell of four squares.
    assert (4, 28) in {at for kind, at in known.things if kind in known.rules.pushed}
