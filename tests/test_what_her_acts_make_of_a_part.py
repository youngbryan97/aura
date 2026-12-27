"""A part of the picture that is to look as it is shown to: what an act makes of it, by how the rest stands, and what follows from that."""
from __future__ import annotations

import numpy as np
import pytest

from core.agency.what_is_made_of_a_part import MadeOfAPart

pytestmark = pytest.mark.unit

BOX = (4, 4, 4, 4)
NONE = np.zeros((12, 12), bool)
#: Where the small picture of it would hang: outside what the tests draw.
HANGS = (0, 0, 1, 1)
RED, BLUE, PLAIN = 5, 6, 1
UPPER, LOWER, LEFT = np.s_[:2, :], np.s_[2:, :], np.s_[:, :2]


def _picture(part, pot_at="top", dipped=RED):
    """A square that is painted, and a pot above it, below it or at its left."""
    picture = np.zeros((12, 12), np.int16)
    picture[4:8, 4:8] = part
    picture[{"top": np.s_[1:3, 4:8], "low": np.s_[9:11, 4:8], "left": np.s_[4:8, 1:3]}[pot_at]] = dipped
    return picture


def _part(*painted):
    part = np.full((4, 4), PLAIN, np.int16)
    for where, colour in painted:
        part[where] = colour
    return part


class _Pot:
    """She pours, goes about and dips, and each act is told as her player tells it."""

    halves = {"top": UPPER, "low": LOWER, "left": LEFT}

    def __init__(self):
        self.made, self.part, self.at, self.dipped = MadeOfAPart(), _part(), "top", RED

    def now(self):
        return _picture(self.part, self.at, self.dipped)

    def _told(self, doing, before):
        self.made.saw(doing, before, self.now())

    def pours(self):
        before, self.part = self.now(), self.part.copy()
        self.part[self.halves[self.at]] = self.dipped
        self._told(("act", None), before)

    def goes(self, key, to):
        before, self.at = self.now(), to
        self._told((key, None), before)

    def dips(self, colour):
        before, self.dipped = self.now(), colour
        self._told(("press", (11, colour)), before)

    def follows(self, meant, most=12):
        """What she does until nothing more is to be done, and what the part looks like then."""
        did = []
        while (doing := self.made.next(self.now(), NONE, [(BOX, meant, HANGS)])) is not None and len(did) < most:
            did.append(doing)
            if doing[0] == "act":
                self.pours()
            elif doing[0] == "press":
                self.dips(doing[1][1])
            else:
                self.goes(doing[0], {("top", "right"): "low", ("low", "right"): "left", ("left", "right"): "top",
                                     ("top", "left"): "left", ("left", "left"): "low", ("low", "left"): "top"}[self.at, doing[0]])
        return did, self.part


def _has_been_everywhere():
    """Poured once from each side onto a plain square, all in one colour, and dipped into the other and back."""
    pot = _Pot()
    for to in ("low", "left", "top"):
        pot.part = _part()
        pot.pours()
        pot.goes("right", to)
    pot.part = _part()
    pot.dips(BLUE)
    pot.dips(RED)
    return pot


def test_nothing_is_worked_out_before_an_act_has_changed_the_part():
    pot = _Pot()
    pot.goes("right", "low")
    assert pot.made.next(pot.now(), NONE, [(BOX, _part((UPPER, RED)), HANGS)]) is None
    assert pot.made.to_find_out(pot.now(), NONE, [(BOX, _part((UPPER, RED)), HANGS)], ("left", "right", "act")) is None


def test_what_reaches_over_the_rest_is_done_last():
    pot = _has_been_everywhere()
    did, part = pot.follows(meant := _part((LOWER, RED), (UPPER, RED), (LEFT, BLUE)))
    assert (part == meant).all()
    assert [doing for doing in did if doing[0] == "act"][-1:] == [("act", None)] and pot.at == "left" and pot.dipped == BLUE


def test_what_a_pot_does_in_one_colour_is_expected_of_it_in_another():
    pot = _has_been_everywhere()
    pot.part = _part((LOWER, RED))
    did, part = pot.follows(meant := _part((LOWER, RED), (UPPER, BLUE)))
    assert (part == meant).all() and did == [("press", (11, BLUE)), ("act", None)]


def test_the_way_round_in_one_colour_is_the_way_round_in_another():
    pot = _has_been_everywhere()
    did, part = pot.follows(meant := _part((LOWER, BLUE)))
    assert (part[LOWER] == BLUE).all() and did[:3] == [("press", (11, BLUE)), ("right", None), ("act", None)] and meant.shape == part.shape


def test_what_only_went_away_was_not_filled_otherwise():
    pot = _has_been_everywhere()
    learned = pot.made._of(BOX, HANGS, NONE)
    top, low, blue = (learned.rest(_picture(_part(), at, colour)) for at, colour in (("top", RED), ("low", RED), ("top", BLUE)))
    acted_in = dict(learned._alike_but_for_a_colour(blue))
    assert low not in acted_in and acted_in[top] == (RED, BLUE) and top not in dict(learned._alike_but_for_a_colour(low))


def test_what_it_takes_has_nothing_to_do_with_what_the_part_looks_like():
    pot = _has_been_everywhere()
    pot.part = _part((UPPER, 9), (LOWER, 8))
    did, part = pot.follows(meant := _part((UPPER, RED), (LOWER, RED)))
    assert (part == meant).all() and did.count(("act", None)) == 2


def test_where_it_cannot_be_worked_out_yet_she_tries_the_nearest_thing_she_does_not_know():
    pot = _Pot()
    pot.pours()
    pot.goes("right", "low")
    assert pot.made.next(pot.now(), NONE, [(BOX, _part((LOWER, RED)), HANGS)]) is None
    assert pot.made.to_find_out(pot.now(), NONE, [(BOX, _part((LOWER, RED)), HANGS)], ("left", "right", "act")) == ("act", None)
    pot.pours()
    assert pot.made.to_find_out(pot.now(), NONE, [(BOX, _part((LEFT, RED)), HANGS)], ("left", "right", "act")) == ("right", None)


def test_what_has_been_made_and_did_not_end_it_is_let_be():
    pot = _has_been_everywhere()
    did, part = pot.follows(meant := _part((UPPER, RED), (LOWER, RED)))
    assert (part == meant).all()
    assert pot.made.next(pot.now(), NONE, [(BOX, meant, HANGS)]) is None and pot.made.to_find_out(pot.now(), NONE, [(BOX, meant, HANGS)], ("left", "act")) is None


def test_where_an_act_goes_by_what_the_part_looks_like_she_does_not_go_by_this():
    made, part = MadeOfAPart(), _part()
    for _turn in range(6):
        before = _picture(part)
        part = np.where(part == PLAIN, RED, PLAIN).astype(np.int16)
        made.saw(("act", None), before, _picture(part))
    meant = _part((UPPER, RED))
    assert made.next(_picture(part), NONE, [(BOX, meant, HANGS)]) is None and made.to_find_out(_picture(part), NONE, [(BOX, meant, HANGS)], ("left",)) is None


def test_a_press_on_the_part_itself_is_not_one_from_outside():
    made, part = MadeOfAPart(), _part()
    made.saw(("press", (5, 5)), _picture(part), _picture(_part((UPPER, RED))))
    assert made.next(_picture(part), NONE, [(BOX, _part((UPPER, RED)), HANGS)]) is None


def test_what_goes_from_one_place_to_another_makes_nothing_of_a_part():
    made, here, there = MadeOfAPart(), _picture(_part()), _picture(_part())
    here[9:11, 4:6], there[4:6, 4:6] = BLUE, BLUE
    here[1:3], there[1:3] = 0, 0
    made.saw(("up", None), here, there)
    assert made.to_find_out(there, NONE, [(BOX, _part((UPPER, BLUE)), HANGS)], ["up", "down"]) is None
    assert not made.is_asked_for(there, NONE, [(BOX, _part((UPPER, BLUE)), HANGS)])


def test_a_mark_that_a_press_leaves_makes_nothing_of_a_part():
    made, before, after = MadeOfAPart(), _picture(_part()), _picture(_part())
    after[3:5, 9:11] = after[7:10, 7:9] = BLUE
    made.saw(("press", (8, 8)), before, after)
    assert not made.is_asked_for(after, NONE, [(BOX, _part((UPPER, BLUE)), HANGS)])


def test_once_a_part_has_been_painted_what_changes_the_rest_too_counts():
    pot = _Pot()
    pot.pours()
    assert pot.made.is_asked_for(pot.now(), NONE, [(BOX, _part((LOWER, RED)), HANGS)])


def test_a_part_that_something_has_gone_through_is_not_there_to_be_painted():
    pot = _Pot()
    pot.pours()
    before, after = pot.now(), pot.now()
    before[8:10, 9], after[6:8, 7], after[8:10, 9] = BLUE, BLUE, 0
    pot.made.saw(("up", None), before, after)
    assert not pot.made.is_asked_for(pot.now(), NONE, [(BOX, _part((LOWER, RED)), HANGS)])


def test_what_came_otherwise_than_expected_is_no_guide_after_it():
    """With one colour a key took the pot below, and so it was expected to with another. It went to the left. With a third the first is not gone by."""
    pot = _Pot()
    pot.dipped = BLUE
    pot.pours()
    pot.dips(RED)
    pot.goes("right", "low")
    pot.goes("left", "top")
    pot.dips(BLUE)
    learned = pot.made._of(BOX, HANGS, NONE)
    assert learned.leads(learned.rest(pot.now()), ("right", None)) == learned.rest(_picture(pot.part, "low", BLUE))
    pot.goes("right", "left")
    pot.goes("right", "top")
    pot.dips(7)
    learned = pot.made._of(BOX, HANGS, NONE)
    assert learned.leads(learned.rest(pot.now()), ("right", None)) != learned.rest(_picture(pot.part, "low", 7))
