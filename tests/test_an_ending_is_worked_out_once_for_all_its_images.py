"""An ending is worked out over one situation for all its images, and the whole comes out exactly.

Where the board turned over or round leaves her rules as they are, what one placement comes to is what every image of it
comes to; and with the sides changed over the same number stands with its sign turned. The compiled working-out takes one
situation for each such set and writes its worth to all (rust_extensions/aura_board_search, ``images_of``). Every test here
holds it to the listing of every situation by name, which uses no image of anything, on games with many symmetries, with
few, and with none but the sides changed over.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core.agency.pieces_by_their_kind import FIRST, SECOND, Family, Kind, Step
from core.agency.what_a_small_ending_comes_to import (
    _an_ending_worked_out_by_listing,
    an_ending_worked_out,
    seen_from_the_other_side,
    what_it_leads_into,
)
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

engine = pytest.importorskip("aura_board_search")
if not hasattr(engine, "work_out_ending"):
    pytest.skip("the compiled search is built without its working-out", allow_module_level=True)

K, ROOK, MAN = "K", "R", "P"


def _board(family: Family, rows: int, columns: int, **kinds: Kind) -> Family:
    return replace(family, rows=rows, columns=columns, start={}, kinds={**family.kinds, **kinds})


#: A piece with a way of its own to one hand only: no mirror of the board leaves it as it is.
ONE_HANDED = Kind("L", steps=(Step(((1, 2), (-1, 0))), Step(((0, 1),), rides=0)))
#: A man that may become one kind only, so that a board this small is listed in a moment.
MAN_TO_ROOK = replace(CHESS.kinds[MAN], becomes=(ROOK,))
STEPPER_THAT_WINS_ARRIVING = replace(NOBODYS_GAME.kinds["S"], wins_arriving=True)

ENDINGS = {
    "every turn and mirror": (_board(CHESS, 4, 4), ((FIRST, K), (FIRST, ROOK), (SECOND, K))),
    "a board longer than it is wide": (_board(CHESS, 5, 3), ((FIRST, K), (FIRST, ROOK), (SECOND, K))),
    "two alike, sides the same": (_board(CHESS, 4, 3), ((FIRST, K), (FIRST, ROOK), (FIRST, ROOK), (SECOND, K))),
    "the sides alike": (_board(CHESS, 4, 3), ((FIRST, K), (FIRST, ROOK), (SECOND, K), (SECOND, ROOK))),
    "forward only": (_board(CHESS, 4, 4, P=MAN_TO_ROOK), ((FIRST, K), (FIRST, MAN), (SECOND, K))),
    "forward only, on both sides": (_board(CHESS, 4, 3, P=MAN_TO_ROOK),
                                    ((FIRST, K), (FIRST, MAN), (SECOND, K), (SECOND, MAN))),
    "one hand only": (_board(CHESS, 4, 4, L=ONE_HANDED), ((FIRST, K), (FIRST, "L"), (SECOND, K))),
    "one hand only, on both sides": (_board(CHESS, 4, 3, L=ONE_HANDED),
                                     ((FIRST, K), (FIRST, "L"), (SECOND, K), (SECOND, "L"))),
    "won by arriving": (_board(NOBODYS_GAME, 4, 4, S=STEPPER_THAT_WINS_ARRIVING),
                        ((FIRST, K), (FIRST, "S"), (SECOND, K), (SECOND, "S"))),
    "takes by going over, many in a move": (_board(DRAUGHTS, 5, 5), ((FIRST, K), (SECOND, K), (SECOND, K))),
}


@pytest.mark.parametrize("which", ENDINGS)
def test_it_comes_to_what_listing_every_situation_by_name_does(which: str) -> None:
    family, pieces = ENDINGS[which]
    by_images, listed = an_ending_worked_out(family, pieces), _an_ending_worked_out_by_listing(family, pieces)
    assert by_images.complete and listed.complete
    assert np.array_equal(by_images.values, listed.values)


@pytest.mark.parametrize("which", ENDINGS)
def test_the_sides_changed_over_is_the_same_number_with_its_sign_turned(which: str) -> None:
    family, pieces = ENDINGS[which]
    theirs = seen_from_the_other_side(an_ending_worked_out(family, pieces))
    changed_over = tuple(sorted((1 - side, kind) for side, kind in pieces))
    assert theirs.pieces == changed_over
    # Worked out afresh, with nothing held for it to be read from.
    assert np.array_equal(theirs.values, an_ending_worked_out(family, changed_over).values)


def test_an_ending_held_for_one_side_is_not_worked_out_again_for_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    import core.agency.what_a_small_ending_comes_to as endings

    family, pieces = ENDINGS["every turn and mirror"]
    held: dict = {}
    an_ending_worked_out(family, pieces, held=held)
    monkeypatch.setattr(endings, "_worked_out_compiled", lambda *_a, **_k: pytest.fail("worked out again"))
    changed_over = tuple(sorted((1 - side, kind) for side, kind in pieces))
    assert an_ending_worked_out(family, changed_over, held=held).complete
    assert an_ending_worked_out(family, pieces, held=held) is held[pieces]


def test_one_held_under_rules_she_no_longer_holds_is_worked_out_again() -> None:
    family, pieces = ENDINGS["every turn and mirror"]
    held: dict = {}
    before = an_ending_worked_out(family, pieces, held=held)
    along = family.kinds[ROOK].steps[0]
    shorter = replace(family, kinds={**family.kinds, ROOK: replace(family.kinds[ROOK], steps=(replace(along, rides=1),))})
    after = an_ending_worked_out(shorter, pieces, held=held)
    assert after.rules != before.rules and not np.array_equal(after.values, before.values)


def test_a_piece_that_takes_as_it_becomes_another_leads_into_both_at_once() -> None:
    """Left out, every ending with such a piece and one to take came out not worked out whole, and was never used."""
    family = _board(CHESS, 4, 4, P=MAN_TO_ROOK)
    into = what_it_leads_into(family, ((FIRST, K), (FIRST, MAN), (SECOND, K), (SECOND, MAN)))
    assert ((FIRST, K), (FIRST, ROOK), (SECOND, K)) in into
    assert ((FIRST, K), (SECOND, K), (SECOND, ROOK)) in into


def test_a_kind_that_takes_again_leads_into_as_many_fewer_as_it_could_take() -> None:
    pieces = ((FIRST, K), (SECOND, K), (SECOND, K))
    assert ((FIRST, K),) in what_it_leads_into(DRAUGHTS, pieces)
    # Two of one side's take one at a time: no move of one side takes its own.
    assert ((SECOND, K),) not in what_it_leads_into(DRAUGHTS, pieces)
