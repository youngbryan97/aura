"""Sitting down at a board of pieces whose game has already gone on, and knowing whose move it is when she sits down.

She took the board she sat down at for the start of its game. A game set up from a position of its own, or one somebody
else began and leaves to her, is refused then for holding fewer pieces than the game begins with, or taken with every
piece held as unmoved. Here the board is held against how her record says the game begins
(core/cognition/taking_up_what_is_under_way.py): which side of it she sits at, which pieces still stand where they
began, and which side opened it.

Who opens is in her record too: from which way round the game begins as she sat at it last, and whether she went first
then. LIVE 18 December 2026 the other player took 33 seconds over a move; a side that had not moved in six seconds was
taken to be waiting for her, and an application that keeps a move made out of turn for later would have played hers on a
position she had never looked at.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from core.agency.pieces_by_their_kind import FIRST, SECOND, Position
from core.cognition.taking_up_what_is_under_way import how_far_it_has_gone

logger = logging.getLogger("Aura.PlayingPieces")

__all__ = ["a_board_under_way", "how_it_last_began", "it_answers_her", "may_take_up", "turned_with_the_board",
           "whose_move_it_is", "who_opens"]

#: Pieces picked up to see whether a board answers her at all.
PICKED_UP_TO_SEE = 3


def how_it_last_began(learned: Any) -> tuple[dict, bool | None, int, int]:
    """How her record says the game begins as she sat at it last, whether she went first then, and the board's rows and
    columns: for ``who_opens``, before the board she sits down to now takes that beginning's place in her record."""
    return (dict(getattr(learned, "start", None) or {}), getattr(learned, "first_was_hers", None),
            int(getattr(learned, "rows", 0) or 0), int(getattr(learned, "columns", 0) or 0))


def who_opens(start: Mapping[Any, Any], last: tuple[dict, bool | None, int, int]) -> bool | None:
    """Whether the side she sits at opens a game beginning as ``start``, by how it began ``last`` (how_it_last_began):
    None where her record does not say, or where the game begins alike seen from either side, and so cannot."""
    from core.agency.how_the_pieces_move import turned_round_from

    began, hers, rows, columns = last
    if not began or hers is None:
        return None
    turned = turned_round_from(began, rows, columns)
    if turned == began:
        return None
    return hers if dict(start) == began else (not hers) if dict(start) == turned else None


def a_board_under_way(picture: Any, looks: Any, learned: Any) -> Any:
    """Her seat at a board whose game has gone on from how her record says it begins, None where the picture shows no
    such board. ``looks`` are the looks she knows from this board, the caller's to lend: reading may add to them."""
    from core.agency.how_the_pieces_move import turned_round_from
    from core.agency.playing_pieces_by_kind import Seat, _ruled_by_its_period
    from core.perception.pieces_by_their_look import squares_of_one_ground

    began = dict(getattr(learned, "start", None) or {})
    if not began or looks is None:
        return None
    turned = turned_round_from(began, learned.rows, learned.columns)
    ways = {"as she sat at it last": began} | ({"from the other side": turned} if turned != began else {})
    alike = {square: held for square, held in began.items() if turned.get(square) == held}
    kinds = {kind for _side, kind in began.values()}
    for detect in (squares_of_one_ground, _ruled_by_its_period):
        lattice = detect(picture)
        if lattice is None or (lattice.rows, lattice.columns) != (learned.rows, learned.columns):
            continue
        seen = looks.read(picture, lattice)
        if seen is None:
            continue
        found = []
        for side in (0, 1):
            seat = Seat(lattice, looks, side, lattice.rows, lattice.columns, measured_on=tuple(picture.shape[:2]))
            # A look she cannot read on a square is the piece that begins there, where that side's piece stands on it.
            stands = seat.filled(seen, alike)
            gone_on = how_far_it_has_gone(ways, stands, may_become=learned.becomings,
                                          never_gone=[kind for kind in kinds if learned.royal(kind)])
            if gone_on is not None:
                found.append((len(gone_on.as_they_began), seat, stands, gone_on))
        found.sort(key=lambda one: -one[0])
        if not found or (len(found) > 1 and found[0][0] == found[1][0]):
            continue
        _most, seat, stands, gone_on = found[0]
        if gone_on.at_its_beginning:
            return None
        seat.start, seat.stands, seat.gone_on = dict(ways[gone_on.began_as[0]]), stands, gone_on
        opens = {who_opens(ways[name], how_it_last_began(learned)) for name in gone_on.began_as}
        seat.opens = opens.pop() if len(opens) == 1 else None
        logger.info("a game gone on from how it begins: %d of her pieces and %d of theirs stand where they began, %s "
                    "gone; %s", sum(1 for sq in gone_on.as_they_began if stands[sq][0] == FIRST),
                    sum(1 for sq in gone_on.as_they_began if stands[sq][0] == SECOND), sum(gone_on.gone.values()),
                    {True: "her side opened it", False: "the other side opened it"}.get(seat.opens,
                                                                                        "who opened it is not told"))
        return seat
    return None


def whose_move_it_is(seat: Any) -> int | None:
    """Whose move it is as she sits down, by who opens this game and what has moved: None where her record does not say
    who opens.

    The side that opens is to move at the beginning, and the other once one piece of the opener's has moved. Further
    on, what stands does not say how many moves were made; a game set up from a position is most often the opener's to
    go on with, and that is held until the board says otherwise."""
    if seat.opens is None:
        return None
    opener, other = (FIRST, SECOND) if seat.opens else (SECOND, FIRST)
    return other if seat.gone_on is not None and seat.gone_on.only_one_has_moved(opener) else opener


def turned_with_the_board(seat: Any, held: Mapping[Any, Any], seen: Any, family: Any) -> dict | None:
    """What stands on the board now, where it has been turned half round since she took ``held`` to stand on it, and
    ``seat`` turned with it: the side nearest her is the other one. None, and the seat as it was, where it has not been.

    A board is turned when it is, or is one move of the other side's on from, what she held seen from its far side. LIVE
    18 December 2026 an application drew its board from the lighter side, and turned it round for the darker, hers, a
    moment after she pressed for the game to start. She had read it before it turned: she took the lighter side for
    hers, picked up nothing that would move, and left a game that was on."""
    from core.agency.how_the_pieces_move import moves_seen, turned_round_from
    from core.agency.playing_pieces_by_kind import _agrees

    def there(square: tuple[int, int]) -> tuple[int, int]:
        return seat.rows - 1 - square[0], seat.columns - 1 - square[1]

    def whose(side: int) -> int:
        return SECOND if side == FIRST else FIRST

    turned = turned_round_from(dict(held), seat.rows, seat.columns)
    shown = {square: (whose(side), kind) for square, (side, kind) in seat.as_rules(seen).items()}
    if not _agrees(shown, turned) and not moves_seen(Position(cells=turned, turn=SECOND, unmoved=frozenset(turned)),
                                                     shown, SECOND, family):
        return None
    seat.her_seen_side = 1 - seat.her_seen_side
    seat.start = turned_round_from(seat.start, seat.rows, seat.columns)
    seat.stands = turned_round_from(seat.stands, seat.rows, seat.columns)
    if seat.gone_on is not None:
        seat.gone_on = seat.gone_on.seen_otherwise(there, whose)
    seat.opens = None if seat.opens is None else not seat.opens
    # Names read off the board's squares were read of one way round or the other, and which is not known.
    seat.opening_labels, seat.drawn_opening_labels, seat.visual_opening_labels = {}, {}, {}
    seat.written_opening_labels = {}
    logger.info("the board has been turned round since she sat down: the other side of it is hers")
    return turned


async def it_answers_her(seat: Any, look: Any, click: Any, picture: Any, position: Any) -> bool:
    """Whether the board marks anywhere for a piece of hers picked up: a game is on there. What it marks on the other
    side's move teaches nothing of how a piece goes, and is let go."""
    from core.agency.playing_pieces_by_kind import _offers_for, _room_around

    mine = sorted((square for square, (side, _kind) in position.cells.items() if side == FIRST),
                  key=lambda square: -_room_around(position, square))
    for square in mine[:PICKED_UP_TO_SEE]:
        if await _offers_for(seat, look, click, picture, square):
            return True
    return False


def may_take_up(goal: str, pressed: Any) -> bool:
    """Whether a game already under way on the screen is hers to play: one a control she pressed in this task led to,
    or one she is asked to go on with. Any other is somebody's, and a board of their own work may look the same."""
    if pressed:
        return True
    from core.language.what_she_is_asked_to_do import asks_to_go_on_with

    return asks_to_go_on_with(goal) is not None
