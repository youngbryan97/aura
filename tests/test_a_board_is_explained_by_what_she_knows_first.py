"""What she reads of a board changing asks her to believe as little as it can.

LIVE-like 22 November 2026 she learned draughts from scratch on a board drawn for tests. Each rule below fixes one way
that learning went wrong: a board read once wrongly, and explained by a move nobody made, taught her men to step
sideways; a man of hers stepping forward and taken over at once was read as a two-square step taking a piece beside
where it landed; a take the game refused was put down to the piece it left open; the two sides' men, drawn a little
differently by colour, never learned from each other; a dark man crowned was read as a light man; and her own man
crowned was held a man because her board already had it there.
"""
from __future__ import annotations

from dataclasses import replace

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove, a_move_her_rules_allow, moves_seen
from core.agency.pieces_by_their_kind import FIRST, SECOND, Family, Kind, Move, Position, Step
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS


def _board(cells: dict, turn: int = FIRST) -> Position:
    return Position(cells=cells, turn=turn, unmoved=frozenset())


def _steps(learned: HowThePiecesMove, kind: str) -> set:
    return {(s.offsets, s.may) for s in learned.family().kinds[kind].steps}


def test_a_move_her_rules_do_not_allow_teaches_her_only_once_seen_again() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    start = Position(cells=DRAUGHTS.start, turn=SECOND, unmoved=frozenset())
    learned.watched(start, Move((5, 1), (4, 0)), allowed=False)
    assert not learned.family().kinds["M"].steps, "one sighting of a move nobody may have made teaches nothing"
    learned.watched(start, Move((5, 3), (4, 2)), allowed=False)
    assert (((1, 1),), "either") in _steps(learned, "M")


def test_a_take_refused_by_a_kind_never_seen_taking_says_it_does_not_take() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    learned.offered(_board({(2, 2): (FIRST, "M")}), (2, 2), {(3, 1), (3, 3)})
    assert (((1, 1),), "either") in _steps(learned, "M")
    # Taking on the next square leaves her man where their man beside could take it: left open, but never seen taking.
    position = _board({(2, 2): (FIRST, "M"), (3, 3): (SECOND, "M"), (4, 2): (SECOND, "M")})
    learned.refused(position, Move((2, 2), (3, 3), taken_at=(3, 3)), family=learned.family())
    assert learned.refusals == 0
    assert (((1, 1),), "moves") in _steps(learned, "M")


def test_a_move_her_rules_allow_takes_what_her_rule_takes() -> None:
    position = _board({(1, 7): (FIRST, "M"), (2, 6): (SECOND, "M"), (3, 7): (SECOND, "M")})
    assert a_move_her_rules_allow(DRAUGHTS, position, Move((1, 7), (3, 5), taken_at=(2, 6)))
    assert not a_move_her_rules_allow(DRAUGHTS, position, Move((1, 7), (3, 5), taken_at=(3, 7)))



def test_an_unread_promotion_cannot_confirm_an_unchanged_piece_or_choose_a_kind() -> None:
    before = _board({(0, 0): (FIRST, "K"), (6, 1): (FIRST, "P"), (7, 7): (SECOND, "K")})
    observed = {(0, 0): (FIRST, "K"), (7, 1): (FIRST, None), (7, 7): (SECOND, "K")}
    assert moves_seen(before, observed, FIRST, CHESS) is None
    assert not a_move_her_rules_allow(CHESS, before, Move((6, 1), (7, 1)))

    observed[(7, 1)] = (FIRST, "N")
    promotion = Move((6, 1), (7, 1), becomes="N")
    assert moves_seen(before, observed, FIRST, CHESS) == [promotion]
    assert a_move_her_rules_allow(CHESS, before, promotion)


def _kings_that_take_over_only_forward() -> Family:
    king = Kind("K", steps=(Step(((1, 1), (1, -1), (-1, 1), (-1, -1)), may="moves"),
                            Step(((2, 2), (2, -2)), may="takes over")))
    return Family(name="kings", rows=8, columns=8, kinds={"K": king})


def test_a_board_is_explained_by_moves_of_the_sorts_she_knows() -> None:
    family = _kings_that_take_over_only_forward()
    before = _board({(6, 2): (FIRST, "K"), (4, 2): (SECOND, "K")})
    # Her king stepped, and theirs took it over backwards, which her rules do not have; or her king stepped the other
    # way and theirs took it from beside where it landed, which no kind does.
    seen = moves_seen(before, {(6, 4): (SECOND, "K")}, FIRST, family)
    assert seen is not None
    mine, theirs = seen
    assert (mine.start, mine.end) == ((6, 2), (5, 3))
    assert (theirs.start, theirs.end, theirs.taken()) == ((4, 2), (6, 4), ((5, 3),))


def test_her_move_takes_the_kind_the_board_shows_where_it_landed() -> None:
    men = replace(DRAUGHTS, kinds={"M": replace(DRAUGHTS.kinds["M"], becomes=()), "K": DRAUGHTS.kinds["K"]})
    before = _board({(6, 0): (FIRST, "M"), (4, 4): (SECOND, "M")})
    seen = moves_seen(before, {(7, 1): (FIRST, "K"), (3, 3): (SECOND, "M")}, FIRST, men)
    assert seen is not None and seen[0].becomes == "K", seen


def _drawn_by_colour() -> dict:
    """Draughts as a board drawing each side's men a little differently: a look of each side's own."""
    return {square: (side, "a" if side == FIRST else "b") for square, (side, _kind) in DRAUGHTS.start.items()}


def test_two_sides_that_begin_as_images_of_each_other_learn_from_each_other() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, _drawn_by_colour())
    assert learned.counterparts() == {"a": ("b", False), "b": ("a", False)}
    position = _board({(5, 5): (SECOND, "b"), (4, 4): (FIRST, "a"), (2, 2): (FIRST, "a")}, turn=SECOND)
    learned.watched(position, Move((5, 5), (1, 1), taken_at=(4, 4), via=((3, 3),), also_taken=((2, 2),)))
    family = learned.family()
    assert family.kinds["a"].takes_again
    assert any(step.may == "takes over" for step in family.kinds["a"].steps)


def test_in_chess_no_kind_is_the_image_of_another() -> None:
    # Turned round, the board puts one side's queen on the other's king: both sides have both looks, so neither is
    # the other's image.
    assert HowThePiecesMove.from_the_start(8, 8, CHESS.start).counterparts() == {}


def test_a_look_only_the_other_side_has_held_is_read_as_unread() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, _drawn_by_colour())
    others = playing._only_the_others(learned)
    shown = {(0, 4): (SECOND, "a"), (1, 1): (FIRST, "a")}
    read = playing._read_against(shown, {(1, 1): (FIRST, "a")}, others)
    assert read[(0, 4)] == (SECOND, None) and read[(1, 1)] == (FIRST, "a")


def test_her_piece_shown_changed_where_her_move_landed_became_that_kind() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    game = playing._Game(learned=learned, believed=_board({(6, 0): (FIRST, "M"), (5, 5): (SECOND, "M")}))
    game.follow(Move((6, 0), (7, 1)))
    game.became_on_landing({(7, 1): (FIRST, "K"), (5, 5): (SECOND, "M")})
    assert game.believed.cells[(7, 1)] == (FIRST, "K")
    # One look is not enough to learn it (24 November 2026), nor a second before anything else has moved: a mark of
    # the last move lasts that long (29 November 2026).
    assert "M" not in learned.becomes
    game.became_on_landing({(7, 1): (FIRST, "K"), (5, 5): (SECOND, "M")})
    assert "M" not in learned.becomes
    # They answer, and it is still so: a change that lasts.
    game.follow(Move((5, 5), (4, 4)))
    game.became_on_landing({(7, 1): (FIRST, "K"), (4, 4): (SECOND, "M")})
    assert learned.becomes["M"] == ["K"]


def test_a_look_her_piece_had_where_it_landed_that_goes_with_the_next_move_was_a_mark() -> None:
    """LIVE 29 November 2026 the game's mark of the last move, on the square her king had come to, lasted until the
    next move: her rules learned that her king becomes a kind of its own there, and when the mark went, no move
    explained the board and she lost the thread."""
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    game = playing._Game(learned=learned, believed=_board({(1, 4): (FIRST, "M"), (5, 5): (SECOND, "M")}))
    game.follow(Move((1, 4), (2, 3)))
    game.became_on_landing({(2, 3): (FIRST, "G"), (5, 5): (SECOND, "M")})
    game.became_on_landing({(2, 3): (FIRST, "G"), (5, 5): (SECOND, "M")})
    game.follow(Move((5, 5), (4, 4)))
    game.became_on_landing({(2, 3): (FIRST, "M"), (4, 4): (SECOND, "M")})
    assert "M" not in learned.becomes and game.becoming is None
    # She holds her piece as what it is, so the board after their move agrees with what she holds.
    assert game.believed.cells[(2, 3)] == (FIRST, "M")


def test_a_piece_taken_where_it_became_another_and_its_taker_taken_there_in_turn_teach_no_change_of_kind() -> None:
    """LIVE 13 December 2026: their forward stepper became the many-way runner on its far row, her straight runner took it
    there, and their straight runner took hers, all before the board was read again."""
    learned = HowThePiecesMove.from_the_start(8, 8, CHESS.start)
    learned.family = lambda **_: CHESS
    before = {(0, 0): (SECOND, "Q"), (0, 1): (SECOND, "R"), (7, 0): (FIRST, "R"), (2, 6): (FIRST, "K"), (4, 5): (SECOND, "K")}
    game = playing._Game(learned=learned, believed=_board(before))
    game.last_followed = Move((1, 0), (0, 0), becomes="Q")
    both_taken = {(0, 0): (SECOND, "R"), (2, 6): (FIRST, "K"), (4, 5): (SECOND, "K")}
    game.became_on_landing(both_taken)
    assert game.becoming is None and game.believed.cells == before
    # With the other still where it stood, the piece itself is shown changed.
    game.became_on_landing({**both_taken, (0, 1): (SECOND, "R"), (7, 0): (FIRST, "R")})
    assert game.becoming is not None and game.becoming[1:3] == ("Q", "R")


def test_a_change_of_kind_one_look_showed_and_the_next_did_not_is_not_learned() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    game = playing._Game(learned=learned, believed=_board({(6, 0): (FIRST, "M"), (5, 5): (SECOND, "M")}))
    game.follow(Move((6, 0), (7, 1)))
    game.became_on_landing({(7, 1): (FIRST, "K"), (5, 5): (SECOND, "M")})
    game.became_on_landing({(7, 1): (FIRST, "M"), (5, 5): (SECOND, "M")})
    assert "M" not in learned.becomes


def _castled(fen: str, mover: tuple, partner: tuple) -> tuple[Position, dict]:
    from tests.fixtures.a_game_of_pieces_to_learn import from_fen

    before = from_fen(fen)
    cells = dict(before.cells)
    for start, end in (mover, partner):
        cells[end] = cells.pop(start)
    return before, cells


def test_a_long_crossing_is_read_with_the_royal_kind_as_the_one_that_moved() -> None:
    # LIVE 22 November 2026 her long crossing, e1-c1 with a1-d1, went unexplained: the rook went three squares to the
    # king's two, was taken for the mover, and failed a crossing's shape.
    from core.agency.how_the_pieces_move import a_move_seen

    before, cells = _castled("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", ((0, 4), (0, 2)), ((0, 0), (0, 3)))
    assert moves_seen(before, cells, FIRST, CHESS) == [Move((0, 4), (0, 2), partner=((0, 0), (0, 3)))]
    assert a_move_seen(before, cells, FIRST) == Move((0, 4), (0, 2), partner=((0, 0), (0, 3)))
    # The short one fits either piece as the mover: the royal kind is the one that moved.
    before, cells = _castled("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", ((0, 4), (0, 6)), ((0, 7), (0, 5)))
    assert moves_seen(before, cells, FIRST, CHESS) == [Move((0, 4), (0, 6), partner=((0, 7), (0, 5)))]
    assert a_move_seen(before, cells, FIRST, royal=frozenset({"K"})) == Move((0, 4), (0, 6), partner=((0, 7), (0, 5)))


def test_a_leap_offered_over_a_piece_teaches_the_leap() -> None:
    # A kind that leaps two squares on the slant over whatever stands between, offered its leap over a piece of its own:
    # the walk along each line stops at that piece, and before 22 November 2026 the offer taught nothing.
    learned = HowThePiecesMove.from_the_start(8, 8, {(0, 1): (FIRST, "A"), (1, 2): (FIRST, "B"), (7, 7): (SECOND, "A")})
    position = _board({(0, 1): (FIRST, "A"), (1, 2): (FIRST, "B"), (7, 7): (SECOND, "A")})
    learned.offered(position, (0, 1), {(2, 3)})
    assert learned.knows_how_it_goes("A")
    assert any(step.offsets[0] == (2, 2) and step.rides == 1 for step in learned.family().kinds["A"].steps)


def test_she_looks_before_moving_a_kind_she_has_never_seen_go() -> None:
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    game = playing._Game(learned=learned, believed=DRAUGHTS.the_start())
    # Her rules have earned going many moves without a look, which says nothing of a kind never seen to go.
    game.far.how_many = lambda trusted=0.0: 1_000
    assert not playing._looks_first(game)
    assert playing._looks_first(game, unseen=True)
