"""A game of hers goes on, moves confirmed and thread held, where a piece is read wrong where it stands and where the
window it is played in changes size (core/agency/playing_pieces_by_kind.py, core/perception/pieces_by_their_look.py).

LIVE 20 and 21 December 2026 two games against Stockfish in En Croissant broke at the same move. Her queen's fill was
six levels off the one square she began on, her drawing was kept as her outline alone, and come to a square of the other
ground she was read as a bishop. Her move could not be confirmed, no move explained the board, she took the turn for
hers when it was not, and lost the thread.
"""
from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import replace

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move, Position, after
from tests.fixtures.a_board_application import DARK, LIGHT, BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, NOBODYS_GAME

pytestmark = pytest.mark.unit

#: Four levels off the light squares at most, as a light piece is on many a board.
NEAR_THE_GROUND = (239, 240, 240)


@pytest.mark.parametrize("square", [48, 52, 57, 64, 81])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_piece_begun_on_ground_its_own_colour_is_read_as_itself_on_any_other(seed: int, square: int) -> None:
    app = BoardApplication(CHESS, seed=seed, square=square, smooth=True, light_side=NEAR_THE_GROUND)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None
    for at, held in ((at, held) for at, held in CHESS.start.items() if held[0] == FIRST):
        # One kind may go by a name for each ground it began on.
        named = {seat.start[square] for square, whose in CHESS.start.items() if whose == held}
        to = (3, at[1]) if (at[0] + at[1]) % 2 == 0 else (4, at[1])  # a square of the other ground, with nothing near
        cells = {square: whose for square, whose in CHESS.start.items() if square != at}
        app.position, app.last = Position(cells={**cells, to: held}, turn=SECOND, unmoved=frozenset()), {at, to}
        read = seat.as_rules(seat.looks.read(app.draw(), seat.lattice, settled=True))
        assert read[to] in named, (at, to)


def test_what_a_pieces_lines_enclose_is_its_own_and_a_hole_the_ground_shows_through_is_not() -> None:
    import numpy as np

    from core.perception.pieces_by_their_look import Looks

    for ground in (LIGHT, DARK):
        square = np.full((60, 60, 3), ground, np.uint8)
        square[10:50, 10:50] = (20, 20, 20)
        square[14:30, 14:46] = [level + 4 for level in ground]
        square[34:46, 14:46] = ground
        own = Looks()._own_pixels(square)
        assert own[14:30, 14:46].all() and not own[34:46, 14:46].any()


def _game_of(cells: dict, *before: dict) -> playing._Game:
    learned = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, CHESS.start)
    earlier = [Position(cells=dict(one), turn=FIRST, unmoved=frozenset()) for one in before]
    return playing._Game(learned=learned, earlier=earlier,
                         believed=Position(cells=dict(cells), turn=FIRST, unmoved=frozenset()))


def test_a_side_has_no_more_of_a_kind_than_it_began_with_less_what_was_taken() -> None:
    start = dict(CHESS.start)
    queen = next(square for square, held in start.items() if held == (FIRST, "Q"))
    game = _game_of(start)
    shown = {**start, queen: (FIRST, "B")}
    read = playing._read_against(shown, start, held=playing._held_by_each(game.learned), most=game.most_each_can_have())
    assert read == {**start, queen: (FIRST, None)}, "a third bishop is a queen read wrong"

    # With a bishop taken, a second one is as many as it can have no more.
    bishop = next(square for square, held in start.items() if held == (FIRST, "B"))
    fewer = {square: held for square, held in start.items() if square != bishop}
    game = _game_of(fewer, start)
    assert game.most_each_can_have()[(FIRST, "B")] == 1
    read = playing._read_against({**fewer, queen: (FIRST, "B")}, fewer, held=playing._held_by_each(game.learned),
                                 most=game.most_each_can_have())
    assert read[queen] == (FIRST, None)


def test_what_a_side_can_have_does_not_follow_a_change_of_kind_she_only_believed() -> None:
    start = dict(CHESS.start)
    rook = next(square for square, held in start.items() if held == (SECOND, "R"))
    believed = {square: held for square, held in start.items() if square != rook} | {(3, 7): (SECOND, "P")}
    game = _game_of(believed, start)
    assert game.most_each_can_have()[(SECOND, "R")] == 2
    shown = {**believed, (3, 7): (SECOND, "R")}
    assert playing._read_against(shown, believed, held=playing._held_by_each(game.learned),
                                 most=game.most_each_can_have()) == shown, "a rook it can have is a rook"

    # A piece that became another on its far row did: one more of that kind, and one fewer of what it was.
    pawn = next(square for square, held in start.items() if held == (FIRST, "P"))
    far = (CHESS.rows - 1, pawn[1])
    crowned = {square: held for square, held in start.items() if square not in (pawn, far)} | {far: (FIRST, "Q")}
    can_have = _game_of(crowned, start).most_each_can_have()
    assert can_have[(FIRST, "Q")] == 2 and can_have[(FIRST, "P")] == Counter(start.values())[(FIRST, "P")] - 1


class _Misread:
    """Her looks, reading each piece of hers that has moved as the one kind its side has a single piece of for good."""

    def __init__(self, seat: playing.Seat, only: str) -> None:
        self.reads, self.times = seat.looks.read, 0

        def read(picture, lattice=None, *, settled=False):
            seen = self.reads(picture, lattice, settled=settled)
            if seen is None:
                return None
            for row, line in enumerate(seen.cells):
                for column, cell in enumerate(line):
                    if (cell is not None and cell[0] == seat.her_seen_side and str(cell[1]) != only
                            and seat.rules_square(row, column) not in self.hers):
                        line[column] = (cell[0], int(only))
                        self.times += 1
            return seen

        self.hers = {square for square, (side, _kind) in seat.start.items() if side == FIRST}
        seat.looks.read = read  # type: ignore[method-assign]


def _played(monkeypatch, app: BoardApplication, *, seconds: float, prepare=None, during=None) -> tuple[dict, list[str]]:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.2)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    said: list[str] = []

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        if prepare is not None:
            prepare(seat)
        stop = asyncio.Event()
        beside = [asyncio.create_task(app.answers(stop))]
        if during is not None:
            beside.append(asyncio.create_task(during(stop)))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=seconds, thinks_s=0.1,
                                                     say=said.append)
        finally:
            stop.set()
            await asyncio.gather(*beside)

    return asyncio.run(run()), said


BROKE = ("lost the thread", "grid wrong")


def test_a_game_goes_on_with_each_piece_she_moves_read_as_another_at_every_look(monkeypatch) -> None:
    app = BoardApplication(CHESS, seed=3, leaves_it_going=True)
    looks: list[_Misread] = []

    def prepare(seat: playing.Seat) -> None:
        looks.append(_Misread(seat, next(seat.start[square][1] for square, held in CHESS.start.items()
                                         if held == (FIRST, "K"))))

    came, said = _played(monkeypatch, app, seconds=9.0, prepare=prepare)
    assert looks[0].times, "nothing was read wrong, so nothing was tried"
    assert not [line for line in said if any(why in line for why in BROKE)], said
    # Each move of hers the board made is counted hers, but one still being shown as her time ends. One the game
    # refused her, as she learns its rules, was not made, and she says so.
    hers = len(app.made) - came["theirs"]
    assert came["moves"] >= 1 and came["moves"] >= hers - 1, (came, app.made, said)


@pytest.mark.asyncio
async def test_a_move_answered_before_her_first_look_is_hers_though_its_piece_is_read_as_another(monkeypatch) -> None:
    monkeypatch.setattr(playing, "MOVE_SHOWS_S", 0.3)
    app = BoardApplication(CHESS, seed=3)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None
    learned = HowThePiecesMove.from_the_start(seat.rows, seat.columns, seat.start)
    game = playing._Game(learned=learned, believed=Position(cells=dict(seat.start), turn=FIRST,
                                                            unmoved=frozenset(seat.start)))
    misread = _Misread(seat, next(seat.start[at][1] for at, held in CHESS.start.items() if held == (FIRST, "K")))
    move = Move((1, 4), (3, 4))
    app.position = after(CHESS, after(CHESS, app.position, move), Move((6, 0), (5, 0)))
    assert await playing._comes_to_show(seat, app.look, game, move) and misread.times


def test_a_game_goes_on_as_its_window_is_drawn_larger_and_smaller(monkeypatch, caplog) -> None:
    caplog.set_level(logging.INFO)
    app = BoardApplication(NOBODYS_GAME, seed=5, leaves_it_going=True)

    async def resized(stop: asyncio.Event) -> None:
        for square in (48, 75, 57, 90, 64, 52):
            made = len(app.made)
            while len(app.made) < made + 2 and not stop.is_set():
                await asyncio.sleep(0.01)
            app.square = square

    came, said = _played(monkeypatch, app, seconds=9.0, during=resized)
    assert "the window is drawn at another size" in caplog.text
    assert not [line for line in said if any(why in line for why in BROKE)], said
    # A take this game does not allow is refused her as she learns its rules, and she says so. What the board made is
    # counted hers at every size, but one still being shown as her time ends.
    assert came["moves"] >= 4 and came["moves"] >= len(app.made) - came["theirs"] - 1, (came, app.made, said)


@pytest.mark.asyncio
async def test_what_she_worked_out_stands_where_only_the_windows_size_has_changed() -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    picture = app.draw()
    seat = playing.a_board_of_two_sides_at_its_start(picture)
    assert seat is not None
    learned = HowThePiecesMove.from_the_start(seat.rows, seat.columns, seat.start)
    game = playing._Game(learned=learned, believed=Position(cells=dict(seat.start), turn=FIRST,
                                                            unmoved=frozenset(seat.start)))
    look = playing._looks_on_its_grid(seat, app.look)
    assert await playing._the_same_board_drawn_anew(seat, look, picture, game) is None, "nothing has changed"
    app.square = 80
    drawn = await playing._the_same_board_drawn_anew(seat, look, picture, game)
    assert drawn is not None and drawn.shape != picture.shape and round(seat.lattice.width) == 80
    # With a move made meanwhile it is another board, and what she worked out does not stand.
    app.square = 70
    start = next(square for square, held in NOBODYS_GAME.start.items() if held[0] == SECOND)
    app.position = after(NOBODYS_GAME, replace(app.position, turn=SECOND),
                         Move(start, next(sq for sq in ((r, c) for r in range(seat.rows) for c in range(seat.columns))
                                          if sq not in NOBODYS_GAME.start)))
    assert await playing._the_same_board_drawn_anew(seat, look, drawn, game) is None


def test_a_kept_game_keeps_the_size_its_squares_were_measured_at() -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None and seat.measured_on == (app.tall, app.wide)
