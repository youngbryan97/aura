"""A move of hers answered while she looked to see it shown is her move made, and teaches nothing refused.

LIVE 7 December 2026 against Stockfish in En Croissant: her bishop took a knight and Stockfish took back at once. Her
looks took about 0.2 s each and the wait between them had grown to 2.9 s; the first look caught the answer moving, the
second saw it landed, and the time was up after the wait that followed, with no look taken after it. She said "I sent
a move but couldn't confirm it on the board", followed the move and its answer on the next look, and when the board
next answered a pick-up, the move she had watched made was learned as one the game would not take.
"""
from __future__ import annotations

import asyncio

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import FIRST, Position, after, moves
from core.cognition.how_long_a_change_takes_to_settle import HowLongItSettles
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME


def _a_game(seat) -> playing._Game:
    return playing._Game(learned=HowThePiecesMove.from_the_start(seat.rows, seat.columns, seat.start),
                         believed=Position(cells=dict(seat.start), turn=FIRST, unmoved=frozenset(seat.start)))


def test_a_move_answered_while_she_waited_for_the_board_to_stand_still_is_seen_made(monkeypatch) -> None:
    monkeypatch.setattr(playing, "MOVE_SHOWS_S", 0.2)
    app = BoardApplication(NOBODYS_GAME, seed=5)
    start = NOBODYS_GAME.the_start()
    mine = next(one for one in moves(NOBODYS_GAME, start) if one.taken_at is None)
    made = after(NOBODYS_GAME, start, mine)
    answer = next(one for one in moves(NOBODYS_GAME, made) if one.taken_at is None)
    answered = after(NOBODYS_GAME, made, answer)
    # The answer on its way: lifted from where it stood and not yet landed.
    moving = Position(cells={sq: cell for sq, cell in made.cells.items() if sq != answer.start}, turn=made.turn)

    async def run() -> tuple[bool, int]:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        seat.settles = HowLongItSettles(0.5)
        game = _a_game(seat)
        app.position = moving
        pictures = [app.draw(), app.draw()]
        app.position = answered
        pictures.append(app.draw())
        looks = {"n": 0}

        async def look():
            # Each look as slow as her looks were, the answer landing between the second and the third.
            await asyncio.sleep(0.2)
            looks["n"] += 1
            return pictures[min(looks["n"], len(pictures)) - 1]

        return await playing._comes_to_show(seat, look, game, mine), looks["n"]

    shown, looks = asyncio.run(run())
    assert shown, looks


def test_a_board_seen_changing_at_the_end_of_its_time_is_looked_at_once_more() -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    start = NOBODYS_GAME.the_start()
    mine = next(one for one in moves(NOBODYS_GAME, start) if one.taken_at is None)

    async def run() -> tuple[object, int]:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        seat.settles = HowLongItSettles(0.5)
        before = app.draw()
        app.make(mine)
        pictures = [before, app.draw()]
        looks = {"n": 0}

        async def look():
            await asyncio.sleep(0.2)
            looks["n"] += 1
            return pictures[min(looks["n"], len(pictures)) - 1]

        return await playing._seen_still(seat, look, within_s=0.1), looks["n"]

    still, looks = asyncio.run(run())
    assert still is not None and looks == 3, looks


def test_a_board_that_never_stands_still_is_still_given_up() -> None:
    """The look after the last wait is one look more, not looking on for ever."""
    app = BoardApplication(NOBODYS_GAME, seed=5)
    start = NOBODYS_GAME.the_start()
    one, other = [m for m in moves(NOBODYS_GAME, start) if m.taken_at is None][:2]

    async def run() -> tuple[object, int]:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        seat.settles = HowLongItSettles(0.05)
        app.make(one)
        first = app.draw()
        app.position, app.last = start, set()
        app.make(other)
        second = app.draw()
        looks = {"n": 0}

        async def look():
            looks["n"] += 1
            return (first, second)[looks["n"] % 2]

        return await playing._seen_still(seat, look, within_s=0.3), looks["n"]

    still, looks = asyncio.run(run())
    assert still is None and looks >= 2, looks


def test_her_move_followed_made_after_it_went_unconfirmed_is_not_learned_as_refused(monkeypatch) -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    game = _a_game(seat)
    family = game.learned.family()
    sent, other = [m for m in moves(NOBODYS_GAME, NOBODYS_GAME.the_start()) if m.taken_at is None][:2]
    elsewhere = Position(cells={sq: cell for sq, cell in game.believed.cells.items() if sq != other.start},
                         turn=FIRST)
    game.untaken.append((game.believed, sent, family))
    # A move the game did not take in another position is kept, to be learned when the board is seen answering.
    game.untaken.append((elsewhere, other, family))
    refused: list = []
    monkeypatch.setattr(HowThePiecesMove, "refused",
                        lambda self, position, move, family=None: refused.append(move))
    game.follow(sent)
    playing._the_untaken_were_refused(game)
    assert refused == [other], refused


def test_her_own_move_and_their_answer_are_not_one_change_that_lengthens_her_wait() -> None:
    """LIVE 7 December 2026 the wait between her looks grew from 0.5 s to about 5 s over a game, and each of Stockfish's
    moves took her a median 6.4 s to see: the first look of each wait differed from the board as it last stood still
    (her own move, made before the wait), their answer landed before the next look, and the two were counted as one
    change lasting the whole wait. The longest of the last eight sets the next wait, so each pair lengthened it."""
    app = BoardApplication(NOBODYS_GAME, seed=5)

    async def run() -> list[float]:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        seat.settles = HowLongItSettles(0.2)
        waits = []
        for _turn in range(4):
            still = app.draw()
            seat.last_still = seat.looks.read(still, seat.lattice, settled=True).says()
            mine = next(m for m in moves(NOBODYS_GAME, app.position) if m.taken_at is None)
            app.make(mine)
            made = app.draw()
            answer = next(m for m in moves(NOBODYS_GAME, app.position) if m.taken_at is None)
            app.make(answer)
            answered = app.draw()
            pictures = [made, answered]
            looks = {"n": 0}

            async def look(pictures=pictures, looks=looks):
                await asyncio.sleep(0.05)
                looks["n"] += 1
                return pictures[min(looks["n"], len(pictures)) - 1]

            assert await playing._seen_still(seat, look) is not None
            waits.append(seat.settles.wait())
        return waits

    waits = asyncio.run(run())
    assert max(waits) <= 0.2, waits
