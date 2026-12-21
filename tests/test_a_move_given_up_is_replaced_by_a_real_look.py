"""A move she settled on is given up only where the game refuses it twice, and what replaces it comes of a look.

LIVE 18 December 2026, eleven moves into a game against Stockfish at full strength, she looked for four minutes and
chose a legal move. She picked the piece up to see it offered, the board marked nothing, and the move was set aside. All
the time her turn allows for looking was spent, so the move she played instead came of a glance at 1,024 positions. By
Stockfish's own score it took her from a pawn behind to two.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency import searching_by_kind
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import FIRST, moves
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

#: What a turn's look is given here, and all a look may take: long beside what else a turn does, which on a machine busy
#: with the rest of the suite took 0.22 s of it.
SHARE = 1.5


class _APressIsLost(BoardApplication):
    """The next ``lost`` presses on it do nothing but bring it forward."""

    lost = 0

    async def click(self, x_share: float, y_share: float) -> bool:
        if self.lost > 0:
            self.lost -= 1
            self.clicks += 1
            return True
        return await super().click(x_share, y_share)


@pytest.fixture(autouse=True)
def _a_quick_board(monkeypatch) -> None:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.2)
    monkeypatch.setattr(playing, "MOVE_SHOWS_S", 0.5)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda *args: None)


@pytest.mark.parametrize(("lost", "offered"), ((0, True), (1, True)))
def test_a_lost_press_does_not_say_a_piece_may_not_move(lost: int, offered: bool) -> None:
    app = _APressIsLost(NOBODYS_GAME, seed=5)
    seat, move = playing.a_board_of_two_sides_at_its_start(app.draw()), moves(NOBODYS_GAME, app.position)[0]
    picture, app.lost = app.draw(), lost
    squares = asyncio.run(playing._offers_for_a_move(seat, app.look, app.click, picture, move))
    assert (move.end in squares) is offered
    assert app.picked is None and not app.made, "the piece is put down again, and nothing was moved"


def test_a_move_the_game_does_not_offer_is_refused_by_two_answers(monkeypatch) -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat, allowed = playing.a_board_of_two_sides_at_its_start(app.draw()), moves(NOBODYS_GAME, app.position)
    start = allowed[0].start
    not_one = next((row, column) for row in range(app.family.rows) for column in range(app.family.columns)
                   if (row, column) not in {m.end for m in allowed if m.start == start})
    asked: list = []
    once = playing._offers_for

    async def counted(*args):
        asked.append(args[-1])
        return await once(*args)

    monkeypatch.setattr(playing, "_offers_for", counted)
    asking = lambda end: asyncio.run(playing._offers_for_a_move(  # noqa: E731
        seat, app.look, app.click, app.draw(), SimpleNamespace(start=start, end=end, via=())))
    assert not_one not in asking(not_one) and asked == [start, start]
    asked.clear()
    assert allowed[0].end in asking(allowed[0].end) and asked == [start], "a move that is offered is asked of once"


@pytest.mark.parametrize(("spares_s", "asks"), ((0.0, 1), (60.0, 2)))
def test_a_piece_is_asked_after_again_only_where_that_costs_less_than_the_look(monkeypatch, spares_s, asks) -> None:
    app = _APressIsLost(NOBODYS_GAME, seed=5)
    seat, move = playing.a_board_of_two_sides_at_its_start(app.draw()), moves(NOBODYS_GAME, app.position)[0]
    asked: list = []
    once = playing._offers_for

    async def counted(*args):
        asked.append(args[-1])
        return await once(*args)

    monkeypatch.setattr(playing, "_offers_for", counted)
    picture, app.lost = app.draw(), 1
    squares = asyncio.run(playing._offers_for_a_move(seat, app.look, app.click, picture, move, spares_s=spares_s))
    assert len(asked) == asks and (move.end in squares) is (asks == 2)


def _played(monkeypatch, app: BoardApplication, given: list[float], *, share: float, until) -> list[int]:
    """A game played, each look using all the time it is given, until ``until`` says so. The time each was given goes
    into ``given``; what comes back is where a glance was all she had time for, by the looks before it."""
    glances: list[int] = []
    real, glance = searching_by_kind.search, playing._a_glance_at_each

    def takes_all_it_is_given(*args, seconds: float, **how):
        import time

        began = time.monotonic()
        given.append(seconds)
        found = real(*args, seconds=min(seconds, 0.05), **how)
        time.sleep(max(0.0, seconds - (time.monotonic() - began)))
        return found

    def glanced(*args, **how):
        glances.append(len(given))
        return glance(*args, **how)

    monkeypatch.setattr(searching_by_kind, "search", takes_all_it_is_given)
    monkeypatch.setattr(playing, "_a_glance_at_each", glanced)
    monkeypatch.setattr(playing, "_the_most_a_look_may_take", lambda *_args: share)
    monkeypatch.setattr(playing, "_looks_first", lambda *_args, **_how: True)

    async def run() -> None:
        seat, stop = playing.a_board_of_two_sides_at_its_start(app.draw()), asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        # Its end is far off: near it, each turn's share is what is left over the moves she still expects.
        play = asyncio.create_task(playing.play_pieces_by_kind(seat, app.look, app.click, seconds=3600.0,
                                                               say=lambda _line: None, thinks_s=share))
        while not play.done() and not until():  # noqa: ASYNC110 - what is waited for is hers to do
            await asyncio.sleep(0.02)
        assert until(), f"her play ended before it came to that: {play.result()}"
        play.cancel()
        stop.set()
        await asyncio.gather(play, answering, return_exceptions=True)

    asyncio.run(run())
    return glances


def test_the_look_that_replaces_a_move_not_offered_has_a_turns_share(monkeypatch) -> None:
    app, once, refused, given = BoardApplication(NOBODYS_GAME, seed=5), playing._offers_for_a_move, [], []

    async def withheld(seat, look, click, picture, move, **how):
        squares = await once(seat, look, click, picture, move, **how)
        assert how["spares_s"] == float("inf"), "with no clock to keep, asking again is never too dear"
        if not refused and app.made:
            refused.append((move, len(app.made), len(given)))
            return squares - {playing._landing(move)}
        return squares

    monkeypatch.setattr(playing, "_offers_for_a_move", withheld)
    glances = _played(monkeypatch, app, given, share=SHARE,
                      until=lambda: bool(refused) and len(app.made) > refused[0][1])
    move, made_by_then, looks_by_then = refused[0]
    assert app.made[made_by_then] != move, "the move withheld is not the one played"
    assert not glances and max(given[looks_by_then:], default=0.0) >= SHARE / 2, (given, glances, looks_by_then)


def test_the_look_that_replaces_a_move_not_taken_has_a_turns_share(monkeypatch) -> None:
    app, send, by_hand = BoardApplication(NOBODYS_GAME, seed=5), playing._send_move, playing._by_hand
    lost, given = [], []

    async def not_taken(seat, click, picture, move, *rest):
        if not lost and app.made:
            lost.append((move, len(app.made), len(given)))
            return True
        return await send(seat, click, picture, move, *rest)

    async def nor_by_hand(seat, click, picture, move, wait_s):
        return True if lost and move == lost[0][0] else await by_hand(seat, click, picture, move, wait_s)

    monkeypatch.setattr(playing, "_send_move", not_taken)
    monkeypatch.setattr(playing, "_by_hand", nor_by_hand)
    glances = _played(monkeypatch, app, given, share=SHARE, until=lambda: bool(lost) and len(app.made) > lost[0][1])
    looks_by_then = lost[0][2]
    assert len(app.made) > lost[0][1], "she goes on after it"
    assert not glances and max(given[looks_by_then:], default=0.0) >= SHARE / 2, (given, glances, looks_by_then)


def test_an_answer_lost_to_one_press_teaches_her_nothing_of_how_a_piece_goes(monkeypatch) -> None:
    app, once, went_nowhere = _APressIsLost(NOBODYS_GAME, seed=5), playing._offers_for_a_move, []
    learns = HowThePiecesMove.offered

    def offered(self, position, square, squares, family=None):
        if position.turn == FIRST and not squares:
            went_nowhere.append(square)
        return learns(self, position, square, squares, family=family)

    async def after_a_lost_press(*args, **how):
        app.lost = 1
        return await once(*args, **how)

    monkeypatch.setattr(HowThePiecesMove, "offered", offered)
    monkeypatch.setattr(playing, "_offers_for_a_move", after_a_lost_press)
    _played(monkeypatch, app, [], share=0.2, until=lambda: len(app.made) >= 4)
    can_move = {m.start for m in moves(NOBODYS_GAME, NOBODYS_GAME.the_start())}
    assert len(app.made) >= 4 and not set(went_nowhere) & can_move, went_nowhere
