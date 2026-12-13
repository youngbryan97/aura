"""A game is looked at for whether it is over before it is put away as unfinished, and when she comes back to one
(core/agency/playing_pieces_by_kind.py, _whether_it_is_over).

LIVE 13 December 2026 the other side's 24th move drew a practice game by standing the same for the third time. Her time
ran out 0.6 s later, and she put the game away to go on with in her next, the window saying "1/2-1/2" and "Draw". Nothing
was learned of how a game there is drawn.
"""
from __future__ import annotations

import asyncio

import pytest

import core.agency.playing_pieces_by_kind as playing
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

pytestmark = pytest.mark.unit


class _ABoardThatSaysItIsOver(BoardApplication):
    """After the other side's second answer its window reads as an ending. ``over``, the game has ended: no piece can be
    picked up any more. Otherwise the words only looked like one."""

    def __init__(self, *args, over: bool, says: tuple[str, str], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.over, self.says, self.asked, self.picked_up_after = over, says, [], 0

    def ended(self) -> bool:
        return len(self.made) >= 4

    async def answers(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            if self.ended():
                return
            await asyncio.sleep(0.02)
            if self.position.turn != playing.FIRST:
                self.make(playing.moves(self.family, self.position)[0])

    async def click(self, x_share: float, y_share: float) -> bool:
        if self.ended():
            self.picked_up_after += 1
            if self.over:
                return True
        return await super().click(x_share, y_share)

    async def read_end(self, _by_rules: str = "", _first_is_hers: bool = True, *,
                       since_she_left: bool = False) -> tuple[str, str]:
        self.asked.append(since_she_left)
        # What was there when she left does not stand out from what she comes back to.
        return self.says if self.ended() and not since_she_left else ("", "")


def _time_runs_out_at_her_third_turn(monkeypatch, app: _ABoardThatSaysItIsOver) -> None:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.2)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    her_share = playing._her_share_of_the_turn

    async def does_not_fit(*args, **kwargs):
        share, on_her_clock, fits = await her_share(*args, **kwargs)
        return share, on_her_clock, fits and not app.ended()

    monkeypatch.setattr(playing, "_her_share_of_the_turn", does_not_fit)


def _left_and_come_back_to(app: _ABoardThatSaysItIsOver, *, reads_as_she_leaves: bool = True, back: bool = False):
    async def run() -> list[dict]:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        session, stop = playing.BoardSession(), asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        how = {"thinks_s": 0.05, "session": session}
        try:
            came = [await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=60.0, **how,
                                                      read_end=app.read_end if reads_as_she_leaves else None)]
            if back:
                came.append(await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=60.0, **how,
                                                              read_end=app.read_end))
            return came
        finally:
            stop.set()
            await answering

    return asyncio.run(run())


def test_a_game_drawn_as_her_time_runs_out_is_drawn(monkeypatch) -> None:
    app = _ABoardThatSaysItIsOver(NOBODYS_GAME, seed=5, over=True, says=("drawn", "1/2-1/2"))
    _time_runs_out_at_her_third_turn(monkeypatch, app)
    learned: list[tuple] = []
    monkeypatch.setattr(playing.HowThePiecesMove, "the_window_said",
                        lambda self, ended, final, last, earlier=None: learned.append((ended, len(earlier or []))))
    came = _left_and_come_back_to(app)[0]
    assert came["ended"] == "drawn" and came["read_from_the_window"] == "1/2-1/2"
    assert (came["moves"], came["theirs"]) == (2, 2)
    assert learned == [("drawn", 4)], "how a game there is drawn is learned from it"


def test_words_that_only_look_like_an_ending_do_not_end_a_game_that_still_offers_her_a_move(monkeypatch) -> None:
    """LIVE 12 December 2026 a castling in the list of moves, "0-0", was read as a number for each side and neither the
    more, and the practice game was taken for a draw each time she came back to it."""
    app = _ABoardThatSaysItIsOver(NOBODYS_GAME, seed=5, over=False, says=("drawn", "0-0"))
    _time_runs_out_at_her_third_turn(monkeypatch, app)
    came = _left_and_come_back_to(app)[0]
    assert came["ended"] == "out of time" and app.picked_up_after > 0


def test_a_window_that_says_nothing_leaves_her_pieces_where_they_are(monkeypatch) -> None:
    app = _ABoardThatSaysItIsOver(NOBODYS_GAME, seed=5, over=False, says=("", ""))
    _time_runs_out_at_her_third_turn(monkeypatch, app)
    came = _left_and_come_back_to(app)[0]
    assert came["ended"] == "out of time" and app.picked_up_after == 0


def test_a_game_put_away_over_is_seen_to_be_over_when_she_comes_back(monkeypatch) -> None:
    app = _ABoardThatSaysItIsOver(NOBODYS_GAME, seed=5, over=True, says=("drawn", "1/2-1/2"))
    _time_runs_out_at_her_third_turn(monkeypatch, app)
    left, back = _left_and_come_back_to(app, reads_as_she_leaves=False, back=True)
    assert left["ended"] == "out of time"
    assert back["ended"] == "drawn" and app.asked[0] is True


def test_pieces_whose_answer_cannot_be_read_do_not_say_the_game_is_over(monkeypatch) -> None:
    """A press that is not made, with someone at the machine, shows nothing of what the game offers."""
    app = _ABoardThatSaysItIsOver(NOBODYS_GAME, seed=5, over=False, says=("drawn", "0-0"))
    _time_runs_out_at_her_third_turn(monkeypatch, app)
    offers = playing._offers_for

    async def unread(*args, **kwargs):
        return None if app.ended() else await offers(*args, **kwargs)

    monkeypatch.setattr(playing, "_offers_for", unread)
    assert _left_and_come_back_to(app)[0]["ended"] == "out of time"
