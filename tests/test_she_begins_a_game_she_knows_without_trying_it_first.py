"""At a board whose pieces she knows and whose games are hers to open, she begins at once: no wait for the other side to
go first, and one piece picked up to see that a game is on (core/agency/playing_pieces_by_kind.py).

LIVE 21 December 2026, her 42nd game against Stockfish in En Croissant: 6 s waited for a first move that was hers, then
six pieces picked up in 5 s, before she began to think. To somebody watching, she clicked about the board.
"""
from __future__ import annotations

import asyncio

import pytest

import core.agency.playing_pieces_by_kind as playing
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit


def _begun(monkeypatch, *, opens: bool | None, seen: int, waits_s: float,
           shut: bool = False) -> tuple[dict, list[int], list[tuple[int, int]], float]:
    """A game begun: what came of it, her moves made at each piece she picked up, those pieces, and how long after she
    sat down the first one was."""
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", waits_s)
    monkeypatch.setattr(playing, "_times_offered", lambda learned, kind: seen)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    asked = playing._offers_for
    picked: list[tuple[int, int]] = []
    made: list[int] = []
    at: list[float] = []

    async def run() -> dict:
        app = BoardApplication(CHESS, seed=1, square=64)
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        seat.opens = opens
        sat_down = asyncio.get_running_loop().time()

        async def offers(seat, look, click, picture, square, *args, **kwargs):
            at.append(asyncio.get_running_loop().time() - sat_down)
            picked.append(square)
            made.append(len(app.last))
            return set() if shut else await asked(seat, look, click, picture, square, *args, **kwargs)

        monkeypatch.setattr(playing, "_offers_for", offers)
        stop = asyncio.Event()
        beside = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=4.0, thinks_s=0.1,
                                                     say=lambda line: None)
        finally:
            stop.set()
            await beside

    return asyncio.run(run()), made, picked, at[0]


def test_a_game_hers_to_open_on_a_board_she_knows_begins_with_one_piece_picked_up(monkeypatch) -> None:
    came, made, picked, first = _begun(monkeypatch, opens=True, seen=playing.SEEN_ENOUGH, waits_s=30.0)
    assert came["moves"] >= 1 and first < 2.0
    before_a_move = [square for square, moved in zip(picked, made, strict=True) if not moved]
    # The one picked up to see that a game is on, and the one she then moves.
    assert len(set(before_a_move)) <= 2, before_a_move


def test_a_piece_she_has_yet_to_learn_is_still_picked_up(monkeypatch) -> None:
    _came, made, picked, _first = _begun(monkeypatch, opens=True, seen=0, waits_s=30.0)
    assert len({square for square, moved in zip(picked, made, strict=True) if not moved}) >= playing.PROBES_A_TURN


def test_who_goes_first_is_waited_for_where_her_record_does_not_say(monkeypatch) -> None:
    _came, _made, _picked, first = _begun(monkeypatch, opens=None, seen=playing.SEEN_ENOUGH, waits_s=1.0)
    assert first >= 1.0


def test_a_board_that_offers_nothing_is_found_out_by_more_than_one_piece(monkeypatch) -> None:
    came, _made, picked, _first = _begun(monkeypatch, opens=True, seen=playing.SEEN_ENOUGH, waits_s=1.0, shut=True)
    assert came["ended"] == "not taking moves" and len(picked) == playing.PROBES_A_TURN
