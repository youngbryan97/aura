"""A game's end is seen as it comes, in what happens in the game, not waited on until her own turn says it
(core/agency/playing_pieces_by_kind.py, _how_the_game_stands_while_they_are_silent).

LIVE 29 November 2026 she mated the other player in En Croissant and waited on, rehearsing, for an answer that could not
come: an ending was read only on her own turn, where she has no move. Bryan, the same morning: "We should be looking at
this as a continously stream of events. Not turns and prompts and responses ... she should understand or see in this
stream of events that the task she was specifically doing is over and then go back to normal".
"""
from __future__ import annotations

import asyncio
import time

import pytest

import core.agency.playing_pieces_by_kind as playing
import tests.fixtures.a_board_application as fixture
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

pytestmark = pytest.mark.unit


class _ABoardThatFallsSilent(BoardApplication):
    """The other side answers her first two moves, then never again; the window says so in words, or says nothing."""

    def __init__(self, *args, says: tuple[str, str] | None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.says, self.asked = says, 0

    async def answers(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.sleep(0.02)
            if sum(1 for _ in self.made) >= 4:
                continue
            if self.position.turn != fixture.FIRST and not fixture.outcome(self.family, self.position):
                found = fixture.search(self.family, self.position, seconds=self.answers_in_s)
                if found.move is not None:
                    self.make(found.move)

    async def read_end(self, *_how) -> tuple[str, str]:
        self.asked += 1
        return self.says if self.says is not None else ("", "")


def _played(monkeypatch, says, seconds: float) -> tuple[dict, _ABoardThatFallsSilent, float]:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 1.0)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    app = _ABoardThatFallsSilent(NOBODYS_GAME, seed=5, says=says)

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        assert seat is not None
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=seconds, thinks_s=0.1,
                                                     read_end=app.read_end)
        finally:
            stop.set()
            await answering

    began = time.monotonic()
    came = asyncio.run(run())
    return came, app, time.monotonic() - began


def test_a_silence_the_window_says_is_an_end_ends_the_game(monkeypatch) -> None:
    came, app, took = _played(monkeypatch, ("won", "1-0"), seconds=60.0)
    assert came["ended"] == "won" and came["theirs"] == 2
    assert came["read_from_the_window"] == "1-0"
    # Seen as it came, not after the whole of the time the game was given.
    assert took < 30.0


def test_a_silence_the_window_says_nothing_of_is_looked_at_less_often_and_the_game_goes_on(monkeypatch) -> None:
    came, app, _took = _played(monkeypatch, None, seconds=12.0)
    assert came["ended"] == "out of time"
    # Looked at as the silence went on, each look after twice as long as the one before: a few looks, not one a turn
    # of the loop.
    assert 2 <= app.asked <= 12


@pytest.mark.parametrize("while_away", [("lost", "0-1"), ("", "")])
def test_a_game_that_ended_while_she_was_away_from_it_is_over_when_she_is_back(monkeypatch, while_away) -> None:
    """LIVE 12 December 2026 the words the window gave for an ending were taken for the ending itself, and each of the
    four times she came back to her practice game it broke off with nothing kept."""
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 1.0)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    app = _ABoardThatFallsSilent(NOBODYS_GAME, seed=5, says=None)
    asked: list[bool] = []

    async def read_end(_by_rules, _first_is_hers, *, since_she_left: bool = False) -> tuple[str, str]:
        asked.append(since_she_left)
        return while_away if since_she_left else ("", "")

    async def run() -> tuple[dict, dict]:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        session, stop = playing.BoardSession(), asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            how = {"thinks_s": 0.1, "read_end": read_end, "session": session}
            left = await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=12.0, **how)
            asked.clear()
            return left, await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=3.0, **how)
        finally:
            stop.set()
            await answering

    left, back = asyncio.run(run())
    assert left["ended"] == "out of time" and left["moves"] >= 2
    assert asked[0] is True and not any(asked[1:]), "only the first look when she is back is at what came meanwhile"
    if while_away[0]:
        assert back["ended"] == "lost" and back["read_from_the_window"] == "0-1" and len(asked) == 1
    else:
        assert back["ended"] == "out of time"


def test_a_game_that_offers_her_no_move_with_her_kept_piece_attacked_is_lost(monkeypatch) -> None:
    """LIVE 29 November 2026 the other player mated her in En Croissant; her rules gave her moves the game did not, and
    the game was told as "result unconfirmed"."""
    from types import SimpleNamespace

    attacked = {"now": True}
    family = SimpleNamespace(kinds={"k": SimpleNamespace(royal=True)})
    game = SimpleNamespace(learned=SimpleNamespace(family=lambda **_kw: family), believed=SimpleNamespace(turn=0),
                           heard_of_the_end=None)
    monkeypatch.setattr(playing, "in_check", lambda fam, position: attacked["now"])
    monkeypatch.setattr(playing, "outcome", lambda fam, position, legal: "won:1" if not legal else "")
    assert asyncio.run(playing._when_the_game_offers_no_move(game)) == "won:1"
    # Her mind was asked: the game's offers and her rules both answered.
    assert {a.faculty for a in game.heard_of_the_end.answers} >= {"what the game offers", "her rules"}
    # Not attacked: the game offering nothing may be a board not answering, and the window is to say.
    attacked["now"] = False
    assert asyncio.run(playing._when_the_game_offers_no_move(game)) == "no move"
    # A game with no piece kept safe: nothing of hers is attacked.
    family.kinds = {"p": SimpleNamespace(royal=False)}
    attacked["now"] = True
    assert asyncio.run(playing._when_the_game_offers_no_move(game)) == "no move"


def test_the_window_s_word_scores_the_faculties_that_read_the_end_otherwise() -> None:
    """Her rules said the game went on; the window said she had won: her rules are told they were wrong there, and
    their silence, which held against an ending, is told so too."""
    import core.cognition.a_decision_asked_of_her_mind as mind
    from types import SimpleNamespace

    game = SimpleNamespace(heard_of_the_end=None)
    heard = asyncio.run(playing._the_end_as_her_mind_reads_it(game, {
        "window": ("won", "1-0"), "by_her_rules": "", "silence_s": 5.0, "longer_than_any_s": 90.0}))
    assert heard.chosen == "won"
    before = mind.worth_of(playing.ENDED, "her rules")
    playing._came_of_the_end(game, "won")
    assert mind.worth_of(playing.ENDED, "her rules") < before
    assert mind.worth_of(playing.ENDED, "their silence") < before
    assert game.heard_of_the_end is None
