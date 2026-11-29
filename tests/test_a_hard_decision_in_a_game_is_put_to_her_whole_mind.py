"""Where her own look says a decision in a game is hard, or the game surprised her, and she has time to spare, her
whole mind may turn to a part of herself for it (core/agency/playing_pieces_by_kind.py, core/cognition/invoking_herself.py).

Bryan, 29 November 2026: "the ability to pause for a moment given she knows she has the time ... strategize. run
calculations ... hm, this is a tough spot" (as an example, not a scenario to write in); the goal is still to beat the
strongest player she meets, by what is general.
"""
from __future__ import annotations

import asyncio

import pytest

import core.cognition.invoking_herself as herself
from core.agency import playing_pieces_by_kind as playing
from core.agency.searching_by_kind import Found
from core.cognition.invoking_herself import Invoked
from core.agency.pieces_by_their_kind import Move

pytestmark = pytest.mark.unit


def test_a_value_stands_out_only_among_enough_of_its_kind() -> None:
    assert not playing._stands_out(50.0, [1.0, 2.0, 1.0])
    calm = [10.0, 12.0, 9.0, 11.0, 10.0, 13.0, 9.0, 12.0, 11.0, 10.0]
    assert playing._stands_out(60.0, calm) and not playing._stands_out(13.0, calm)


def _a_game(unsteady: list[float], judged: list[int]) -> playing._Game:
    game = playing._Game(learned=None, believed=None)  # type: ignore[arg-type]
    game.unsteadiness = list(unsteady)
    game.judged = [("place", "a-b", score) for score in judged]
    game.falls = [0.0] * max(0, len(judged) - 1)
    return game


@pytest.fixture
def her_mind(monkeypatch):
    """Her whole mind, as one that turns to the way the game offers, and what it was asked."""
    asked: list[tuple] = []

    async def invoked(concern, *, offered=(), say=None):
        asked.append((concern, offered))
        found = await offered[0].invoke(concern)
        return Invoked(concern, offered[0].name, found, 0.0, heard="heard")

    monkeypatch.setattr(herself, "invoked", invoked)
    told: list[tuple] = []
    monkeypatch.setattr(herself, "came_of", lambda turned, good: told.append((turned.way, good)))
    return asked, told


def test_a_hard_decision_with_time_to_spare_is_put_to_her_mind_and_a_deeper_look_is_taken(her_mind) -> None:
    asked, told = her_mind
    game = _a_game([10.0, 12.0, 9.0, 11.0, 10.0, 13.0, 9.0, 12.0, 11.0, 10.0], [20, 22, 25])
    first = Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=80)
    deeper = Found(Move((1, 1), (3, 1)), 10, 16, 9000, [], unsteady=5)
    looked: list[float] = []

    def looking_longer(for_s: float) -> Found:
        looked.append(for_s)
        return deeper

    chosen = asyncio.run(playing._turned_to_herself_where_it_is_hard(game, first, 30.0, looking_longer, lambda _l: None))
    assert chosen is deeper and looked == [30.0]
    concern, offered = asked[0]
    assert concern.kind == "a hard decision" and concern.task == playing.PLAYING and concern.has_s == 30.0
    assert [w.name for w in offered] == [playing.LOOKING_LONGER]
    # At her next turn, what it judged is told whether it held.
    asyncio.run(playing._turned_to_herself_where_it_is_hard(game, Found(Move((0, 0), (1, 0)), 12, 12, 100, [],
                                                                         unsteady=5), 30.0, looking_longer,
                                                             lambda _l: None))
    assert told == [(playing.LOOKING_LONGER, True)]


def test_without_time_to_spare_or_where_nothing_stands_out_she_goes_on(her_mind) -> None:
    asked, _told = her_mind
    calm = [10.0, 12.0, 9.0, 11.0, 10.0, 13.0, 9.0, 12.0, 11.0, 10.0]
    hard = Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=80)
    ordinary = Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=11)
    assert asyncio.run(playing._turned_to_herself_where_it_is_hard(_a_game(calm, [20]), hard, 0.0, None,
                                                                   lambda _l: None)) is hard
    assert asyncio.run(playing._turned_to_herself_where_it_is_hard(_a_game(calm, [20]), ordinary, 30.0, None,
                                                                   lambda _l: None)) is ordinary
    assert asked == []


def test_a_fall_far_beyond_what_her_judgement_has_done_this_game_is_a_surprise(her_mind) -> None:
    asked, _told = her_mind
    game = _a_game([10.0] * 12, [30] * 12)
    game.falls = [0.0, 5.0, -3.0, 2.0, 1.0, -2.0, 4.0, 0.0, 3.0, -1.0, 2.0]
    fallen = Found(Move((1, 0), (2, 0)), -600, 12, 1000, [], unsteady=10)

    def looking_longer(for_s: float) -> Found:
        return Found(Move((1, 0), (2, 0)), -580, 14, 5000, [], unsteady=3)

    asyncio.run(playing._turned_to_herself_where_it_is_hard(game, fallen, 20.0, looking_longer, lambda _l: None))
    assert asked and asked[0][0].kind == "a surprise"
