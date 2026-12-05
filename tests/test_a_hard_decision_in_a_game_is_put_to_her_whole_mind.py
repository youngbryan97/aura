"""Her turn in a game, with time to spare, is a pause in what she is doing, read by what is general: how unsteady her
look is and how far her judgement fell, against the rest of the game (core/agency/her_judgement_as_it_goes.py,
core/agency/playing_pieces_by_kind.py).

Bryan, 29 November 2026: "the ability to pause for a moment given she knows she has the time ... strategize. run
calculations ... hm, this is a tough spot" (as an example, not a scenario to write in); "Lets generalize the board
module itself too".
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.agency.in_the_middle_of_something as middle
from core.agency import playing_pieces_by_kind as playing
from core.agency.her_judgement_as_it_goes import HerJudgement, rank, stands_out
from core.agency.in_the_middle_of_something import TURN_TO, Paused
from core.agency.pieces_by_their_kind import Move
from core.agency.searching_by_kind import Found
from core.cognition.invoking_herself import Concern

pytestmark = pytest.mark.unit

CALM = [10.0, 12.0, 9.0, 11.0, 10.0, 13.0, 9.0, 12.0, 11.0, 10.0]


def test_a_value_stands_out_only_among_enough_of_its_kind_and_ranks_among_them() -> None:
    assert not stands_out(50.0, [1.0, 2.0, 1.0])
    assert stands_out(60.0, CALM) and not stands_out(13.0, CALM)
    assert rank(60.0, CALM) > 0.9 and rank(0.0, CALM) < 0.1 and rank(5.0, []) == 0.5


def _a_game(unsteady: list[float], judged: list[float]) -> playing._Game:
    game = playing._Game(learned=None, believed=None)  # type: ignore[arg-type]
    game.judgement = HerJudgement(playing.PLAYING)
    game.judgement.unsteadiness = list(unsteady)
    game.judgement.falls = [0.0] * max(0, len(judged) - 1)
    game.judgement.last = judged[-1] if judged else None
    return game


@pytest.fixture
def her_pause(monkeypatch):
    """What she does at a pause, as turning to the way the game offers; and what the pause was told came of it."""
    paused_at: list = []

    async def at_a_pause(pause, *, say=None):
        paused_at.append(pause)
        concern = pause.concern or Concern(pause.situation, "how it stands", pause.task, has_s=pause.has_s)
        found = await pause.offered[0].invoke(concern) if pause.offered else None
        return Paused(pause.task, TURN_TO, "turn", found=found, chosen=None)

    told: list = []

    async def came_of_it(paused, came):
        told.append((paused.kind, came.got))

    monkeypatch.setattr(middle, "at_a_pause", at_a_pause)
    monkeypatch.setattr(middle, "came_of_it", came_of_it)
    monkeypatch.setattr("core.runtime.work_somebody_asked_for.under_way", lambda: False)
    return paused_at, told


def test_a_hard_decision_with_time_to_spare_is_a_pause_with_a_concern_and_a_deeper_look_is_taken(her_pause) -> None:
    paused_at, told = her_pause
    game = _a_game(CALM, [20.0, 22.0, 25.0])
    first = Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=80)
    deeper = Found(Move((1, 1), (3, 1)), 10, 16, 9000, [], unsteady=5)
    looked: list[float] = []

    def looking_longer(for_s: float) -> Found:
        looked.append(for_s)
        return deeper

    chosen = asyncio.run(playing._at_her_turn(game, first, 30.0, 300.0, looking_longer, lambda _l: None))
    assert chosen is deeper and looked == [30.0]
    pause = paused_at[0]
    assert pause.task == playing.PLAYING and pause.has_s == 30.0 and pause.holds_her_hands
    assert pause.concern.kind == "a hard decision" and pause.known["unsteady"] > 0.9
    assert [w.name for w in pause.offered] == [playing.LOOKING_LONGER]
    # A game of her own, owed to nobody, is hers to put down.
    assert pause.put_down is not None
    # At her next turn, what she did is told whether her judgement held, by the deeper look's own judgement.
    asyncio.run(playing._at_her_turn(game, Found(Move((0, 0), (1, 0)), 12, 12, 100, [], unsteady=5), 30.0, 300.0,
                                     looking_longer, lambda _l: None))
    assert told == [(TURN_TO, 1.0)]


def test_every_turn_with_time_to_spare_is_a_pause_and_without_it_she_goes_on(her_pause) -> None:
    paused_at, _told = her_pause
    ordinary = Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=11)
    assert asyncio.run(playing._at_her_turn(_a_game(CALM, [20.0]), ordinary, 0.0, 300.0, None,
                                            lambda _l: None)) is ordinary
    assert paused_at == []
    asyncio.run(playing._at_her_turn(_a_game(CALM, [20.0]), ordinary, 30.0, 300.0, lambda _s: ordinary, lambda _l: None))
    # Nothing stands out, and it is still a pause: what she does there is hers.
    assert len(paused_at) == 1 and paused_at[0].concern is None


def test_a_fall_far_beyond_what_her_judgement_has_done_this_game_is_a_surprise(her_pause) -> None:
    paused_at, _told = her_pause
    game = playing._Game(learned=None, believed=None)  # type: ignore[arg-type]
    game.judgement = HerJudgement(playing.PLAYING)
    for value in [30.0, 30.0, 25.0, 28.0, 26.0, 27.0, 29.0, 25.0, 25.0, 22.0, 23.0, 21.0]:
        game.judgement.read(value, 10.0)
    fallen = Found(Move((1, 0), (2, 0)), -600, 12, 1000, [], unsteady=10)
    asyncio.run(playing._at_her_turn(game, fallen, 20.0, 300.0, lambda _s: fallen, lambda _l: None))
    assert paused_at and paused_at[0].concern.kind == "a surprise"


def test_a_game_somebody_asked_for_is_not_hers_to_put_down(her_pause, monkeypatch) -> None:
    paused_at, _told = her_pause
    monkeypatch.setattr("core.runtime.work_somebody_asked_for.under_way", lambda: True)
    asyncio.run(playing._at_her_turn(_a_game(CALM, [20.0]), Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=11),
                                     30.0, 300.0, lambda _s: None, lambda _l: None))
    assert paused_at[0].put_down is None


def test_her_judgement_held_is_measured_against_how_much_it_usually_moves() -> None:
    judgement = HerJudgement("doing something")
    for value in [10.0, 14.0, 9.0, 13.0, 10.0]:
        judgement.read(value, 1.0)
    judgement.went_on_with("what she did", 10.0, 1.0)
    # It usually moves by about four: a fall of three is her judgement holding, a fall of twenty is not.
    assert judgement.read(7.0, 1.0).held is True
    judgement.went_on_with("what she did", 7.0, 1.0)
    assert judgement.read(-13.0, 1.0).held is False


def test_successive_small_declines_still_matter_after_a_restart() -> None:
    judgement = HerJudgement("an undertaking", "same one")
    judgement.read(20, 2)
    assert judgement.read(18, 2).cumulative_fall == 0
    resumed = HerJudgement.from_memory(judgement.task, judgement.instance, judgement.as_memory())

    reading = resumed.read(16, 2)
    assert not reading.surprise
    assert reading.cumulative_fall == 4
    assert resumed.concern(reading, has_s=1).instance == "same one"
    assert resumed.read(19, 2).cumulative_fall == 0


def test_where_her_judgement_fell_furthest_is_read_from_her_judgements_alone() -> None:
    from core.agency.her_judgement_as_it_goes import where_it_fell_furthest

    assert where_it_fell_furthest([40.0, 10.0, -300.0, -320.0, -100.0], 3) == [(1, 310.0), (0, 30.0), (2, 20.0)]
    assert where_it_fell_furthest([1.0, 2.0, 3.0], 3) == []


def test_the_time_to_spare_at_a_hard_decision_is_no_more_than_any_look_may_take_with_no_clock() -> None:
    """LIVE 30 November 2026, an hour given for a game against Stockfish: a hard decision at her fortieth move was looked
    at for what was left of the hour less her share, and no move came for over seven minutes."""
    most = playing._the_most_a_look_may_take(5.0, False, None)
    assert playing._time_to_spare(3000.0, 5.0, 20, 5.0) == most
    # Where less is left than that, what is left is what she has.
    assert playing._time_to_spare(110.0, 5.0, 20, 5.0) == 10.0
    assert playing._time_to_spare(50.0, 5.0, 20, 5.0) < 0


# ── which game it is ────────────────────────────────────────────────────────


def test_a_pause_in_a_game_and_what_stands_out_in_it_are_of_that_game(her_pause) -> None:
    paused_at, _told = her_pause
    game = playing._Game(learned=None, believed=None, instance="this game")  # type: ignore[arg-type]
    for unsteady in (*(int(one) for one in CALM), 90):
        asyncio.run(playing._at_her_turn(game, Found(Move((1, 0), (2, 0)), 30, 12, 1000, [], unsteady=unsteady), 30.0, 300.0,
                                         lambda _s: None, lambda _l: None))
    assert {pause.instance for pause in paused_at} == {"this game"}
    assert paused_at[-1].concern.kind == "a hard decision" and paused_at[-1].concern.instance == "this game"


def test_each_game_is_its_own_and_one_taken_up_again_is_the_same(monkeypatch) -> None:
    """What she planned of one is judged by how that one ended, and is no plan of the next."""
    played, over = [], []

    async def play(*_how, instance="", **_more):
        played.append(instance)
        return {"ended": "won", "moves": 4, "theirs": 3}

    async def ended(task, worth, what="", *, instance=""):
        over.append((task, instance))

    monkeypatch.setattr(playing, "_play", play)
    monkeypatch.setattr(middle, "ended", ended)

    async def never(*_how, **_more):
        raise AssertionError("nothing is looked at here")

    def a_game(session=None):
        seat = SimpleNamespace(start={}, rows=8, columns=8)
        asyncio.run(playing.play_pieces_by_kind(seat, never, never, seconds=1.0, session=session))

    a_game()
    a_game()
    assert len(set(played)) == 2 and all(played)
    kept = playing.BoardSession()
    a_game(kept)
    kept.game = playing._Game(learned=None, believed=None, instance=played[-1])  # type: ignore[arg-type]
    a_game(kept)
    assert played[3] == played[2] and len(set(played)) == 3
    assert over == [(playing.PLAYING, one) for one in played]
