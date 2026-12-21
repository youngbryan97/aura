"""A situation she has given a full look in a game is answered from it in the next game that comes back to it
(core/agency/thinking_before_it_comes.py, ``Prepared.thought_through``).

LIVE 21 December 2026, asked to play Stockfish, she looked 68 s at the position every game begins from. Her judgement
had not changed since 18 December nor her rules since the 19th, and she had looked at it as long in each game before.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency.her_judgement_as_it_goes import HerJudgement
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import after, moves
from core.agency.playing_pieces_by_kind import (
    _a_place,
    _at_her_turn,
    _Game,
    _kept_for_the_next_game,
    _Rehearsing,
    _worked_out_ahead,
)
from core.agency.searching_by_kind import Found
from core.agency.thinking_before_it_comes import KEPT_AT_MOST, Prepared
from core.agency.what_a_kind_is_worth import first_weights
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, NOBODYS_GAME

pytestmark = pytest.mark.unit

START, WEIGHTS = CHESS.the_start(), first_weights(CHESS)
LEGAL = moves(CHESS, START)


def _game() -> _Game:
    return _Game(learned=HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, dict(START.cells)), believed=START)


def _look(*depths_ms: float, ran_ms: float, of_its_own_s: float | None = None, threads: int = 4) -> Found:
    """A look at the start that finished a depth at each of ``depths_ms`` and ended at ``ran_ms``."""
    own = threads * ran_ms / 1000.0 if of_its_own_s is None else of_its_own_s
    return Found(LEGAL[3], 12, len(depths_ms), 1000, [LEGAL[3]], accounting={
        "iterations": [(depth, 12, False, ms, 0.5) for depth, ms in enumerate(depths_ms, 1)],
        "took": {"ms": ran_ms, "threads": threads, "own_s": own}})


def _kept(look: Found, share: float, prepared: Prepared | None = None) -> Prepared:
    prepared = Prepared() if prepared is None else prepared
    asyncio.run(_kept_for_the_next_game(prepared, _game(), CHESS, WEIGHTS, LEGAL, LEGAL[3], look, look, share))
    return prepared


def _now(prepared: Prepared, share: float, family=CHESS, weights=WEIGHTS) -> str | None:
    found = _worked_out_ahead(prepared, _game(), family, weights, moves(family, START), share)
    return None if found is None else found.by


def test_a_look_that_ran_its_share_is_her_answer_while_another_would_get_no_deeper() -> None:
    # Depths done at 20 s and 45 s of a 60 s look: the next takes 25 s at least, so it is done at 70 s at the soonest.
    prepared = _kept(_look(20_000, 45_000, ran_ms=60_000), share=60.0)
    assert _now(prepared, 60.0) == "worked out ahead" and _now(prepared, 69.0) == "worked out ahead"
    assert _now(prepared, 30.0) == "worked out ahead"
    assert _now(prepared, 71.0) == "worked out ahead, to check"


def test_a_look_that_ended_of_itself_stands_for_the_share_that_would_end_it_past_its_next_depth() -> None:
    # It settled at 20 s of a 60 s share, a depth done as it ended and one 5 s before it: the next at 25 s.
    prepared = _kept(_look(15_000, 20_000, ran_ms=20_000), share=60.0)
    assert _now(prepared, 74.0) == "worked out ahead" and _now(prepared, 76.0) == "worked out ahead, to check"


def test_a_look_the_machine_was_too_busy_for_is_not_kept() -> None:
    # Four searchers for a minute: three processors' worth is a searcher going without, less is a look cut short.
    assert not _kept(_look(20_000, 45_000, ran_ms=60_000, of_its_own_s=150.0), 60.0).answers
    assert _kept(_look(20_000, 45_000, ran_ms=60_000, of_its_own_s=181.0), 60.0).answers
    assert not _kept(_look(45_000, ran_ms=60_000), 60.0).answers
    assert not _kept(Found(LEGAL[3], 0, 0, 0, [LEGAL[3]], by="the only move"), 60.0).answers


def test_under_other_rules_or_another_judgement_it_is_only_checked() -> None:
    prepared = _kept(_look(20_000, 45_000, ran_ms=60_000), share=60.0)
    other = first_weights(CHESS)
    other.worth = {kind: worth + 1.0 for kind, worth in other.worth.items()}
    assert _now(prepared, 60.0, weights=other) == "worked out ahead, to check"
    grown = replace(CHESS, count_to_draw=CHESS.count_to_draw + 1)
    assert _now(prepared, 60.0, family=grown) == "worked out ahead, to check"


@pytest.fixture
def record(monkeypatch):
    """What her record holds beside it, with an answer worked out between games there; and what reads it again."""
    from core.runtime import what_she_learned
    from core.skills import screen_pursuit_board_of_pieces as board

    beside: dict[tuple[str, str], bytes] = {}
    monkeypatch.setattr(what_she_learned, "recall_beside", lambda name, part: beside.get((name, part)))
    monkeypatch.setattr(what_she_learned, "remember_beside",
                        lambda name, part, data, **_kw: beside.__setitem__((name, part), data) or True)
    monkeypatch.setattr(what_she_learned, "remember", lambda *_a, **_k: False)
    where = board._her_record("a board"), board._PREPARED
    beside[where] = Prepared(answers={"worked out between games": {"move": "a", "at": 1.0}}).as_bytes()
    return lambda: Prepared.from_bytes(beside[where])


def test_each_look_is_in_her_record_as_soon_as_it_is_made(record) -> None:
    """LIVE 21 December 2026 a game was cut short by a restart and what she had thought through in it was lost, so the
    next one began with the same look: 84 s before her first move."""
    from core.skills import screen_pursuit_board_of_pieces as board

    prepared = Prepared()
    prepared.put_down = lambda: board._keep_worked_out("a board", prepared)
    _kept(_look(20_000, 45_000, ran_ms=60_000), share=60.0, prepared=prepared)
    assert set(record().answers) == {"worked out between games", *prepared.answers} and not prepared.in_play
    assert _now(record(), 60.0) == "worked out ahead"


def test_a_games_looks_join_what_her_record_holds_by_its_end(record) -> None:
    from core.skills import screen_pursuit_board_of_pieces as board

    prepared = _kept(_look(20_000, 45_000, ran_ms=60_000), share=60.0)
    looks = type("Looks", (), {"as_memory": lambda self: {}})()
    board._keep_what_she_learned("a board", looks, None, None, prepared=prepared)

    held = record()
    assert set(held.answers) == {"worked out between games", *prepared.answers} and not prepared.in_play
    assert _now(held, 60.0) == "worked out ahead"


def test_a_kept_look_is_judged_as_unsteady_as_it_was_when_she_made_it() -> None:
    """LIVE 21 December 2026 what a draw was worth to her at her second turn was one thing after a look at her first
    and another after an answer from her record, so no answer kept past the first turn stood as it was."""
    first, again = _game(), _game()
    first.judgement = HerJudgement(playing.PLAYING, instance=first.instance)
    first.judgement.read(12.0, 7.0)
    prepared, look = Prepared(), _look(20_000, 45_000, ran_ms=60_000)
    asyncio.run(_kept_for_the_next_game(prepared, first, CHESS, WEIGHTS, LEGAL, LEGAL[3], look, look, 60.0))
    found = _worked_out_ahead(Prepared.from_bytes(prepared.as_bytes()), again, CHESS, WEIGHTS, LEGAL, 60.0)
    asyncio.run(_at_her_turn(again, found, 0.0, 60.0, None, lambda _said: None))
    assert again.judgement.unsteadiness == first.judgement.unsteadiness == [7.0]

    def a_draw_is_worth(game: _Game) -> float:
        rehearsing = _Rehearsing(None)
        rehearsing.plays_on(game)
        return rehearsing.draw_worth

    assert a_draw_is_worth(again) == a_draw_is_worth(first) == -7.0


def test_in_a_game_the_turn_a_kept_look_answers_is_among_her_judgements(monkeypatch) -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5, leaves_it_going=True)
    for name, seconds in (("STILL_S", 0.02), ("OFFERS_SHOW_S", 0.01), ("WAITS_FOR_THE_FIRST_MOVE_S", 0.2)):
        monkeypatch.setattr(playing, name, seconds)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    monkeypatch.setattr(playing, "_worked_out_ahead", lambda prepared, game, family, weights, legal, share: Found(
        legal[0], 12, 30, 0, [legal[0]], by="worked out ahead", unsteady=7,
        accounting={"judged": "in a game"}) if not game.made else None)
    judged: list[list[float]] = []
    monkeypatch.setattr(playing, "_judged", lambda game, *_a: judged.append(list(game.judgement.unsteadiness)))

    async def run() -> None:
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            await playing.play_pieces_by_kind(playing.a_board_of_two_sides_at_its_start(app.draw()), app.look, app.click,
                                              seconds=4.0, thinks_s=0.1, say=lambda _said: None, prepared=Prepared())
        finally:
            stop.set()
            await answering

    asyncio.run(run())
    assert judged and judged[0] == [7.0], "the kept look counts as soon as it is played"
    # Each later turn adds its own to it, or nothing where there was one move to make and so no look.
    assert all(after[:len(before)] == before and len(after) - len(before) in (0, 1)
               for before, after in zip(judged, judged[1:], strict=False)), judged


def test_an_answer_with_no_look_of_hers_behind_it_is_no_judgement_of_the_game() -> None:
    prepared = _kept(_look(20_000, 45_000, ran_ms=60_000), share=60.0)
    assert "unsteady" not in next(iter(prepared.answers.values()))
    assert not _worked_out_ahead(prepared, _game(), CHESS, WEIGHTS, LEGAL, 60.0).accounting


def test_more_than_are_kept_lets_the_oldest_go() -> None:
    held = Prepared(answers={str(n): {"at": float(n)} for n in range(KEPT_AT_MOST)})
    held.with_the_game({"new": {"at": 1e12}})
    assert len(held.answers) == KEPT_AT_MOST and "new" in held.answers and "0" not in held.answers


def test_a_position_further_on_is_kept_under_its_own_name() -> None:
    prepared, game = _kept(_look(20_000, 45_000, ran_ms=60_000), share=60.0), _game()
    game.believed = after(CHESS, after(CHESS, START, LEGAL[0]), moves(CHESS, after(CHESS, START, LEGAL[0]))[0])
    assert _a_place(game.believed, dict(START.cells), CHESS) != _a_place(START, dict(START.cells), CHESS)
    assert _worked_out_ahead(prepared, game, CHESS, WEIGHTS, moves(CHESS, game.believed), 60.0) is None
