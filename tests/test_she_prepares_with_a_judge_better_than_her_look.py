"""Where her record shows a judge better than her own look, the situations she prepares are worked out by it, and what
it worked out stands at the board (core/agency/thinking_before_it_comes.py).

Her own search cannot examine a better one: measured 3 December 2026, every examiner made of her search judged worse
two judgements that a stronger program and 240 games each showed better. A prepared answer put to her game-pace look
to check would be turned back exactly where the better one saw further.
"""
from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

import core.agency.practising_between_games as practice
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import after, moves
from core.agency.playing_pieces_by_kind import _a_place, _Game, _named, _worked_out_ahead
from core.agency.searching_by_kind import Found, first_weights
from core.agency.thinking_before_it_comes import Prepared, a_better_ones_look, among
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

JUDGE = "a program looking at 30000 positions"


def _the_last_offered(asked: list) -> object:
    def choose(place, offered, setting):
        asked.append((place, list(offered), setting))
        time.sleep(setting * 1e-6)
        return len(offered) - 1
    return choose


def test_an_answer_a_better_one_worked_out_stands_whatever_her_judgement_and_falls_with_her_rules() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)
    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=1, plies=2, seconds=0.05, search=a_better_ones_look(
        _the_last_offered([]), JUDGE, at_least=1_000), by_a_better_one=JUDGE)
    held = prepared.answer(_a_place(start), among(moves(CHESS, start)))
    assert held["by_a_better_one"] == JUDGE
    game = _Game(learned=HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, dict(start.cells)),
                 believed=start)
    assert _worked_out_ahead(prepared, game, CHESS, weights, moves(CHESS, start)).by == "worked out ahead"
    # Her own judgement changed since: the better one's answer does not rest on it.
    other = replace(weights, tempo=weights.tempo + 7)
    assert _worked_out_ahead(prepared, game, CHESS, other, moves(CHESS, start)).by == "worked out ahead"
    # Her rules changed elsewhere: it was worked out under rules she no longer plays by, and is a hint.
    grown = replace(CHESS, count_to_draw=CHESS.count_to_draw + 1)
    assert _worked_out_ahead(prepared, game, grown, weights, moves(grown, start)).by == "worked out ahead, to check"
    # Its move would bring back a situation of this game, which the better one was not shown.
    move = next(m for m in moves(CHESS, start) if _named(m) == held["move"])
    game.believed = replace(start, seen=(after(CHESS, start, move).key(),))
    assert _worked_out_ahead(prepared, game, CHESS, weights, moves(CHESS, game.believed)).by == \
        "worked out ahead, to check"


def test_her_own_answers_are_still_held_to_the_judgement_they_were_worked_out_under() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)

    def mine(family, position, **_):
        first = sorted(moves(family, position), key=_named)[0]
        return Found(first, 0, 1, 1, [first])

    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=1, plies=2, search=mine)
    game = _Game(learned=HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, dict(start.cells)),
                 believed=start)
    other = replace(weights, tempo=weights.tempo + 7)
    assert _worked_out_ahead(prepared, game, CHESS, other, moves(CHESS, start)).by == "worked out ahead, to check"


def test_what_a_weaker_look_chose_is_worked_out_again_by_a_better_one_before_the_walk_goes_past_it() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)

    def mine(family, position, **_):
        first = sorted(moves(family, position), key=_named)[0]
        return Found(first, 0, 1, 1, [first])

    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=1, plies=2, search=mine)
    held = prepared.answer(_a_place(start), among(moves(CHESS, start)))
    assert held["by_a_better_one"] == ""
    # Her own look worked out the start: a better one preparing now works it out again, and its answer replaces hers.
    asked: list = []
    prepared.prepare(CHESS, start, weights, positions=1, plies=2, seconds=0.05, search=a_better_ones_look(
        _the_last_offered(asked), JUDGE, at_least=1_000), by_a_better_one=JUDGE)
    held = prepared.answer(_a_place(start), among(moves(CHESS, start)))
    # Asked twice there: once to learn its pace, once for the answer kept.
    assert held["by_a_better_one"] == JUDGE and len(asked) == 2 and asked[0][0] == asked[1][0]
    assert held["move"] == _named(moves(CHESS, start)[-1])
    # What the better one worked out is followed: the next look goes past it, not to it again.
    prepared.prepare(CHESS, start, weights, positions=1, plies=3, seconds=0.05, search=a_better_ones_look(
        _the_last_offered(asked), JUDGE, at_least=1_000), by_a_better_one=JUDGE)
    assert len(asked) == 4 and asked[3][0] != asked[1][0]


def test_an_answer_worked_out_again_to_the_same_move_is_no_new_answer() -> None:
    """LIVE 12 December 2026 a round worked out her opening again, came to the moves she held, and was paid as if
    every game of hers would go otherwise for it."""
    start, weights = CHESS.the_start(), first_weights(CHESS)
    prepared, asked = Prepared(), []

    def round_of(judge: str, pick: int) -> list[float]:
        reached: list[float] = []

        def choose(place, offered, setting):
            asked.append(place)
            return pick

        prepared.prepare(CHESS, start, weights, positions=1, plies=2, seconds=0.05, by_a_better_one=judge,
                         search=a_better_ones_look(choose, judge, at_least=1_000), reached=reached)
        return reached

    # Every game of hers begins there: new, the answer is met by all of them.
    assert round_of("one judge", 0) == [1.0]
    assert round_of("another judge", 0) == [] and len(asked) == 4
    assert round_of("a third judge", 1) == [1.0]


def test_the_same_program_found_under_another_length_of_look_is_not_asked_again(monkeypatch) -> None:
    import core.runtime.what_she_learned as learned
    import core.skills.screen_pursuit_board_of_pieces as board
    from core.agency.games_against_another_player import place_of
    from core.skills.a_judge_her_world_keeps import the_program_of

    start, weights = CHESS.the_start(), first_weights(CHESS)
    rules = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, dict(start.cells))
    prepared = Prepared()
    family = rules.family(unseen_go_every_way=True)
    # Kept as her record of 5 December 2026 kept it, under the judge's whole name.
    prepared.prepare(family, start, weights, positions=1, plies=2, seconds=0.05, search=a_better_ones_look(
        lambda place, offered, setting: 0, "a program", at_least=1_000),
        by_a_better_one="a program, looking at 1500 positions")
    worked_out = prepared.answer(_a_place(start), among(moves(family, start)))["move"]
    record = SimpleNamespace(earned=[], better_one=object())
    monkeypatch.setattr(board, "_kept_under",
                        lambda name: {"rules": rules, "app": "anything", "rehearsal": record, "prepared": prepared})
    monkeypatch.setitem(practice._HELD, "rehearsal", None)
    monkeypatch.setattr(learned, "remember_beside", lambda *a, **k: None)
    monkeypatch.setattr(practice, "_the_other_side_as_the_world_runs_it",
                        lambda kept, name, family, first: (None, "", lambda: None))
    asked: list = []

    class _Hold:
        def __enter__(self):
            # Asked about the start again, it would answer otherwise.
            return lambda place, offered, setting: asked.append(place) or 1

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr(practice, "_the_examiner_her_record_shows",
                        lambda *a, **k: (("a program, looking at 30000 positions", _Hold), lambda: None))
    monkeypatch.setattr(practice, "PREPARED_A_ROUND", 1)
    # Rules that have seen no move doubt every one, and a doubted answer is worked out again whoever gave it.
    monkeypatch.setattr("core.agency.playing_pieces_by_kind.SEEN_TO_BELIEVE", 0)
    practice._prepare_some("anything-board-of-pieces")
    held = prepared.answer(_a_place(start), among(moves(family, start)))
    assert held["by_a_better_one"] == "a program" and held["move"] == worked_out
    # It was asked about what follows the start instead.
    assert asked and place_of(start) not in asked
    assert the_program_of("a program") == the_program_of("a program, looking at 9 positions") == "a program"


def _her_first(family, position, **_):
    first = sorted(moves(family, position), key=_named)[0]
    return Found(first, 0, 1, 1, [first])


def test_a_situation_of_theirs_is_asked_again_and_an_answer_the_copy_had_not_given_is_prepared_for() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)
    told: list = []

    def answering(position, earlier, legal):
        # Its commonest answer, and on its third ask, another.
        told.append(position)
        ordered = sorted(legal, key=_named)
        return ordered[1] if len(told) == 3 else ordered[0]

    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=3, plies=3, search=_her_first, answering=answering,
                     answering_named="a copy")
    # Asked until an answer came twice, then once more once all that answer leads to was worked out.
    assert len(told) == 3
    theirs = after(CHESS, start, sorted(moves(CHESS, start), key=_named)[0])
    for answer in sorted(moves(CHESS, theirs), key=_named)[:2]:
        then = after(CHESS, theirs, answer)
        assert prepared.answer(_a_place(then), among(moves(CHESS, then))) is not None


def test_a_copy_that_answers_at_once_is_not_asked_again_without_end() -> None:
    from core.agency.thinking_before_it_comes import KEPT_AT_MOST

    start, weights = CHESS.the_start(), first_weights(CHESS)
    told: list = []

    def answering(position, earlier, legal):
        told.append(position)
        return sorted(legal, key=_named)[0]

    Prepared().prepare(CHESS, start, weights, positions=10, plies=3, search=_her_first, answering=answering,
                       answering_named="a copy")
    assert 2 < len(told) <= KEPT_AT_MOST


def test_a_better_ones_look_plays_its_choice_among_what_is_left_and_looks_as_long_as_the_time_affords_it(
        monkeypatch) -> None:
    import core.agency.thinking_before_it_comes as before

    # A clock of its own, on which it looks at a million positions a second however busy the machine is.
    clock = [0.0]
    monkeypatch.setattr(before, "time", SimpleNamespace(**{**vars(time), "monotonic": lambda: clock[0]}))
    start = CHESS.the_start()
    asked: list = []

    def choose(place, offered, setting):
        asked.append((place, list(offered), setting))
        clock[0] += setting * 1e-6
        return len(offered) - 1

    look = a_better_ones_look(choose, JUDGE, at_least=1_000)
    legal = moves(CHESS, start)
    aside = [legal[-1]]
    found = look(CHESS, start, seconds=0.05, set_aside=aside)
    assert found.move == legal[-2] and found.by == f"looked at by {JUDGE}"
    assert all(tuple(o) != (aside[0].start, aside[0].end, aside[0].becomes) for ask in asked for o in ask[1])
    # Its pace is measured on a look at the fewest positions, whose choice is not the answer; the answer is a look at
    # as many positions as its time affords.
    assert asked[0][2] == 1_000 and asked[1][2] == pytest.approx(50_000, abs=1) and len(asked) == 2
    # Its pace known, the next look is asked once.
    look(CHESS, start, seconds=0.05)
    assert len(asked) == 3 and asked[2][2] == pytest.approx(50_000, abs=1)


@pytest.mark.parametrize("hers_first", [True, False])
def test_practice_prepares_with_the_examiner_her_record_shows_and_lets_its_copy_go(monkeypatch, hers_first) -> None:
    import core.agency.thinking_before_it_comes as before
    import core.runtime.what_she_learned as learned
    import core.skills.screen_pursuit_board_of_pieces as board
    from core.agency.pieces_by_their_kind import FIRST, SECOND

    start = CHESS.the_start()
    rules = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, dict(start.cells))
    rules.first_was_hers = hers_first
    # Her record of judges is kept with her rehearsal: the examiner is looked for there.
    record = SimpleNamespace(earned=[], better_one=object())
    monkeypatch.setattr(board, "_kept_under", lambda name: {"rules": rules, "app": "anything", "rehearsal": record})
    monkeypatch.setitem(practice._HELD, "rehearsal", None)
    monkeypatch.setattr(learned, "remember_beside", lambda *a, **k: None)
    monkeypatch.setattr(practice, "_the_other_side_as_the_world_runs_it",
                        lambda kept, name, family, first: (None, "", lambda: None))
    events: list = []
    asked: list = []

    class _Hold:
        def __enter__(self):
            events.append("held")
            return _the_last_offered(asked)

        def __exit__(self, *exc):
            events.append("let go")

    def examiner(name, kept, family, rehearsal, copies=None, first=None):
        events.append(("lined up with", first))
        assert rehearsal.better_one is record.better_one
        return (JUDGE, _Hold), lambda: events.append("closed")

    monkeypatch.setattr(practice, "_the_examiner_her_record_shows", examiner)
    seen: dict = {}
    real = before.Prepared.prepare

    def prepare(self, family, start, weights, **how):
        seen.update(how)
        return real(self, family, start, weights, **{**how, "positions": 1, "seconds": 0.05})

    monkeypatch.setattr(before.Prepared, "prepare", prepare)
    # Her first move is met in every game where she moves first, and is one of her turns in it; where they do, their
    # first answer was asked about, and that by itself changes no move of hers.
    done, paid = practice._prepare_some("anything-board-of-pieces")
    assert done == 1 and paid == pytest.approx(1.0 / practice.PREPARES_TURNS if hers_first else 0.0)
    assert seen["by_a_better_one"] == JUDGE and asked
    # Without a copy of the other side, the walk stays in the opening.
    assert seen["plies"] == practice.PREPARES_TURNS
    # The judge's board is lined up with the side that moves first at this board, as the copy's is.
    assert events == [("lined up with", FIRST if hers_first else SECOND), "held", "let go", "closed"]


def test_practice_prepares_with_her_own_look_where_her_record_shows_no_better_one(monkeypatch) -> None:
    import core.agency.thinking_before_it_comes as before
    import core.runtime.what_she_learned as learned
    import core.skills.screen_pursuit_board_of_pieces as board

    start = CHESS.the_start()
    rules = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, dict(start.cells))
    monkeypatch.setattr(board, "_kept_under", lambda name: {"rules": rules, "app": "anything"})
    monkeypatch.setattr(learned, "remember_beside", lambda *a, **k: None)
    monkeypatch.setattr(practice, "_the_other_side_as_the_world_runs_it",
                        lambda kept, name, family, first: (lambda *a: None, "a copy", lambda: None))
    monkeypatch.setattr(practice, "_the_examiner_her_record_shows",
                        lambda name, kept, family, rehearsal, copies=None, first=None: (None, lambda: None))
    seen: dict = {}
    monkeypatch.setattr(before.Prepared, "prepare", lambda self, family, start, weights, **how: seen.update(how) or 0)
    practice._prepare_some("anything-board-of-pieces")
    assert seen["search"] is None and seen["by_a_better_one"] == ""
    # With a copy of the other side to foretell its answers, the walk may go as deep as her games go.
    from core.agency.what_a_kind_is_worth import GAME_PLIES_AT_MOST

    assert seen["plies"] == GAME_PLIES_AT_MOST
