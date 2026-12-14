"""Among moves a better one cannot tell apart, preparation keeps the one after which the other side's answer, as a copy
of it run as the world runs it gives it, leaves her best placed by the better one's judgement
(core/agency/thinking_before_it_comes.py ``Prepared._costs_them_most``).

Bryan, 13 December 2026, after three draws against Stockfish at full strength: "Still take the winning position/the
position that most costs Stockfish." Played to what the other side is seen to do only among moves that give up no more
than the better one can tell, it costs her nothing the better one can see (safe exploitation, Ganzfried and Sandholm
2015).
"""
from __future__ import annotations

from collections import Counter

import pytest

from core.agency.games_against_another_player import place_of
from core.agency.pieces_by_their_kind import after, moves
from core.agency.playing_pieces_by_kind import _a_place, _named
from core.agency.searching_by_kind import first_weights
from core.agency.thinking_before_it_comes import Prepared, a_better_ones_look, among
from core.skills.a_judge_her_world_keeps import Said
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

JUDGE = "a program looking at 30000 positions"
#: How far the better one's judgement of the position its choice leads to moves between its two weighings.
MOVED = 10.0


class _ABetterOne:
    """A better one that chooses by ``preferred`` and weighs a position by ``worth`` for the side to move, with the move
    it would play there by ``best_after``. Its second weighing of a position is ``MOVED`` higher than its first."""

    def __init__(self, start, preferred, worth, best_after):
        self.start, self.preferred, self.worth, self.best_after = start, preferred, worth, best_after
        self.weighed: Counter = Counter()

    def __call__(self, place, offered, setting):
        named = {(m.start, m.end, m.becomes): _named(m) for m in moves(CHESS, self.start)}
        names = [named[o] for o in offered]
        return next((names.index(n) for n in self.preferred if n in names), 0)

    def weigh(self, place, offered, setting):
        place = repr(place)
        self.weighed[place] += 1
        score = self.worth[place] + (MOVED if self.weighed[place] == 2 else 0.0)
        best = self.best_after.get(place)
        return Said(score=score), (offered.index(best) if best in offered else None)


def _prepared(costs: dict[int, float], their_worth=(0.0, 5.0, 100.0)):
    """Her answer at the start, where the better one prefers her first three moves (by name) in order and holds them
    worth ``their_worth`` to the other side; and after the copy's answer to the move at ``i``, her position is worth
    ``costs[i]`` more to her than the better one held the move worth."""
    start, weights = CHESS.the_start(), first_weights(CHESS)
    three = sorted(moves(CHESS, start), key=_named)[:3]
    worth, best_after, replies = {}, {}, {}
    for i, (move, value) in enumerate(zip(three, their_worth, strict=True)):
        there = after(CHESS, start, move)
        theirs = sorted(moves(CHESS, there), key=_named)
        # The better one would answer with their first move by name; the copy answers with their second.
        best_after[repr(place_of(there))] = (theirs[0].start, theirs[0].end, theirs[0].becomes)
        replies[_a_place(there)] = theirs[1]
        worth[repr(place_of(there))] = value
        worth[repr(place_of(after(CHESS, there, theirs[1])))] = -value + costs.get(i, 0.0)
    judge = _ABetterOne(start, [_named(m) for m in three], worth, best_after)

    def answering(position, earlier, choices):
        return replies.get(_a_place(position))

    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=1, plies=1, seconds=5.0, answering=answering,
                     answering_named="a copy", by_a_better_one=JUDGE,
                     search=a_better_ones_look(judge, JUDGE, at_least=1_000))
    return prepared, prepared.answer(_a_place(start), among(moves(CHESS, start))), three


def test_of_moves_the_better_one_holds_equal_the_one_their_answer_costs_most_is_kept() -> None:
    _prepared_for, held, three = _prepared({1: 65.0})
    assert held["equals"] == [_named(three[0]), _named(three[1])], "the third is worse by more than it can tell"
    assert held["move"] == _named(three[1]) and held["costs_them"] == pytest.approx(65.0)
    assert held["margin"] == pytest.approx(MOVED) and held["reply"] is not None


def test_where_no_answer_costs_them_more_than_the_better_one_can_tell_its_choice_is_kept() -> None:
    for costs in ({}, {1: MOVED - 2}):
        _prepared_for, held, three = _prepared(costs)
        assert held["move"] == _named(three[0]) and held["costs_them"] == 0.0


def test_a_move_the_better_one_holds_worse_is_not_kept_whatever_their_answer_costs_them() -> None:
    _prepared_for, held, three = _prepared({2: 1_000.0})
    assert _named(three[2]) not in held["equals"] and held["move"] == _named(three[0])


def test_what_the_copy_answered_is_kept_as_foretold() -> None:
    prepared, _held, three = _prepared({})
    start = CHESS.the_start()
    for move in three[:2]:
        there = after(CHESS, start, move)
        assert prepared.foretold_most(_a_place(there), among(moves(CHESS, there))) == \
            _named(sorted(moves(CHESS, there), key=_named)[1])
