"""Whether a side can force a win, shown by proof-number search and played out before it is believed.

Her search (rust_extensions/aura_board_search) answers what a position is worth as far as it looks. ``prove`` answers
another question: can this side force a win whatever the other side does? It is depth-first proof-number search
(Nagai 2002) over the rules alone, and a win it shows is played out against every answer on the real line before it is
reported, so that a position kept from another line, or a repeat, cannot make a win that is not there.

Measured 3 December 2026 on the 196 positions of her games where Stockfish announced a forced mate, 200,000 positions
each: 157 proven and every proof held when played out; none of 142 positions Stockfish put within 40 hundredths of a
piece was proven won for either side. Two faults were found by the playing out before that: it took the first move
marked won and went round in a circle until a repeat ended it, and the table put out positions that finished proofs
were made of.
"""
from __future__ import annotations

import pytest

from core.agency.pieces_by_their_kind import FIRST, SECOND, Position, after, moves, outcome
from core.agency.searching_by_kind import described, placed
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, from_fen

engine = pytest.importorskip("aura_board_search")


def _proved(family, position: Position, nodes: int = 50_000, attacker: int | None = None) -> dict:
    return engine.prove(described(family), placed(position, []), nodes, attacker=attacker)


def test_a_win_in_one_move_is_proven_with_the_move_that_wins() -> None:
    position = from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    got = _proved(CHESS, position)
    assert got["proven"] and not got["disproven"], got
    assert got["plies"] == 1
    start_row, start_column, end_row, end_column, _becomes = got["move"]
    move = next(m for m in moves(CHESS, position) if m.start == (start_row, start_column) and m.end == (end_row, end_column))
    assert outcome(CHESS, after(CHESS, position, move)) == f"won:{FIRST}"


def test_a_win_two_moves_away_is_proven_and_never_shorter_than_it_is() -> None:
    # One rook shuts the seventh row, the other mates on the eighth; neither rook mates at once.
    position = from_fen("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1")
    got = _proved(CHESS, position)
    assert got["proven"], got
    assert got["plies"] >= 3


def test_a_candidate_win_carries_no_playable_move_if_replay_runs_out_of_budget() -> None:
    position = from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    got = engine.prove(described(CHESS), placed(position, []), 50_000, verify_nodes=1)
    assert got["shown_but_not_held"] and not got["proven"] and got["move"] is None, got


def test_where_the_other_side_is_to_move_every_answer_must_lose() -> None:
    position = from_fen("7k/R7/8/8/8/8/8/1R4K1 b - - 0 1")
    got = _proved(CHESS, position, attacker=FIRST)
    assert got["proven"] and got["move"] is None, got
    assert got["plies"] >= 2
    assert not _proved(CHESS, position, attacker=SECOND)["proven"]


def test_a_side_left_no_move_and_not_attacked_has_not_lost() -> None:
    stalemate = from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    got = _proved(CHESS, stalemate, attacker=FIRST)
    assert not got["proven"] and got["disproven"], got


def test_nothing_is_proven_won_from_the_start() -> None:
    start = CHESS.the_start()
    for side in (FIRST, SECOND):
        got = _proved(CHESS, start, nodes=20_000, attacker=side)
        assert not got["proven"] and not got["shown_but_not_held"], got


def test_a_game_with_other_pieces_and_other_ends_is_proved_by_the_same_search() -> None:
    # Draughts: a man takes the other side's last piece by leaping over it, and a side with no move has lost.
    position = Position(cells={(2, 2): (FIRST, "M"), (3, 3): (SECOND, "M")}, turn=FIRST, unmoved=frozenset())
    got = _proved(DRAUGHTS, position)
    assert got["proven"] and got["plies"] == 1, got
    assert got["move"][:4] == (2, 2, 4, 4)
    assert not _proved(DRAUGHTS, position, attacker=SECOND)["proven"]
