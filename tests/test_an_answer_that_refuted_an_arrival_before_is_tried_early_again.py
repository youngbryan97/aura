"""An answer that has refuted a piece's arrival on a square before is tried early when that arrival comes again.

Her search already tried first the one answer that last refuted each move (its countermove). It now also keeps, for
each arrival (a piece of a kind and side coming to a square) and each answer to it (the same), how often the answer
refuted it, and puts quiet answers forward by that, beside how often each move has been best anywhere (habit
follow_up). Nothing in it knows a game: an arrival is a kind, a side and a square. Measured on her kept weights in her
model of chess, 28 November 2026: 0.520 and 0.525 over 300 games from two sets of openings, 0.528 over 180 at five
times the look.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from core.agency.searching_by_kind import first_weights, search
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

QUIET = from_fen("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - -")


def _looked(follow_up: float):
    weights = replace(first_weights(CHESS), habits={"follow_up": follow_up})
    found = search(CHESS, QUIET, seconds=60.0, nodes=200_000, weights=weights)
    # How many positions its table settled too: two orders of looking can come to the same line in the same count.
    return found.nodes, found.score, found.accounting["tt_hits"], [(m.start, m.end) for m in found.line]


def test_what_answered_an_arrival_before_changes_the_order_she_looks_in() -> None:
    pytest.importorskip("aura_board_search")
    assert _looked(1.0) != _looked(0.0)
    assert _looked(1.0) == _looked(1.0), "a counted search is the same search each time"
