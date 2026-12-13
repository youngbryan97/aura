"""The moves a side may make, with the compiled search asked which leave its royal safe (core/agency/searching_by_kind.py
allowed): the same moves, in the same order, as her own rules of the game work out one by one."""
from __future__ import annotations

import random

import pytest

import core.agency.searching_by_kind as searching
from core.agency.pieces_by_their_kind import after, moves, outcome
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME, from_fen

pytestmark = pytest.mark.skipif(searching._compiled() is None, reason="the compiled search is not built")


@pytest.mark.parametrize("family", [CHESS, NOBODYS_GAME, DRAUGHTS], ids=["chess", "nobody's game", "draughts"])
def test_they_are_the_moves_her_rules_allow_in_their_order(family) -> None:
    rng, seen = random.Random(11), 0
    for _game in range(6):
        position = family.the_start()
        for _ply in range(70):
            legal = moves(family, position)
            assert searching.allowed(family, position) == legal
            seen += 1
            if outcome(family, position, legal):
                break
            position = after(family, position, rng.choice(legal))
    assert seen > 150


def test_a_side_whose_royal_stands_attacked_is_left_only_what_saves_it() -> None:
    for fen in ("4k3/8/8/8/7b/8/5P2/R3K2R w KQ -", "4k3/8/8/8/8/4r3/8/R3K2R w KQ -", "8/8/8/K2pP2r/8/8/8/7k w - d6"):
        position = from_fen(fen)
        assert searching.allowed(CHESS, position) == moves(CHESS, position)


def test_without_the_compiled_search_her_rules_say(monkeypatch) -> None:
    monkeypatch.setattr(searching, "_compiled", lambda: None)
    assert searching.allowed(CHESS, CHESS.the_start()) == moves(CHESS, CHESS.the_start())


def test_the_line_a_search_found_is_made_of_the_moves_her_rules_allow() -> None:
    position = from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -")
    found = searching.search(CHESS, position, seconds=10.0, nodes=60_000)
    assert len(found.line) >= 3 and found.line[0] == found.move
    for move in found.line:
        assert move in moves(CHESS, position)
        position = after(CHESS, position, move)
