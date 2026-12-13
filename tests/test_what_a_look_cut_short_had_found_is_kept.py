"""A look stopped partway through a depth has found something: a move looked at whole there, and better than the best of
the depth before, is the one to make. And none of the ways her look spends less on what is unlikely hides a forced end."""
from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from core.agency.pieces_by_their_kind import after, moves
from core.agency.searching_by_kind import described, first_weights, placed
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

engine = pytest.importorskip("aura_board_search")
pytestmark = pytest.mark.unit

if "keeps_the_unfinished" not in json.loads(engine.habits_as_set()):
    pytest.skip("a build of the compiled search from before it kept what it had found", allow_module_level=True)


def _look(at, habits: dict, learned: dict | None = None, **how) -> dict:
    weights = replace(first_weights(CHESS), habits=habits, learned=learned)
    # Searched by a count of positions or to a depth, each look starts from nothing.
    return engine.search(described(CHESS), at, weights.as_json(), 120.0, **{"hash_mb": 16, "nodes": 10**8, **how})


def _positions(count: int):
    for seed in range(count):
        rng, position = random.Random(seed), CHESS.the_start()
        for _ in range(14):
            position = after(CHESS, position, rng.choice(moves(CHESS, position)))
        yield placed(position)


def test_a_move_found_in_a_depth_cut_short_is_the_one_the_whole_depth_finds_more_often() -> None:
    from tests.test_a_short_look_puts_a_position_past_the_bound import _a_learned_layer

    learned, parted, kept, let_go = _a_learned_layer(16), 0, 0, 0
    for at in _positions(8):
        for nodes in range(3000, 60000, 4000):
            on, off = (_look(at, {"keeps_the_unfinished": way}, learned, nodes=nodes)["move"] for way in (1.0, 0.0))
            if on == off:
                continue
            parted += 1
            done = _look(at, {"keeps_the_unfinished": 0.0}, learned, nodes=nodes)["depth"]
            whole = _look(at, {"keeps_the_unfinished": 0.0}, learned, deepest=done + 1)["move"]
            kept, let_go = kept + (on == whole), let_go + (off == whole)
    assert parted and kept > let_go, (parted, kept, let_go)


SPENDS_LESS = ("cuts_by_what_is_left", "hints_the_horizon", "asks_again_by_how_far", "take_first_shortens",
               "told_by_the_last", "refuted_at_once_shortens", "keeps_the_unfinished")


@pytest.mark.parametrize("fen, plies", [
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - -", 1),
    ("7k/8/5K2/8/8/8/8/6R1 w - -", 3),
    ("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - -", 5),
], ids=["one move", "two moves", "three moves"])
def test_a_forced_end_is_found_whichever_ways_of_spending_less_are_taken(fen, plies) -> None:
    at = placed(from_fen(fen))
    said = {name: _look(at, {} if name == "all of them" else {name: 0.0}, deepest=plies + 5)["score"]
            for name in ("all of them", *SPENDS_LESS)}
    assert all(score >= 999_000 for score in said.values()), said
    assert {1_000_000 - score for score in said.values()} == {plies}, said
