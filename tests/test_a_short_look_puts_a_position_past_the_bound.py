"""Her compiled search's short look ahead of a full one, and a learned judgement wider than it once held.

A take that a look four plies shorter already finds past the bound by margins puts the position past it, and the full
look is not made (Habits.short_look_cuts_from; ProbCut, Buro 1995, in general terms: nothing here knows what a take
is worth beyond what the rules and her judgement say). Nought leaves the search as it was, position for position.
"""
from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from core.agency.searching_by_kind import described, first_weights, placed
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

engine = pytest.importorskip("aura_board_search")

QUIET = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -"


def _a_learned_layer(hidden: int, seed: int = 3) -> dict:
    """A learned judgement of random weights: something for a quiet move to move, so that her margin is not nought."""
    rng = random.Random(seed)
    squares = CHESS.rows * CHESS.columns
    rows = {kind: [[round(rng.uniform(-5.0, 5.0), 3) for _ in range(hidden)] for _ in range(squares)]
            for kind in CHESS.kinds}
    return {"hidden": hidden, "columns": CHESS.columns, "own": rows, "theirs": rows, "first_bias": [0.0] * hidden,
            "out": [round(rng.uniform(-0.5, 0.5), 5) for _ in range(hidden)], "out_bias": 0.0}


def _counted(habits: dict, learned: dict | None = None, depth: int = 9) -> dict:
    known = json.loads(engine.habits_as_set())
    weights = replace(first_weights(CHESS), habits={name: value for name, value in habits.items() if name in known})
    if learned is not None:
        weights = replace(weights, learned=learned)
    # Searched by a count of positions, each search starts from nothing.
    return engine.search(described(CHESS), placed(from_fen(QUIET), []), weights.as_json(), 120.0, deepest=depth,
                         nodes=10**9, hash_mb=16)


def _needs(habit: str) -> None:
    if habit not in json.loads(engine.habits_as_set()):
        pytest.skip(f"a build of the compiled search from before it had {habit}")


#: Her look without the other ways it has since found of spending less, which cut much of what a short look would.
BY_ITSELF = {"cuts_by_what_is_left": 0.0, "history_passes_within": 0.0, "futile_base": 0.5, "futile_margins": 0.7,
             "futile_within": 4.0, "exchange_within": 6.0, "exchange_quiet_margins": 0.25, "exchange_takes_margins": 1.0,
             "refuted_at_once_shortens": 0.0, "take_first_shortens": 0.0, "told_by_the_last": 0.0}


def test_a_short_look_that_finds_a_take_past_the_bound_spares_the_full_one() -> None:
    """Over three judgements, for which positions a look comes to turns on each cut it makes."""
    _needs("short_look_cuts_from")
    looked = {0.0: 0, 5.0: 0}
    for seed in (3, 4, 5):
        learned = _a_learned_layer(32, seed)
        off, on = (_counted({**BY_ITSELF, "short_look_cuts_from": plies}, learned) for plies in looked)
        assert off["margin"] > 0
        assert off.get("short_look_cuts") == 0
        assert on["short_look_cuts"] > 0
        assert on["depth"] == off["depth"] == 9
        looked[0.0] += off["nodes"]
        looked[5.0] += on["nodes"]
    assert looked[5.0] < 0.9 * looked[0.0], looked


def test_a_learned_judgement_four_times_as_wide_as_before_is_read() -> None:
    _needs("flip_share")
    plain = _counted({}, depth=4)
    wide = _counted({}, learned=_a_learned_layer(1024), depth=4)
    assert wide["depth"] == 4 and wide["move"] is not None
    # Read, it changes how she judges: a layer refused at load would leave her judgement as it was.
    assert (wide["score"], wide["nodes"]) != (plain["score"], plain["nodes"])
