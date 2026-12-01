"""Her search keeps its table from one look to the next, and from one game to the next, for as long as her judgement
is the same (rust_extensions/aura_board_search, kept_table). How she searches is tuned after every game; keyed by all
her weights, the table was thrown away with every game."""
from __future__ import annotations

from dataclasses import replace

import pytest

engine = pytest.importorskip("aura_board_search")


def test_a_change_to_how_she_searches_keeps_what_her_last_look_found() -> None:
    from core.agency.searching_by_kind import described, first_weights, placed
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    position = placed(from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -"))
    weights = first_weights(CHESS)
    engine.search(described(CHESS), position, weights.as_json(), 0.3)
    # Only a habit of how she searches is different: the table her last look filled is where this one begins.
    habits = replace(weights, habits={**weights.habits, "steady_share": 0.9})
    again = engine.search(described(CHESS), position, habits.as_json(), 0.05)
    # What a position is worth is judged otherwise: only which moves were best is kept, and nothing is settled by it.
    other = replace(weights, worth={kind: value * 1.5 for kind, value in weights.worth.items()})
    afresh = engine.search(described(CHESS), position, other.as_json(), 0.05)
    # How far each got in the same time is what a kept table is for. Its count of positions settled by the table is
    # not: a look begun afresh settles as many of its own as it goes.
    assert again["depth"] > afresh["depth"], (again["depth"], afresh["depth"])
