"""Her search keeps its table from one look to the next, and from one game to the next, for as long as her judgement
is the same (rust_extensions/aura_board_search, kept_table). How she searches is tuned after every game; keyed by all
her weights, the table was thrown away with every game."""
from __future__ import annotations

import statistics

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


def test_what_was_looked_into_furthest_is_kept_where_there_is_room_for_little() -> None:
    """LIVE 12 December 2026 the last position to come took the place of whatever was there, however far that had been
    looked into: a look that writes each place over many times then finds next to nothing of its own work.

    Read by how many positions it takes to look as far, since the last whole depth a look ends on comes by leaps. With
    a table kept the old way these five took 1.7 times as many in a sixty-fourth of the room, and now 0.9."""
    from core.agency.searching_by_kind import described, first_weights, placed
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    weights = first_weights(CHESS).as_json()
    more = []
    for fen in ("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -",
                "r3kb1r/1bppqppp/ppn2n2/8/3P4/2P1BN1P/PP2BPP1/RN1QK2R w KQkq -",
                "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
                "rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq -",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - -"):
        at = placed(from_fen(fen))
        looked = []
        for megabytes in (1, 64):
            engine.let_go_of_the_table()
            found = engine.search(described(CHESS), at, weights, 60.0, deepest=14, hash_mb=megabytes)
            assert found["depth"] == 14
            looked.append(found["nodes"])
        more.append(looked[0] / looked[1])
    assert statistics.geometric_mean(more) < 1.35, more


def test_a_larger_table_begins_with_what_the_smaller_one_kept() -> None:
    from core.agency.searching_by_kind import described, first_weights, placed
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    at = placed(from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -"))
    weights = first_weights(CHESS).as_json()
    engine.let_go_of_the_table()
    first = engine.search(described(CHESS), at, weights, 0.5, hash_mb=8)
    larger = engine.search(described(CHESS), at, weights, 0.05, hash_mb=32)
    assert larger["depth"] >= first["depth"] - 1, "what the smaller table held was left behind"
    engine.let_go_of_the_table()
    afresh = engine.search(described(CHESS), at, weights, 0.05, hash_mb=32)
    assert afresh["depth"] < larger["depth"]


def test_a_look_is_given_room_for_what_it_will_keep_as_far_as_there_is_memory(monkeypatch) -> None:
    from types import SimpleNamespace

    from core.agency import room_for_a_look as room

    gigabyte = 1024**3

    def free(gigabytes: float, percent: float = 40.0):
        return SimpleNamespace(memory=lambda **_: SimpleNamespace(
            available=True, percent=percent, available_bytes=int(gigabytes * gigabyte)))

    monkeypatch.setattr(room, "_KEPT_A_SECOND", 0.0)
    assert room.megabytes_for(60.0, 12, observer=free(30)) == room.LEAST, "nothing is known of her pace yet"
    # A look of a minute on twelve threads: 432 million positions, two in five of them past its horizon.
    room.noted(432_000_000, 172_800_000, 60_000, 12)
    wanted = room.megabytes_for(60.0, 12, observer=free(30))
    assert wanted * room.MEGABYTE / room.PLACE >= 259_200_000 > wanted * room.MEGABYTE / room.PLACE / 2
    assert room.megabytes_for(1.0, 1, observer=free(30)) == room.LEAST
    # Two gigabytes are left to everything else, and what is over them is what there is to give.
    assert room.megabytes_for(60.0, 12, observer=free(3.1)) == 1024
    assert room.megabytes_for(60.0, 12, observer=free(1.0)) == room.LEAST
    assert room.megabytes_for(60.0, 12, observer=free(30, percent=90.0)) == room.LEAST
