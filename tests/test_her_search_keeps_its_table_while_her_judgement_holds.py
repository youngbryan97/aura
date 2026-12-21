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


def test_a_table_is_made_smaller_where_a_look_is_given_less_room_and_keeps_what_was_looked_into_furthest() -> None:
    """Until 13 December 2026 a table once made large stayed so for the game, however little memory was left."""
    from core.agency.searching_by_kind import described, first_weights, placed
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    if not hasattr(engine, "room_of_the_table"):
        pytest.skip("the compiled search is built from before its table could be made smaller")
    at = placed(from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -"))
    family, weights = described(CHESS), first_weights(CHESS).as_json()
    engine.let_go_of_the_table()
    assert engine.room_of_the_table() == 0
    engine.search(family, at, weights, 60.0, hash_mb=64, deepest=14)
    assert engine.room_of_the_table() == 64
    # One that does not say how much it is to have leaves it as it is.
    engine.search(family, at, weights, 60.0, deepest=1)
    assert engine.room_of_the_table() == 64
    again = engine.search(family, at, weights, 60.0, hash_mb=4, deepest=14)
    assert engine.room_of_the_table() == 4
    engine.let_go_of_the_table()
    afresh = engine.search(family, at, weights, 60.0, hash_mb=4, deepest=14)
    assert again["nodes"] < afresh["nodes"] / 4, (again["nodes"], afresh["nodes"])


def test_a_table_made_smaller_or_let_go_gives_its_memory_back_to_the_host() -> None:
    """MEASURED 13 December 2026: given back through the allocator, all of it stayed in her process as an empty block,
    and so did each smaller table a larger one had taken the place of."""
    from core.agency.searching_by_kind import described, first_weights, placed
    from core.utils.memory_monitor import process_memory_bytes
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    if not hasattr(engine, "room_of_the_table"):
        pytest.skip("the compiled search is built from before its table gave its memory back")
    at = placed(from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -"))
    family, weights, megabyte = described(CHESS), first_weights(CHESS).as_json(), 1024 * 1024
    engine.let_go_of_the_table()
    before = process_memory_bytes()
    # A table a tenth full already lies on nearly every page of its memory.
    engine.search(family, at, weights, 60.0, hash_mb=256, deepest=15, threads=4)
    full = process_memory_bytes() - before
    assert full > 150 * megabyte, full
    engine.search(family, at, weights, 60.0, hash_mb=16, deepest=1)
    assert process_memory_bytes() - before < full - 150 * megabyte + 16 * megabyte
    engine.let_go_of_the_table()
    assert process_memory_bytes() - before < 50 * megabyte


def test_the_table_she_has_is_room_she_has_and_is_made_smaller_only_for_want_of_memory(monkeypatch) -> None:
    from types import SimpleNamespace

    from core.agency import room_for_a_look as room
    from core.runtime.optional_compute import the_hosts_floor_gb

    gigabyte, floor = 1024**3, the_hosts_floor_gb(64.0)

    def free(gigabytes: float, percent: float = 40.0):
        return SimpleNamespace(memory=lambda **_: SimpleNamespace(
            available=True, percent=percent, total_bytes=64 * gigabyte, available_bytes=int(gigabytes * gigabyte)))

    monkeypatch.setattr(room, "_KEPT_A_SECOND", 0.0)
    monkeypatch.setattr(room, "held", lambda: 4096)
    # It leaves as much as it has over the floor: kept, though this look would fill a fraction of it.
    assert room.megabytes_for(1.0, 1, observer=free(floor + 4.1)) == 4096
    # What comes back beside it takes the rest: half, and half again.
    assert room.megabytes_for(1.0, 1, observer=free(floor + 3.9)) == 2048
    assert room.megabytes_for(1.0, 1, observer=free(floor - 0.1)) == 1024
    # How full the host is, is read without her table in it.
    assert room.megabytes_for(1.0, 1, observer=free(floor + 4.1, percent=90.0)) == 4096
    assert room.megabytes_for(1.0, 1, observer=free(floor + 4.1, percent=92.0)) == room.LEAST


def test_a_look_is_given_room_for_what_it_will_keep_as_far_as_there_is_memory(monkeypatch) -> None:
    from types import SimpleNamespace

    from core.agency import room_for_a_look as room

    gigabyte = 1024**3

    def free(gigabytes: float, percent: float = 40.0):
        return SimpleNamespace(memory=lambda **_: SimpleNamespace(
            available=True, percent=percent, total_bytes=64 * gigabyte, available_bytes=int(gigabytes * gigabyte)))

    monkeypatch.setattr(room, "_KEPT_A_SECOND", 0.0)
    assert room.megabytes_for(60.0, 12, observer=free(30)) == room.LEAST, "nothing is known of her pace yet"
    # A look of a minute on twelve threads: 432 million positions, two in five of them past its horizon.
    room.noted(432_000_000, 172_800_000, 60_000, 12)
    wanted = room.megabytes_for(60.0, 12, observer=free(30))
    assert wanted * room.MEGABYTE / room.PLACE >= 259_200_000 > wanted * room.MEGABYTE / room.PLACE / 2
    assert room.megabytes_for(1.0, 1, observer=free(30)) == room.LEAST
    # What the host must keep for her is left alone, and no more is taken of the rest than is left of it.
    from core.runtime.optional_compute import the_hosts_floor_gb

    floor = the_hosts_floor_gb(64.0)
    assert room.megabytes_for(60.0, 12, observer=free(floor + 2.1)) == 1024
    assert room.megabytes_for(60.0, 12, observer=free(floor + 1.9)) == 512
    assert room.megabytes_for(60.0, 12, observer=free(floor)) == room.LEAST
    assert room.megabytes_for(60.0, 12, observer=free(1.0)) == room.LEAST
    assert room.megabytes_for(60.0, 12, observer=free(30, percent=90.0)) == room.LEAST


def test_the_most_a_look_asks_for_leaves_the_host_what_keeps_her_from_being_ended(monkeypatch) -> None:
    """LIVE 13 December 2026: 16 GB for a look at an ending of a few pieces, and her process tree at 54 GB."""
    from types import SimpleNamespace

    from core.agency import room_for_a_look as room
    from core.runtime.optional_compute import the_hosts_floor_gb

    gigabyte = 1024**3
    monkeypatch.setattr(room, "_KEPT_A_SECOND", 0.0)
    room.noted(3_000_000_000, 0, 60_000, 12)
    for free in (2.0, 4.0, 6.0, 9.0, 14.0, 24.0, 35.0, 50.0):
        seen = SimpleNamespace(memory=lambda free=free, **_: SimpleNamespace(
            available=True, percent=40.0, total_bytes=64 * gigabyte, available_bytes=int(free * gigabyte)))
        taken = room.megabytes_for(60.0, 12, observer=seen) / 1024
        assert taken * 1024 == room.LEAST or free - taken >= the_hosts_floor_gb(64.0) + taken, f"{taken} GB of {free}"
    assert taken == 16.0, "a host with plenty free gives what is asked"


def test_a_host_whose_memory_cannot_be_read_gives_the_least(monkeypatch) -> None:
    from core.agency import room_for_a_look as room

    class _Blind:
        def memory(self, **_):
            raise OSError("no reading")

    monkeypatch.setattr(room, "_KEPT_A_SECOND", 1e9)
    assert room.megabytes_for(60.0, 12, observer=_Blind()) == room.LEAST


def test_a_look_says_what_it_had_and_what_it_took(monkeypatch) -> None:
    """Two looks of hers seven minutes apart used as many cores, and one went through a thirteenth of the positions: what
    each was given, how long it had the processors and what it waited for is kept with what it found."""
    from core.agency import room_for_a_look
    from core.agency.searching_by_kind import search
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

    monkeypatch.setattr(room_for_a_look, "megabytes_for", lambda *_asked, **_more: 64)
    position = from_fen("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ -")

    found = search(CHESS, position, seconds=0.3, threads=2)

    took = found.accounting["took"]
    assert took["threads"] == 2 and took["room_mb"] == 64 and took["ms"] >= 250
    assert took["own_s"] > 0.0 and took["system_s"] >= 0.0 and took["pages_waited_for"] >= 0


def test_her_first_look_after_a_restart_has_the_room_her_last_looks_had(monkeypatch) -> None:
    """LIVE 21 December 2026 her opening look of a game had 64 MB for 700 million positions, and every later one 4 to
    8 GB: how fast she looks was known only to the process that had looked."""
    from types import SimpleNamespace

    from core.agency import room_for_a_look as room

    host = SimpleNamespace(memory=lambda **_: SimpleNamespace(available=True, percent=20.0, total_bytes=64 * 1024**3,
                                                              available_bytes=50 * 1024**3))
    monkeypatch.setattr(room, "held", lambda: 0)
    monkeypatch.setattr(room, "_KEPT_A_SECOND", None)
    assert room.megabytes_for(60.0, 16, observer=host) == room.LEAST, "she has never looked"
    room.noted(700_000_000, 220_000_000, 73_000, 16)
    room.kept()
    here = room.megabytes_for(60.0, 16, observer=host)
    assert here > 16 * room.LEAST
    monkeypatch.setattr(room, "_KEPT_A_SECOND", None)
    assert room.megabytes_for(60.0, 16, observer=host) == here
