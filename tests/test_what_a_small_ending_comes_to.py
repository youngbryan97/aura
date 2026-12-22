"""A board with few pieces left is worked out to the end under the rules she holds, and in a game she plays it so.

Every placement of the pieces of an ending, with either side to move, is listed and worked out back from the ends her
rules give (core/agency/what_a_small_ending_comes_to.py). The rules of chess stand in for hers here, on a board of four
squares by four so the test lists a few thousand situations, not half a million.
"""
from __future__ import annotations

import json
import lzma
from dataclasses import replace

from core.agency.pieces_by_their_kind import FIRST, SECOND, Kind, Move, Position, moves
from core.agency.what_a_small_ending_comes_to import (
    Ending,
    an_ending_worked_out,
    rules_of_the_ending,
    the_ending_of,
    worked_to_the_end,
)
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

SMALL = replace(CHESS, rows=4, columns=4, start={})
HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
#: Their royal in a corner, hers two squares below it, her strongest piece one move from shutting it in.
ONE_FROM_THE_END = {(3, 0): (SECOND, "K"), (1, 0): (FIRST, "K"), (2, 3): (FIRST, "Q")}


def test_an_ending_is_worked_out_back_from_the_ends_its_rules_give() -> None:
    ending = an_ending_worked_out(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert ending.value_of(here) == 2, "won for her, one turn on"
    shut_in = Move((2, 3), (3, 3))
    assert worked_to_the_end({ending.pieces: ending}, SMALL, here, moves(SMALL, here)) == shut_in
    legal_but_slower = Move((1, 0), (0, 0))
    assert legal_but_slower in moves(SMALL, here)
    assert worked_to_the_end({ending.pieces: ending}, SMALL, here, [legal_but_slower]) is None
    after = Position(cells={**{k: v for k, v in ONE_FROM_THE_END.items() if k != (2, 3)}, (3, 3): (FIRST, "Q")},
                     turn=SECOND)
    assert ending.value_of(after) == 1, "won for her where they stand: they have no move, their royal attacked"
    again = Ending.from_bytes(ending.as_bytes())
    assert again is not None and again.value_of(here) == 2 and again.rules == ending.rules


def test_an_ending_rests_only_on_the_kinds_in_it() -> None:
    other = replace(SMALL, kinds={**SMALL.kinds, "N": Kind("N", name="anything", steps=())})
    assert rules_of_the_ending(other, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL) == \
        rules_of_the_ending(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    queen = SMALL.kinds["Q"]
    along_lines_only = replace(queen.steps[0], offsets=queen.steps[0].offsets[:4])
    weaker = replace(SMALL, kinds={**SMALL.kinds, "Q": replace(queen, steps=(along_lines_only,))})
    assert rules_of_the_ending(weaker, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL) != \
        rules_of_the_ending(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    # Worked out under rules she no longer holds for its kinds, an ending is not played from.
    ending = an_ending_worked_out(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert worked_to_the_end({ending.pieces: ending}, weaker, here, moves(weaker, here)) is None


def test_retained_endgame_rejects_corrupted_or_incompletely_sized_values() -> None:
    ending = an_ending_worked_out(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    data = ending.as_bytes()
    size = int.from_bytes(data[:4], "big")
    header = json.loads(data[4:4 + size])
    values = lzma.decompress(data[4 + size:])
    assert Ending.from_bytes(data) is not None
    for changed in (bytes([values[0] ^ 1]) + values[1:], values[:-2], values + b"\0\0"):
        assert Ending.from_bytes(data[:4 + size] + lzma.compress(changed)) is None
    header.pop("values_sha256")
    header.pop("packed")
    old_header = json.dumps(header).encode()
    assert Ending.from_bytes(len(old_header).to_bytes(4, "big") + old_header + values) is not None


def test_an_ending_read_back_is_kept_again_without_packing_it_again(monkeypatch) -> None:
    from core.agency import what_a_small_ending_comes_to as ending_module

    worked_out = an_ending_worked_out(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    first = worked_out.as_bytes()
    read = Ending.from_bytes(memoryview(first))
    packings: list[int] = []
    packs = lzma.compress
    monkeypatch.setattr(ending_module.lzma, "compress", lambda data: packings.append(1) or packs(data))
    assert read.as_bytes() == first and worked_out.as_bytes() == first and not packings
    # One made from it with anything else said of it, or other values, is packed as what it is.
    other = replace(read, worked_under="other rules")
    turned = replace(read, values=-read.values)
    assert Ending.from_bytes(other.as_bytes()).worked_under == "other rules"
    assert (Ending.from_bytes(turned.as_bytes()).values == -read.values).all() and len(packings) == 2
    read.rules = "rules it was not worked out under"
    assert Ending.from_bytes(read.as_bytes()).rules == read.rules and len(packings) == 3


def test_retained_volume_keeps_complete_tables_and_rejects_a_truncated_frame() -> None:
    from core.agency.what_a_small_ending_comes_to import endings_as_bytes, endings_from_bytes

    first = an_ending_worked_out(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    second = an_ending_worked_out(SMALL, ((FIRST, "K"), (FIRST, "R"), (SECOND, "K")))
    held = endings_as_bytes({first.pieces: first, second.pieces: second})
    assert set(endings_from_bytes(held)) == {first.pieces, second.pieces}

    boundary = 8 + int.from_bytes(held[:8], "big")
    body = held[boundary + 8:]
    cut = held[:boundary] + (len(body) + 5).to_bytes(8, "big") + body
    assert set(endings_from_bytes(cut)) == {first.pieces}


def _learned(rows: int, columns: int, start: dict):
    from core.agency.how_the_pieces_move import ROYAL_AFTER, HowThePiecesMove

    rules = HowThePiecesMove.from_the_start(rows, columns, start)
    rules.kept_off_attacked["K"] = ROYAL_AFTER + 1
    return rules


def test_the_endings_worth_working_out_are_each_royal_with_one_more_piece_of_any_kind_either_side_began_with() -> None:
    from core.agency.what_a_small_ending_comes_to import endings_worth_working_out

    endings = endings_worth_working_out(_learned(CHESS.rows, CHESS.columns, CHESS.start))
    assert len(endings) == 10 and len(set(endings)) == 10
    assert ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K")) in endings
    assert ((FIRST, "K"), (SECOND, "K"), (SECOND, "R")) in endings
    assert all(sum(1 for side, kind in e if kind == "K") == 2 for e in endings)


def test_practice_works_one_ending_out_a_round_and_keeps_them_beside_her_record(monkeypatch) -> None:
    import core.agency.practising_between_games as practice
    import core.runtime.what_she_learned as what_she_learned
    from core.agency.what_a_small_ending_comes_to import endings_from_bytes

    start = {(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (3, 3): (SECOND, "K"), (3, 2): (SECOND, "Q")}
    kept = {"rules": _learned(4, 4, start)}
    monkeypatch.setattr(practice, "_held", lambda name, written: kept)
    monkeypatch.setattr(practice, "_PLAYING", False)
    stored: dict = {}
    monkeypatch.setattr(what_she_learned, "remember_beside",
                        lambda world, what, payload: stored.__setitem__(what, payload) or True)
    assert practice._work_out_an_ending("A Board", (0, 0)) == 1
    assert practice._work_out_an_ending("A Board", (0, 0)) == 1
    assert practice._work_out_an_ending("A Board", (0, 0)) == 1
    assert practice._work_out_an_ending("A Board", (0, 0)) == 0, "all material in this small board is covered"
    kept_beside = endings_from_bytes(stored["worked-to-the-end"])
    # With the ending both lead into, which is then not worked out again for the next that leads there.
    assert set(kept_beside) == {((FIRST, "K"), (FIRST, "Q"), (SECOND, "K")), ((FIRST, "K"), (SECOND, "K"), (SECOND, "Q")),
                                ((FIRST, "K"), (SECOND, "K")), tuple(sorted(start.values()))}


def test_an_ending_is_played_from_only_where_it_was_wholly_worked_out_and_as_it_was_worked_out() -> None:
    """Suggestions of 23 November 2026: an ending past its cap held what it never listed as neither, and was used; an
    ending worked out with every piece as having moved was used where two could still cross; and a win longer than
    the count toward a draw had left was played for as a win."""
    ending = an_ending_worked_out(SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    endings = {ending.pieces: ending}
    assert ending.complete and Ending.from_bytes(ending.as_bytes()).complete
    assert worked_to_the_end({ending.pieces: replace(ending, complete=False)}, SMALL, here, moves(SMALL, here)) is None
    assert worked_to_the_end(endings, SMALL, replace(here, passable=((1, 1), (2, 1))), moves(SMALL, here)) is None
    # Won in five turns: the situations at counts 6 to 9 come before the end, and a count of ten draws it.
    class _WonInFive(Ending):
        def value_of(self, position):
            if the_ending_of(position) == self.pieces:
                return 6 if position.turn == FIRST else 5
            return None

    counted = replace(SMALL, count_to_draw=10)
    longer = {ending.pieces: _WonInFive(pieces=ending.pieces, rows=ending.rows, columns=ending.columns,
                                        rules=rules_of_the_ending(counted, ending.pieces), values=ending.values,
                                        complete=True)}
    assert worked_to_the_end(longer, counted, replace(here, count=6), moves(counted, here)) is None
    assert worked_to_the_end(longer, counted, replace(here, count=5), moves(counted, here)) is not None


def test_an_ending_rests_on_what_its_pieces_may_become() -> None:
    pawn_ending = ((FIRST, "K"), (FIRST, "P"), (SECOND, "K"))
    queen = SMALL.kinds["Q"]
    along_lines_only = replace(queen.steps[0], offsets=queen.steps[0].offsets[:4])
    weaker = replace(SMALL, kinds={**SMALL.kinds, "Q": replace(queen, steps=(along_lines_only,))})
    assert rules_of_the_ending(weaker, pawn_ending) != rules_of_the_ending(SMALL, pawn_ending)


def test_a_decisive_table_lookup_respects_repetition_history() -> None:
    repeated = replace(SMALL, repeats_to_draw=3)
    ending = an_ending_worked_out(repeated, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    endings = {ending.pieces: ending}
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    legal = moves(repeated, here)
    earlier = replace(here, cells={**here.cells, (1, 1): (SECOND, "R")}).key()
    assert worked_to_the_end(endings, repeated, replace(here, seen=(earlier, earlier)), legal)
    assert worked_to_the_end(endings, repeated, replace(here, seen=(here.key(), here.key())), legal) is None

    long_win = Position(cells={(0, 0): (FIRST, "K"), (1, 2): (FIRST, "Q"), (3, 3): (SECOND, "K")}, turn=FIRST)
    assert ending.value_of(long_win) > 2
    legal = moves(repeated, long_win)
    assert worked_to_the_end(endings, repeated, replace(long_win, seen=(here.key(),)), legal)
    assert worked_to_the_end(endings, repeated, replace(long_win, seen=(here.key(), here.key())), legal) is None


def test_a_table_does_not_erase_an_unmoved_pieces_additional_choices() -> None:
    from core.agency.what_a_small_ending_comes_to import _as_it_was_worked_out

    position = Position(cells={(0, 0): (FIRST, "K"), (1, 1): (FIRST, "P"), (3, 3): (SECOND, "K")}, turn=FIRST)
    assert _as_it_was_worked_out(SMALL, position)
    assert not _as_it_was_worked_out(SMALL, replace(position, unmoved=frozenset({(1, 1)})))


def test_numbered_board_retrograde_reports_an_expired_listing() -> None:
    import pytest

    engine = pytest.importorskip("aura_board_search")
    if not hasattr(engine, "work_out_ending"):
        pytest.skip("the compiled search is built without its working-out")
    from core.agency.searching_by_kind import described

    _, _, passes, complete, _ = engine.work_out_ending(
        described(SMALL), HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL, seconds=0,
    )
    assert not complete
    assert passes == 0


def test_parallel_retrograde_matches_the_single_worker_proof() -> None:
    import pytest

    engine = pytest.importorskip("aura_board_search")
    if not getattr(engine, "ENDGAME_PARALLEL", False):
        pytest.skip("the installed compiled solver predates parallel retrograde")
    one = an_ending_worked_out(CHESS, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL, workers=1, seconds=20)
    several = an_ending_worked_out(CHESS, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL, workers=3, seconds=20)
    assert one.complete and several.complete
    assert one.values.tobytes() == several.values.tobytes()


def test_a_native_ending_buffer_outlives_its_first_python_reference() -> None:
    import pytest

    engine = pytest.importorskip("aura_board_search")
    if not getattr(engine, "ENDGAME_NATIVE_VALUES", False):
        pytest.skip("the installed compiled solver predates native ending buffers")
    from core.agency.searching_by_kind import described

    pieces = [(FIRST, "K"), (SECOND, "K")]
    copied, *reference = engine.work_out_ending(described(SMALL), pieces, seconds=20)
    native, *receipt = engine.work_out_ending(described(SMALL), pieces, seconds=20, copy_values=False)
    view = memoryview(native)
    del native
    assert view.readonly and view.tobytes() == copied and receipt == reference
    with pytest.raises(TypeError):
        view[0] = 1


def test_capture_dependencies_share_frozen_native_values() -> None:
    import numpy as np
    import pytest

    from core.agency.searching_by_kind import described

    engine = pytest.importorskip("aura_board_search")
    if not hasattr(engine, "EndingValueBuffer"):
        pytest.skip("the installed engine predates shared ending buffers")
    pieces = ((FIRST, "K"), (SECOND, "K"))
    lower = an_ending_worked_out(SMALL, pieces)
    owner = lower.native_values(engine)
    assert isinstance(owner, engine.EndingValueBuffer)
    assert np.shares_memory(np.frombuffer(owner, dtype="<i2"), lower.values)

    key = "shared-capture-buffer-test"
    description = described(SMALL)
    goal = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    expected = an_ending_worked_out(SMALL, goal).values.tobytes()
    assert engine.hold_endings(description, key, [(list(pieces), 4, 4, owner)]) == 1
    with pytest.raises(ValueError, match="ending values do not cover"):
        engine.hold_endings(description, key, [(list(pieces), 4, 4, b"")])
    del lower, owner
    try:
        values, _, _, complete, missing = engine.work_out_ending(description, list(goal), key, seconds=10)
        assert complete and not missing and values == expected
    finally:
        assert engine.release_endings(key)


def test_compact_ending_stays_indexed_when_reused_as_a_capture_dependency() -> None:
    import pytest

    from core.agency.searching_by_kind import described

    engine = pytest.importorskip("aura_board_search")
    if not hasattr(getattr(engine, "EndingValueBuffer", None), "dense_range"):
        pytest.skip("the installed engine predates compact ending exports")
    source = described(SMALL)
    lower = [(FIRST, "K"), (SECOND, "K")]
    goal = list(HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    retained, _, _, complete, missing = engine.work_out_ending(source, lower, copy_values=False, compact=True)
    assert complete and not missing and retained.compact
    assert memoryview(retained).nbytes < 2 * 2 * 16**len(lower)
    assert retained.value_at(0) is None
    assert retained.value_at(2 * (0 * 16 + 15)) == 0

    key = "indexed-capture-dependency-test"
    try:
        assert engine.hold_endings(source, key, [(lower, 4, 4, retained)]) == 1
        with pytest.raises(ValueError, match="different rule scope"):
            engine.hold_endings(described(replace(SMALL, no_move_unattacked="loses")),
                                key, [(lower, 4, 4, retained)])
        dense, *reference = engine.work_out_ending(source, goal, key, seconds=10)
        checked, *receipt = engine.work_out_ending(source, goal, key, seconds=10, compact=True, copy_values=False)
        assert checked.compact and memoryview(checked).nbytes < len(dense)
        assert receipt == reference and receipt[-2:] == [True, 0]
        assert checked.dense_range(0, len(dense) // 2) == dense

        repeated = [(FIRST, "K"), (FIRST, "Q"), (FIRST, "Q"), (SECOND, "K")]
        assert engine.hold_endings(source, key, [(goal, 4, 4, checked)]) == 1
        old, *reference = engine.work_out_ending(source, repeated, key, seconds=10)
        compact, *receipt = engine.work_out_ending(source, repeated, key, seconds=10, compact=True, copy_values=False)
        assert compact.compact and receipt == reference and receipt[-2:] == [True, 0]
        assert compact.dense_range(0, len(old) // 2) == old
        assert compact.value_at(2 * (((15 * 16 + 12) * 16 + 2) * 16 + 0)) is None
        if hasattr(engine.EndingValueBuffer, "compact_schema"):
            grouped, *receipt = engine.work_out_ending(
                source, repeated, key, seconds=10, compact=True, distinct=True, copy_values=False,
            )
            assert grouped.compact_schema() == "distinct-geometry-v2" and receipt == reference
            assert memoryview(grouped).nbytes < memoryview(compact).nbytes
            assert grouped.dense_range(0, len(old) // 2) == old
    finally:
        assert engine.release_endings(key)


def test_compact_ending_restores_its_index_and_can_supply_a_played_move() -> None:
    import pytest

    engine = pytest.importorskip("aura_board_search")
    if not hasattr(engine, "restore_compact_ending"):
        pytest.skip("the installed engine predates persistent compact endings")
    material = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    restored = {}
    distinct = hasattr(engine.EndingValueBuffer, "compact_schema")
    saved = an_ending_worked_out(SMALL, material, distinct=distinct, compact=True, held=restored, workers=2)
    blob = saved.as_bytes()
    loaded = Ending.from_bytes(blob)
    assert loaded is not None and loaded.compact_buffer() is not None
    if distinct:
        assert loaded.compact_buffer().compact_schema() == "distinct-geometry-v2"
    assert saved.compact_buffer().dense_range(0, 2 * 16**3) == loaded.compact_buffer().dense_range(0, 2 * 16**3)
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert loaded.value_of(here) == 2
    assert worked_to_the_end({material: loaded}, SMALL, here, moves(SMALL, here)) == Move((2, 3), (3, 3))
    assert Ending.from_bytes(blob[:-1]) is None


def test_wide_distinct_address_uses_its_storage_budget_before_allocating() -> None:
    import pytest

    from core.agency.searching_by_kind import described

    engine = pytest.importorskip("aura_board_search")
    if not getattr(engine, "ENDGAME_WIDE_ADDRESS", False):
        pytest.skip("the installed engine predates wide combinatorial addresses")
    family = replace(CHESS, start={})
    material = [(FIRST, "Q")] * 6
    with pytest.raises(ValueError, match="too many situations"):
        engine.work_out_ending(described(family), material, compact=True, distinct=True, copy_values=False)
    values, listed, passes, complete, missing = engine.work_out_ending(
        described(family), material, compact=True, distinct=True, copy_values=False, working_bytes=1,
    )
    assert not complete and not listed and not passes and not missing and memoryview(values).nbytes == 0


def test_a_paged_capture_table_rechecks_data_before_using_it(tmp_path) -> None:
    from hashlib import sha256

    import pytest

    from core.agency.searching_by_kind import described

    engine = pytest.importorskip("aura_board_search")
    if not hasattr(engine, "paged_ending"):
        pytest.skip("the installed engine predates paged ending dependencies")
    description = described(SMALL)
    material = [(FIRST, "K"), (SECOND, "K")]
    lower, _, _, complete, missing = engine.work_out_ending(description, material)
    assert complete and not missing and len(lower) < engine.ENDING_PAGE_BYTES
    file = tmp_path / "ending.i16"
    file.write_bytes(lower)
    hashes = [sha256(lower).digest()]
    with file.open("rb") as source:
        checked = engine.paged_ending(description, material, source.fileno(), hashes)
        unread = engine.paged_ending(description, material, source.fileno(), hashes)
    assert checked.value_at(2 * 15) == 0
    key = "paged-capture-dependency-test"
    goal = list(HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    expected = an_ending_worked_out(SMALL, tuple(goal)).values.tobytes()
    try:
        assert engine.hold_endings(description, key, [(material, 4, 4, checked)]) == 1
        values, _, _, complete, missing = engine.work_out_ending(description, goal, key, seconds=10)
        assert complete and not missing and values == expected
        with file.open("r+b") as changed:
            changed.write(b"\x01")
        assert unread.value_at(2 * 15) is None
        assert engine.hold_endings(description, key, [(material, 4, 4, unread)]) == 1
        values, _, _, complete, missing = engine.work_out_ending(description, goal, key, seconds=10)
        assert not complete and missing and not values
    finally:
        assert engine.release_endings(key)


def test_interrupted_compiled_ending_discards_a_legacy_partial_array():
    from core.agency.what_a_small_ending_comes_to import _worked_out_compiled

    class PartialValues:
        def __bytes__(self):
            raise AssertionError("an incomplete table does not need to be copied")

    class Engine:
        def work_out_ending(self, *_):
            return PartialValues(), 20, 2, False, 0

    # With only the two royalty kinds no capture table has to be loaded.
    result = _worked_out_compiled(Engine(), SMALL, ((FIRST, "K"), (SECOND, "K")), 2.0, {})
    assert result is not None and not result.complete and not result.values.size


def test_compiled_retrograde_releases_only_its_own_capture_tables():
    from core.agency.what_a_small_ending_comes_to import _worked_out_compiled

    lower = an_ending_worked_out(SMALL, ((FIRST, "K"), (SECOND, "K")))
    active = {"game search"}
    keys = []

    class Engine:
        def hold_endings(self, _, key, entries):
            assert len(entries) == 1
            assert key not in active
            active.add(key)
            keys.append(key)

        def work_out_ending(self, _, _pieces, key, _seconds):
            assert key in active
            return b"", 20, 2, False, 0

        def release_endings(self, key):
            active.remove(key)

    for _ in range(2):
        result = _worked_out_compiled(Engine(), SMALL, HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL, 2, {lower.pieces: lower})
        assert result is not None and not result.complete
        assert active == {"game search"}
    assert len(set(keys)) == 2


def test_home_row_right_depends_on_rules_instead_of_piece_names() -> None:
    from core.agency.pieces_by_their_kind import Step, infer_unmoved_home_rows
    from core.agency.what_a_small_ending_comes_to import _as_it_was_worked_out

    family = replace(SMALL, kinds={
        "R1": replace(SMALL.kinds["K"], letter="R1", crosses_with=""),
        "Runner": Kind("Runner", steps=(Step(((1, 0),)), Step(((1, 0),), rides=2, only_unmoved=True)),
                       cannot_go_back=True),
    }, start={(1, 1): (FIRST, "Runner")})
    position = Position(cells={(0, 0): (FIRST, "R1"), (1, 1): (FIRST, "Runner"), (3, 3): (SECOND, "R1")},
                        turn=FIRST, unmoved=frozenset({(1, 1)}))
    assert infer_unmoved_home_rows(family) == {(FIRST, "Runner"): 1}
    assert _as_it_was_worked_out(family, position)
    assert not _as_it_was_worked_out(family, replace(position, unmoved=frozenset()))
    if_reversible = replace(family, kinds={**family.kinds, "Runner": replace(
        family.kinds["Runner"], steps=(*family.kinds["Runner"].steps, Step(((-1, 0),))),
    )})
    assert not infer_unmoved_home_rows(if_reversible)
    assert not _as_it_was_worked_out(if_reversible, position)
    if_crossing = replace(family, kinds={**family.kinds, "R1": replace(family.kinds["R1"], crosses_with="Runner")})
    assert not infer_unmoved_home_rows(if_crossing)
    assert not _as_it_was_worked_out(if_crossing, position)


def test_placement_proof_preserves_multiple_directional_origins() -> None:
    import numpy as np

    from core.agency.pieces_by_their_kind import Step
    from core.agency.what_a_small_ending_comes_to import (
        _an_ending_worked_out_by_listing,
        _as_it_was_worked_out,
    )

    runner = Kind(
        "R", steps=(Step(((1, 0),), may="moves"), Step(((1, 0),), rides=2, may="moves", only_unmoved=True)),
        cannot_go_back=True, wins_arriving=True,
    )
    family = replace(SMALL, kinds={"R": runner}, start={(1, 0): (FIRST, "R"), (2, 3): (SECOND, "R")})
    pieces = ((FIRST, "R"), (SECOND, "R"))
    position = Position(family.start, FIRST, unmoved=frozenset(family.start))
    ending = an_ending_worked_out(family, pieces, seconds=6)
    explicit = _an_ending_worked_out_by_listing(family, pieces, seconds=6)
    assert ending.complete and explicit.complete and np.array_equal(ending.values, explicit.values)
    assert ending.value_of(position) == 2
    assert worked_to_the_end({pieces: ending}, family, position, moves(family, position)) == Move((1, 0), (3, 0))
    assert not _as_it_was_worked_out(family, replace(position, unmoved=frozenset({(1, 0)})))
    assert not _as_it_was_worked_out(family, Position({(0, 0): (FIRST, "R"), (2, 3): (SECOND, "R")}, FIRST))

    asymmetric = replace(family, start={(1, 0): (FIRST, "R"), (3, 3): (SECOND, "R")})
    changed = an_ending_worked_out(asymmetric, pieces, seconds=6)
    expanded = _an_ending_worked_out_by_listing(asymmetric, pieces, seconds=6)
    assert changed.complete and expanded.complete and np.array_equal(changed.values, expanded.values)


def test_mutually_reachable_material_classes_are_solved_together(monkeypatch) -> None:
    from core.agency import searching_by_kind
    from core.agency.pieces_by_their_kind import Step, after

    column = (Step(((1, 0), (-1, 0))),)
    family = replace(SMALL, rows=3, columns=2, kinds={
        "A": Kind("A", steps=column, becomes=("B",)),
        "B": Kind("B", steps=column, becomes=("A",)),
        "S": Kind("S", steps=column),
    })
    at = Position({(1, 0): (FIRST, "A"), (0, 1): (SECOND, "S")}, FIRST)
    pieces = the_ending_of(at)
    made = at
    for step in [Move((1, 0), (2, 0), becomes="B"), Move((0, 1), (1, 1)),
                 Move((2, 0), (1, 0)), Move((1, 1), (0, 1)), Move((1, 0), (2, 0), becomes="A")]:
        assert step in moves(family, made)
        made = after(family, made, step)
    assert the_ending_of(made) == pieces

    class PerMaterialEngine:
        def work_out_ending(self, *args, **kwargs):
            raise AssertionError("A member of a dependency cycle cannot be solved from already solved members.")

    monkeypatch.setattr(searching_by_kind, "_compiled", lambda: PerMaterialEngine())
    ending = an_ending_worked_out(family, pieces, seconds=5.0)
    assert ending.complete and ending.value_of(at) == ending.value_of(made) == 0


def test_practice_does_not_mark_a_timed_out_ending_as_covered(monkeypatch) -> None:
    import numpy as np

    import core.agency.practising_between_games as practice
    import core.agency.what_a_small_ending_comes_to as ending_module
    import core.runtime.what_she_learned as memory

    start = {(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (3, 3): (SECOND, "K")}
    kept = {"rules": _learned(4, 4, start)}
    monkeypatch.setattr(practice, "_held", lambda _name, _written: kept)
    monkeypatch.setattr(practice, "_HELD", {"round_s": 3.0})
    monkeypatch.setattr(practice, "_PLAYING", False)
    calls, writes = [], []

    def solve(family, pieces, *, seconds, held, compact, distinct, working_bytes, workers, control=None):
        assert compact is True and distinct is True and working_bytes > 0 and 1 <= workers <= 4
        calls.append(seconds)
        outcome = Ending(pieces, 4, 4, rules_of_the_ending(family, pieces), np.zeros(2 * 16**3, dtype=np.int16),
                         complete=len(calls) > 1)
        held[pieces] = outcome
        return outcome

    monkeypatch.setattr(ending_module, "an_ending_worked_out", solve)
    monkeypatch.setattr(memory, "remember_beside",
                        lambda *args: writes.append(args) if args[1] == "worked-to-the-end" else True)
    assert practice._work_out_an_ending("Practice", (0, 0)) == 0
    incomplete, = kept["endings"].values()
    assert incomplete.value_of(Position(cells=start, turn=FIRST)) is None
    assert not ending_module.endings_as_bytes(kept["endings"])
    assert writes == []
    assert practice._work_out_an_ending("Practice", (0, 0)) == 1
    assert calls == [3.0, 3.0]
    assert len(writes) == 1


def test_timed_out_practice_checkpoints_its_completed_capture_dependencies(monkeypatch) -> None:
    import numpy as np

    import core.agency.practising_between_games as practice
    import core.agency.what_a_small_ending_comes_to as ending_module
    import core.runtime.what_she_learned as memory

    start = {(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (3, 3): (SECOND, "K")}
    kept = {"rules": _learned(4, 4, start)}
    captures = ((FIRST, "K"), (SECOND, "K"))
    writes = []
    monkeypatch.setattr(practice, "_held", lambda _name, _written: kept)
    monkeypatch.setattr(practice, "_HELD", {"round_s": 3.0})
    monkeypatch.setattr(practice, "_PLAYING", False)

    def solve(family, pieces, *, seconds, held, compact, distinct, working_bytes, workers, control=None):
        assert compact is True and distinct is True and working_bytes > 0 and 1 <= workers <= 4
        held.setdefault(captures, Ending(captures, 4, 4, rules_of_the_ending(family, captures),
                                         np.zeros(2 * 16**2, dtype=np.int16), complete=True))
        held[pieces] = Ending(pieces, 4, 4, rules_of_the_ending(family, pieces), np.empty(0, dtype=np.int16))
        return held[pieces]

    monkeypatch.setattr(ending_module, "an_ending_worked_out", solve)
    def remember(*args):
        if args[1] != "worked-to-the-end":
            return True
        writes.append(args)
        return len(writes) == 2

    monkeypatch.setattr(memory, "remember_beside", remember)
    assert practice._work_out_an_ending("Practice", (0, 0)) == 0
    assert practice._work_out_an_ending("Practice", (0, 0)) == 0
    assert practice._work_out_an_ending("Practice", (0, 0)) == 0
    assert len(writes) == 2
    assert writes[0] == writes[1]
    assert set(ending_module.endings_from_bytes(writes[0][-1])) == {captures}


def test_practice_material_uses_distinct_observations_and_does_not_retry_the_same_gap_first(monkeypatch):
    import numpy as np

    import core.agency.practising_between_games as practice
    import core.agency.what_a_small_ending_comes_to as endings
    from core.agency.what_the_game_showed import WhatTheGameShowed

    start = {(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (1, 1): (FIRST, "Q"),
             (3, 3): (SECOND, "K"), (3, 2): (SECOND, "Q")}
    rules = _learned(4, 4, start)
    rules.shown = WhatTheGameShowed()
    seen = Position(cells={key: value for key, value in start.items() if key not in {(0, 1), (1, 1)}}, turn=SECOND)
    rules.shown.offered(seen, (3, 2), [(3, 1)])
    rules.shown.offered(seen, (3, 3), [(2, 3)])
    preferred = endings.the_ending_of(seen)
    assert rules.shown.ending_demand(through=3) == {preferred: 1}
    from_game = endings.endings_worth_working_out(rules, through=5, demand=rules.shown.ending_demand(through=5))
    assert from_game[0] == preferred
    assert tuple(sorted(start.values())) in from_game
    assert {len(material) for material in from_game} == {3, 4, 5}

    kept = {"rules": rules}
    monkeypatch.setattr(practice, "_held", lambda _name, _written: kept)
    monkeypatch.setattr(practice, "_called_away", lambda: False)
    calls = []

    def fail_this_budget(family, pieces, **options):
        calls.append(pieces)
        return Ending(pieces, 4, 4, rules_of_the_ending(family, pieces), np.empty(0, dtype=np.int16))

    monkeypatch.setattr(endings, "an_ending_worked_out", fail_this_budget)
    assert practice._work_out_an_ending("A Board", (0, 0)) == 0
    assert kept.pop("ending_attempts")
    assert practice._work_out_an_ending("A Board", (1, 0)) == 0
    assert calls[0] == preferred and calls[1] != preferred


def test_practice_values_a_shared_dependency_without_counting_a_target_twice():
    from core.agency.what_a_small_ending_comes_to import ending_dependency_utility

    royals = ((FIRST, "K"), (SECOND, "K"))

    def material(*pieces):
        return tuple(sorted((*royals, *pieces)))

    shared, other = material((FIRST, "Q")), material((FIRST, "R"))
    larger = [
        material((FIRST, "Q"), (FIRST, "Q")),
        material((FIRST, "Q"), (SECOND, "N")),
        material((FIRST, "R"), (FIRST, "R")),
    ]
    scores = ending_dependency_utility(SMALL, [royals, shared, other], [*larger, larger[-1], shared, other])
    assert scores[shared] == 2 * scores[other] > 0
    assert scores[royals] > scores[shared]


def test_indexed_file_reuses_the_native_proof_in_live_search_and_rejects_other_rules(tmp_path):
    import hashlib

    import pytest

    from core.agency.searching_by_kind import _compiled, described, search

    engine = _compiled()
    if engine is None or not getattr(engine, "ENDGAME_WIDE_ADDRESS", False):
        pytest.skip("requires the native indexed solver")
    description = described(SMALL)
    pieces = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    ending = an_ending_worked_out(
        SMALL, pieces, seconds=5, compact=True, distinct=True, working_bytes=1024**2,
    )
    assert ending.complete
    body = memoryview(ending.values).cast("B")
    path = tmp_path / "verified-proof.i16"
    path.write_bytes(body)
    metadata = {"body_sha256": hashlib.sha256(body).hexdigest(), "stored_bytes": len(body),
                "rule_sha256": hashlib.sha256(description.encode()).hexdigest(), "schema": "distinct-geometry-v2"}
    with path.open("rb") as handle:
        with pytest.raises(ValueError, match="different rule description"):
            Ending.from_indexed_file(replace(SMALL, count_to_draw=50), pieces, handle, **metadata)
        with pytest.raises(ValueError, match="digest"):
            Ending.from_indexed_file(SMALL, pieces, handle, **{**metadata, "body_sha256": "0" * 64})
        restored = Ending.from_indexed_file(SMALL, pieces, handle, **metadata)
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert restored.value_of(here) == ending.value_of(here) == 2
    assert search(SMALL, here, seconds=1, nodes=50, endings={pieces: restored}).move == Move((2, 3), (3, 3))
    assert worked_to_the_end({pieces: restored}, SMALL, here, moves(SMALL, here)) == Move((2, 3), (3, 3))


def test_rehearsal_learns_a_verified_outcome_when_its_game_stops_early(monkeypatch):
    import pytest

    from core.agency import what_a_kind_is_worth as practice

    engine = practice._engine()
    if not getattr(engine, "BOARD_ENDING_TEACHER", False):
        pytest.skip("requires native endgame labels")
    monkeypatch.setattr(practice, "RANDOM_PLIES", 0)
    monkeypatch.setattr(practice, "GAME_PLIES_AT_MOST", 1)
    pieces = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    table = an_ending_worked_out(SMALL, pieces, seconds=5, compact=True)
    assert table.complete
    start = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    held = {pieces: table}
    exact = practice.rehearse(SMALL, start, practice.a_first_rehearsal(SMALL), games=2, nodes=200, endings=held)
    assert exact.proof_labels_last_round == 2
    assert exact.samples_y == [1.0, 1.0]
    different = replace(SMALL, count_to_draw=50)
    unproved = practice.rehearse(
        different, start, practice.a_first_rehearsal(different), games=2, nodes=200, endings=held,
    )
    without_table = practice.rehearse(
        different, start, practice.a_first_rehearsal(different), games=2, nodes=200,
    )
    assert unproved.proof_labels_last_round == 0
    assert unproved.samples_y == without_table.samples_y


def test_search_preserves_a_checked_draw_and_still_respects_a_refused_move():
    from core.agency.searching_by_kind import search
    from core.agency.what_a_small_ending_comes_to import actions_preserving_a_draw

    tables = {}
    material = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    an_ending_worked_out(SMALL, material, seconds=5, held=tables, compact=True)
    here = Position(dict(zip(((0, 0), (0, 2), (1, 2)), material, strict=True)), SECOND)
    legal = moves(SMALL, here)
    safe = Move((1, 2), (0, 2), taken_at=(0, 2))
    assert len(legal) > 1
    assert actions_preserving_a_draw(tables, SMALL, here, legal) == [safe]
    checked = search(SMALL, here, seconds=0.2, nodes=100, endings=tables)
    assert (checked.move, checked.score, checked.by) == (safe, 0, "checked non-loss")
    refused = search(SMALL, here, seconds=0.2, nodes=100, endings=tables, set_aside=[safe])
    assert refused.move in legal and refused.move != safe and refused.by != "checked non-loss"


def test_indexed_proofs_reopen_from_persistence_only_in_their_verified_scope(tmp_path, monkeypatch):
    import hashlib

    import pytest

    from core.agency.retained_ending_proofs import retained_endings
    from core.agency.searching_by_kind import _compiled, described, search
    from core.runtime import state_ownership
    from tools.retain_verified_ending import retain_verified_ending

    engine = _compiled()
    if not getattr(engine, "BOARD_ENDING_TEACHER", False):
        pytest.skip("requires indexed disk support")
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    pieces = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    native = an_ending_worked_out(SMALL, pieces, seconds=5, compact=True, distinct=True, working_bytes=1024**2)
    contents = memoryview(native.values).cast("B")
    body = tmp_path / "proof.i16"
    body.write_bytes(contents)
    digest = hashlib.sha256(contents).hexdigest()
    manifest = retain_verified_ending(
        SMALL, pieces, body, layout="distinct-geometry-v2", stored_bytes=len(contents), body_sha256=digest,
        rules_sha256=hashlib.sha256(described(SMALL).encode()).hexdigest(), verified_receipt_sha256="a" * 64,
    )
    # A rule its values were worked out from. The counts and repeats that draw a game are not among those.
    different = replace(SMALL, no_move_unattacked="loses")
    assert not retained_endings(different)
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    reopened = retained_endings(SMALL)
    assert reopened[pieces].value_of(here) == 2
    found = search(SMALL, here, seconds=0.2, nodes=100, endings=reopened)
    assert found.move == Move((2, 3), (3, 3))
    del reopened
    with monkeypatch.context() as bounded:
        from core.agency import retained_ending_proofs

        bounded.setattr(retained_ending_proofs, "_LIMIT", 0)
        assert not retained_endings(SMALL)
        assert retained_endings(SMALL, pieces=tuple(reversed(pieces)))[pieces].value_of(here) == 2
        assert not retained_endings(different, pieces=pieces)
    corrupted = manifest.with_name(f"{digest}.i16")
    corrupted.write_bytes(bytes(len(contents)))
    assert retained_endings(SMALL)[pieces].value_of(here) is None


def test_retained_dense_values_support_decisive_boundaries_without_admitting_zeroes(tmp_path, monkeypatch):
    import hashlib

    import pytest

    from core.agency.retained_ending_proofs import retained_endings
    from core.agency.searching_by_kind import _compiled, described
    from core.agency.what_a_small_ending_comes_to import checked_decisive_value, ending_for_checked_play
    from core.runtime import state_ownership
    from tools.retain_verified_ending import retain_verified_ending

    if not hasattr(_compiled(), "paged_ending"):
        pytest.skip("requires file-backed ending tables")
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    pieces = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    data = an_ending_worked_out(SMALL, pieces).values.tobytes()
    body = tmp_path / "dense.i16"
    body.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    retain_verified_ending(SMALL, pieces, body, layout="dense-v1", stored_bytes=len(data), body_sha256=digest,
                          rules_sha256=hashlib.sha256(described(SMALL).encode()).hexdigest(), verified_receipt_sha256="a" * 64)
    retained = retained_endings(SMALL, pieces=pieces)[pieces]
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert checked_decisive_value(retained, SMALL, here) == 2
    assert retained.verified_body_sha256 == digest
    assert ending_for_checked_play(retained, SMALL) is None
    assert checked_decisive_value(retained, replace(SMALL, count_to_draw=7), here) is None


def test_an_expanded_material_class_reuses_its_retained_capture_dependency(tmp_path, monkeypatch):
    import hashlib

    import pytest

    from core.agency import searching_by_kind
    from core.runtime import state_ownership
    from tools.retain_verified_ending import retain_verified_ending

    engine = searching_by_kind._compiled()
    if not hasattr(engine, "paged_ending"):
        pytest.skip("requires file-backed ending tables")
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    dependency = ((FIRST, "K"), (SECOND, "K"))
    target = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    expected = an_ending_worked_out(SMALL, target, seconds=5).values.tobytes()
    data = an_ending_worked_out(SMALL, dependency, seconds=5).values.tobytes()
    proof = tmp_path / "capture-proof.i16"
    proof.write_bytes(data)
    retain_verified_ending(
        SMALL, dependency, proof, layout="dense-v1", stored_bytes=len(data),
        body_sha256=hashlib.sha256(data).hexdigest(),
        rules_sha256=hashlib.sha256(searching_by_kind.described(SMALL).encode()).hexdigest(),
        verified_receipt_sha256="a" * 64,
    )

    actual_solve = engine.work_out_ending
    solves = []

    def counted(description, material, *args, **kwargs):
        solves.append(tuple(material))
        return actual_solve(description, material, *args, **kwargs)

    monkeypatch.setattr(engine, "work_out_ending", counted)
    fresh = {}
    extended = an_ending_worked_out(SMALL, target, seconds=5, held=fresh)
    assert extended.complete and extended.values.tobytes() == expected
    assert solves == [target]
    assert fresh[dependency].paged_values is not None
    with monkeypatch.context() as no_reopen:
        from core.agency import retained_ending_proofs

        no_reopen.setattr(retained_ending_proofs, "retained_endings", lambda *args, **kwargs: pytest.fail("proof reopened"))
        assert an_ending_worked_out(SMALL, dependency, held=fresh) is fresh[dependency]

    other_rules = replace(SMALL, no_move_unattacked="loses")
    solves.clear()
    assert an_ending_worked_out(other_rules, target, seconds=5).complete
    assert dependency in solves


def test_native_solver_warms_only_verified_dependency_bytes_that_fit(tmp_path):
    from hashlib import sha256

    import pytest

    from core.agency.searching_by_kind import _compiled, described

    native = _compiled()
    if not hasattr(getattr(native, "EndingControl", None), "warmed_dependency_bytes"):
        pytest.skip("requires native budgeted dependency warming")
    rules = described(SMALL)
    lower = [(FIRST, "K"), (SECOND, "K")]
    upper = list(HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL)
    key = "verified-warming-test"
    data, _, _, complete, missing = native.work_out_ending(rules, lower)
    assert complete and not missing
    block = native.ENDING_PAGE_BYTES
    digests = [sha256(data[index:index + block]).digest() for index in range(0, len(data), block)]
    file = tmp_path / "dependency.i16"
    file.write_bytes(data)
    with file.open("rb") as handle:
        paged = native.paged_ending(rules, lower, handle.fileno(), digests)
    assert native.hold_endings(rules, key, [(lower, 4, 4, paged)]) == 1
    try:
        hot = native.EndingControl()
        warmed, *proof = native.work_out_ending(rules, upper, key, compact=True, distinct=True, copy_values=False,
                                               working_bytes=1024**2, control=hot)
        assert proof[-2:] == [True, 0] and hot.warmed_dependency_bytes() == len(data)
        cold = native.EndingControl()
        stored = memoryview(warmed).nbytes
        minimum_budget = stored + 8 * ((stored // 2 + 63) // 64)
        kept_on_disk, *proof_on_disk = native.work_out_ending(
            rules, upper, key, compact=True, distinct=True, copy_values=False, working_bytes=minimum_budget, control=cold,
        )
        assert proof == proof_on_disk and cold.warmed_dependency_bytes() == 0
        assert bytes(memoryview(warmed)) == bytes(memoryview(kept_on_disk))
        file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        # Use a fresh page handle to ensure an already verified snapshot
        # from the cold solve cannot mask the corrupt file on the cold path.
        with file.open("rb") as handle:
            corrupt = native.paged_ending(rules, lower, handle.fileno(), digests)
        assert native.hold_endings(rules, key, [(lower, 4, 4, corrupt)]) == 1
        _, _, _, complete, missing = native.work_out_ending(
            rules, upper, key, compact=True, distinct=True, copy_values=False, working_bytes=1024**2, control=hot,
        )
        assert not complete and missing and hot.warmed_dependency_bytes() == 0
    finally:
        native.release_endings(key)


def test_a_completed_native_pass_reports_the_checked_frontier():
    import pytest

    from core.agency.searching_by_kind import _compiled, described

    engine = _compiled()
    if not hasattr(engine, "EndingControl") or not hasattr(engine.EndingControl, "frontier_progress"):
        pytest.skip("requires native frontier reporting")
    control = engine.EndingControl()
    assert control.frontier_progress() == (0, 0)
    body, listed, passes, done, missing = engine.work_out_ending(
        described(SMALL), [(FIRST, "K"), (SECOND, "K")], control=control,
    )
    assert body and done and not missing
    checked, total = control.frontier_progress()
    assert 0 < checked == total < listed
    assert control.progress() == ("complete", listed, passes)


def test_a_foreground_game_can_stop_a_practice_proof_without_marking_it_complete(monkeypatch):
    import numpy as np
    import pytest

    import core.agency.practising_between_games as practice
    import core.agency.what_a_small_ending_comes_to as endings
    from core.agency.searching_by_kind import _compiled, described

    engine = _compiled()
    if not hasattr(engine, "EndingControl"):
        pytest.skip("requires native cancellation control")
    material = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    control = engine.EndingControl()
    if hasattr(control, "progress"):
        assert control.progress() == ("ready", 0, 0)
    control.cancel()
    body, listed, passes, done, missing = engine.work_out_ending(
        described(SMALL), list(material), control=control,
    )
    assert (len(body), listed, passes, done, missing) == (0, 0, 0, False, 0)
    if hasattr(control, "progress"):
        assert control.progress() == ("unresolved", 0, 0)
    start = {(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (3, 3): (SECOND, "K")}
    kept = {"rules": _learned(4, 4, start)}
    monkeypatch.setattr(practice, "_held", lambda _name, _written: kept)
    monkeypatch.setattr(practice, "_PLAYING", 0)

    def preempted(family, pieces, *, control, **options):
        assert not control.cancelled
        with practice.at_a_board():
            assert control.cancelled
        return Ending(pieces, 4, 4, rules_of_the_ending(family, pieces), np.empty(0, dtype=np.int16))

    monkeypatch.setattr(endings, "an_ending_worked_out", preempted)
    assert practice._work_out_an_ending("A Board", (0, 0)) == 0
    assert kept["ending_attempts"] == {}
    assert not kept["endings"]


def test_a_game_record_refresh_keeps_compatible_unpublished_capture_proofs(monkeypatch):
    import pytest

    import core.agency.practising_between_games as practice
    import core.skills.screen_pursuit_board_of_pieces as pursuit

    start = {(0, 0): (FIRST, "K"), (3, 3): (SECOND, "K")}
    rules = _learned(4, 4, start)
    family = rules.family(unseen_go_every_way=True)
    material = tuple(sorted(start.values()))
    ending = an_ending_worked_out(family, material, seconds=5)
    assert ending.complete
    previous = {"endings_pending_save": True, "endings": {material: ending}}
    refreshed = {"rules": rules, "rehearsal": object(), "looks": object()}
    monkeypatch.setattr(practice, "_HELD", {"name": "board", "written": (1, 1), "kept": previous})
    monkeypatch.setattr(pursuit, "_kept_under", lambda _name: refreshed)
    assert practice._held("board", (2, 2)) is refreshed
    assert refreshed["endings"][material] is ending
    assert refreshed["endings_pending_save"] is True
    monkeypatch.setattr(pursuit, "_kept_under", lambda _name: pytest.fail("reopened the same board revision"))
    assert practice._held("board", (2, 2)) is refreshed


def test_practice_builds_the_curriculum_from_reopened_indexed_proofs(monkeypatch, tmp_path):
    import numpy as np

    import core.agency.practising_between_games as practice
    import core.agency.retained_ending_proofs as retained
    import core.agency.what_a_small_ending_comes_to as endings

    start = {(0, 0): (FIRST, "K"), (0, 1): (FIRST, "Q"), (0, 2): (FIRST, "Q"),
             (3, 3): (SECOND, "K"), (3, 2): (SECOND, "Q")}
    rules = _learned(4, 4, start)
    material = tuple(sorted(start.values()))
    family = rules.family(unseen_go_every_way=True)
    proof = Ending(material, 4, 4, rules_of_the_ending(family, material), np.empty(0, dtype=np.int16), complete=True)
    calls = []
    tiers = []
    kept = {"rules": rules}
    catalogue = tmp_path / "rules"
    catalogue.mkdir()
    published = catalogue / "new-proof.json"

    def reopen(family):
        calls.append(family)
        return {material: proof} if published.is_file() else {}

    def curriculum(_rules, *, through, **_kwargs):
        tiers.append(through)
        return []

    monkeypatch.setattr(practice, "_held", lambda *_args: kept)
    monkeypatch.setattr(practice, "_called_away", lambda: False)
    monkeypatch.setattr(retained, "_scope", lambda _family: ("rules", "rules", catalogue))
    monkeypatch.setattr(retained, "retained_endings", reopen)
    monkeypatch.setattr(endings, "endings_worth_working_out", curriculum)
    for _ in range(2):
        assert practice._work_out_an_ending("Practice", (0, 0)) == 0
    assert len(calls) == 1
    assert material not in kept["endings"] and tiers == [4, 4]
    pending = catalogue / ".pending"
    pending.write_text("checked")
    pending.replace(published)
    for _ in range(2):
        assert practice._work_out_an_ending("Practice", (0, 0)) == 0
    assert len(calls) == 2
    assert kept["endings"][material] is proof
    assert tiers == [4, 4, 7, 7]
    assert "endings_pending_save" not in kept


def test_exact_result_under_speculative_movements_is_not_a_checked_play_policy():
    from core.agency.searching_by_kind import _compiled, _endings_held

    pieces = HER_ROYAL_AND_STRONGEST_AGAINST_A_ROYAL
    uncertain = replace(SMALL, kinds={
        **SMALL.kinds, "Q": replace(SMALL.kinds["Q"], steps=tuple(replace(step, sure=False)
                                                                for step in SMALL.kinds["Q"].steps)),
    })
    proof = an_ending_worked_out(uncertain, pieces, seconds=5, compact=True)
    assert proof.complete
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert proof.value_of(here) == 2
    assert _endings_held(_compiled(), uncertain, {pieces: proof}) == ""
    assert worked_to_the_end({pieces: proof}, uncertain, here, moves(uncertain, here)) is None
