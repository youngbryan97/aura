"""An ending worked out under one account of the rules is read under another that says the same of all it rests on."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from core.agency import searching_by_kind
from core.agency.endings_under_other_names import as_named_here, kept_under_this_account
from core.agency.pieces_by_their_kind import FIRST, SECOND, Family, Kind, Position, Step, moves
from core.agency.retained_ending_proofs import RULES_FILE, retained_endings
from core.agency.searching_by_kind import described, search
from core.agency.what_a_small_ending_comes_to import (
    an_ending_worked_out,
    checked_decisive_value,
    endings_as_bytes,
    endings_from_bytes,
    worked_to_the_end,
)
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

SMALL = replace(CHESS, rows=4, columns=4, start={})
#: As her record names kinds, by the numbers of their looks: the strongest before the royal, as letters have it after.
BY_LOOK = {"R": "0", "N": "1", "B": "2", "Q": "3", "K": "4", "P": "5"}
ENDING = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
ONE_FROM_THE_END = {(3, 0): (SECOND, "K"), (1, 0): (FIRST, "K"), (2, 3): (FIRST, "Q")}


def _called(family: Family, names: dict[str, str]) -> Family:
    """``family`` with its kinds called by ``names``, and one more look seen that is no piece of the game."""
    kinds = {names[letter]: replace(kind, letter=names[letter], becomes=tuple(names[b] for b in kind.becomes),
                                    crosses_with=names.get(kind.crosses_with, ""))
             for letter, kind in family.kinds.items()}
    kinds["8"] = Kind("8", steps=(Step(((1, 0),), rides=0, sure=False),))
    return replace(family, kinds=kinds)


def _as_called(cells: dict, names: dict[str, str]) -> dict:
    return {square: (side, names[kind]) for square, (side, kind) in cells.items()}


@pytest.fixture
def kept_on_disk(tmp_path, monkeypatch):
    """An ending worked out and kept under letters, and where it is kept."""
    from core.runtime import state_ownership
    from tools.retain_verified_ending import retain_verified_ending

    if not getattr(searching_by_kind._compiled(), "BOARD_ENDING_TEACHER", False):
        pytest.skip("requires indexed disk support")
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    contents = an_ending_worked_out(SMALL, ENDING, seconds=20, compact=True, distinct=True).values.tobytes()
    body = tmp_path / "proof.i16"
    body.write_bytes(contents)
    return retain_verified_ending(
        SMALL, ENDING, body, layout="distinct-geometry-v2", stored_bytes=len(contents),
        body_sha256=hashlib.sha256(contents).hexdigest(),
        rules_sha256=hashlib.sha256(described(SMALL).encode()).hexdigest(), verified_receipt_sha256="a" * 64).parent


def test_an_ending_kept_under_letters_is_played_from_by_the_numbers_of_her_looks(kept_on_disk) -> None:
    hers = _called(replace(SMALL, count_to_draw=0, repeats_to_draw=0), BY_LOOK)
    pieces = tuple(sorted((side, BY_LOOK[kind]) for side, kind in ENDING))
    for held in (retained_endings(hers), retained_endings(hers, pieces=pieces)):
        assert set(held) == {pieces}
        here = Position(cells=_as_called(ONE_FROM_THE_END, BY_LOOK), turn=FIRST)
        assert held[pieces].value_of(here) == 2
        assert worked_to_the_end(held, hers, here, moves(hers, here)) is not None
    alone = an_ending_worked_out(SMALL, ENDING, seconds=20)
    for turn in (FIRST, SECOND):
        for queen in ((0, 0), (0, 3), (2, 2), (3, 3)):
            cells = {(3, 0): (SECOND, "K"), (1, 1): (FIRST, "K"), queen: (FIRST, "Q")}
            said = held[pieces].value_of(Position(cells=_as_called(cells, BY_LOOK), turn=turn))
            assert said is None or said == alone.value_of(Position(cells=cells, turn=turn))


def test_her_search_and_a_larger_ending_read_it_under_her_names(kept_on_disk, monkeypatch) -> None:
    hers = _called(SMALL, BY_LOOK)
    pieces = tuple(sorted((side, BY_LOOK[kind]) for side, kind in ENDING))
    held = retained_endings(hers)
    here = Position(cells=_as_called(ONE_FROM_THE_END, BY_LOOK), turn=FIRST)
    found = search(hers, here, seconds=0.5, nodes=100, endings=held)
    assert found.move == worked_to_the_end(held, hers, here, moves(hers, here))
    # A knight beside them: taken, it leaves the ending read from disk.
    larger = tuple(sorted((*pieces, (FIRST, BY_LOOK["N"]))))
    led_into = dict(held)
    by_what_was_kept = an_ending_worked_out(hers, larger, seconds=60, held=led_into)
    assert led_into[pieces].paged_values is not None, "it was read, and not worked out again"
    from core.agency import retained_ending_proofs

    monkeypatch.setattr(retained_ending_proofs, "retained_endings", lambda *_args, **_asked: {})
    all_afresh: dict = {}
    afresh = an_ending_worked_out(hers, larger, seconds=60, held=all_afresh)
    assert all_afresh[pieces].paged_values is None and by_what_was_kept.complete
    assert by_what_was_kept.values.tobytes() == afresh.values.tobytes()


@pytest.mark.parametrize("change", [
    lambda f: replace(f, no_move_unattacked="loses"),
    lambda f: replace(f, takes_first=True),
    lambda f: replace(f, rows=5),
    lambda f: replace(f, kinds={**f.kinds, "3": replace(f.kinds["3"], steps=(
        replace(f.kinds["3"].steps[0], offsets=f.kinds["3"].steps[0].offsets[:4]), *f.kinds["3"].steps[1:]))}),
    lambda f: replace(f, kinds={**f.kinds, "3": replace(f.kinds["3"], steps=tuple(
        replace(step, sure=False) for step in f.kinds["3"].steps))}),
    lambda f: replace(f, kinds={**f.kinds, "4": replace(f.kinds["4"], royal=False)}),
    lambda f: replace(f, kinds={**f.kinds, "3": replace(f.kinds["3"], becomes=("0",))}),
])
def test_where_one_rule_it_rests_on_differs_it_is_not_read(kept_on_disk, change) -> None:
    hers = _called(SMALL, BY_LOOK)
    assert retained_endings(hers)
    assert not retained_endings(change(hers))


def test_the_draws_of_the_game_in_hand_are_asked_whatever_the_ending_was_worked_out_under(kept_on_disk) -> None:
    pieces = tuple(sorted((side, BY_LOOK[kind]) for side, kind in ENDING))
    for count, worth in ((20, 2), (7, None)):
        hers = _called(replace(SMALL, count_to_draw=count), BY_LOOK)
        here = Position(cells=_as_called(ONE_FROM_THE_END, BY_LOOK), turn=FIRST, count=7)
        assert checked_decisive_value(retained_endings(hers)[pieces], hers, here) == worth


def test_an_account_that_was_changed_or_is_missing_is_not_read(kept_on_disk) -> None:
    hers = _called(SMALL, BY_LOOK)
    account = kept_on_disk / RULES_FILE
    whole = account.read_text()
    account.write_text(whole.replace('"draw"', '"loses"'))
    assert not retained_endings(hers) and not retained_endings(_called(replace(SMALL, no_move_unattacked="loses"), BY_LOOK))
    account.unlink()
    assert not retained_endings(hers)
    assert retained_endings(SMALL), "under the very account it was worked out in, it needs no other"


def test_a_crossing_counts_only_where_its_partner_can_stand() -> None:
    no_crossing = replace(SMALL, kinds={**SMALL.kinds, "K": replace(SMALL.kinds["K"], crosses_with="")})
    with_rook = ((FIRST, "K"), (FIRST, "R"), (SECOND, "K"))
    assert as_named_here(described(SMALL), ENDING, described(no_crossing)) == (ENDING,)
    assert as_named_here(described(SMALL), with_rook, described(no_crossing)) == ()


def test_where_a_kind_sets_out_from_is_part_of_what_it_rests_on() -> None:
    with_pawn = ((FIRST, "K"), (FIRST, "P"), (SECOND, "K"))
    further_on = replace(CHESS, start={((row + 1, column) if piece == (FIRST, "P") else (row, column)): piece
                                       for (row, column), piece in CHESS.start.items()})
    assert as_named_here(described(CHESS), with_pawn, described(CHESS)) == (with_pawn,)
    assert as_named_here(described(CHESS), with_pawn, described(further_on)) == ()
    assert as_named_here(described(CHESS), ENDING, described(further_on)) == (ENDING,), "no pawn stands in it"


@pytest.mark.parametrize("packed", [{}, {"compact": True, "distinct": True}])
def test_what_she_learns_of_a_kind_that_is_not_in_it_does_not_lose_her_an_ending(packed) -> None:
    worked = an_ending_worked_out(SMALL, ENDING, seconds=20, **packed)
    read_back = endings_from_bytes(endings_as_bytes({ENDING: worked}))
    pawn = replace(SMALL.kinds["P"], steps=SMALL.kinds["P"].steps[:1])
    learned = replace(SMALL, count_to_draw=40, kinds={**SMALL.kinds, "P": pawn})
    here = Position(cells=dict(ONE_FROM_THE_END), turn=FIRST)
    assert checked_decisive_value(read_back[ENDING], learned, here) is None
    kept = kept_under_this_account(read_back, learned)
    assert checked_decisive_value(kept[ENDING], learned, here) == 2
    assert search(learned, here, seconds=0.5, nodes=100, endings=kept).move is not None
    # Kept again and read again, it is still hers.
    again = endings_from_bytes(endings_as_bytes(kept))
    assert checked_decisive_value(again[ENDING], learned, here) == 2
    slower = replace(SMALL.kinds["Q"], steps=(replace(SMALL.kinds["Q"].steps[0], rides=1), *SMALL.kinds["Q"].steps[1:]))
    other_queen = replace(SMALL, kinds={**SMALL.kinds, "Q": slower})
    assert checked_decisive_value(kept_under_this_account(read_back, other_queen)[ENDING], other_queen, here) is None
