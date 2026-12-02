"""A board read under other names for its pieces than her record's start is not taken for that game's start.

Everything she learned of a game is kept under the names of its kinds, and each game she sits down to she takes the
board as it reads for the start of the game she knows. LIVE 1 December 2026 the board read with every kind one name
up; taken for the start, it put her learned ways under the wrong pieces. A reading that names most of its pieces
otherwise than her record's start names those squares, as it stands or turned for the other side's seat, is not taken
for it; one misread piece among the rest is.
"""
from __future__ import annotations

from types import SimpleNamespace

from core.skills.screen_pursuit_board_of_pieces import _other_kinds_than_it_begins_with


def _start(back: str, pawn: str) -> dict:
    cells = {}
    for column, kind in enumerate(back):
        cells[(0, column)] = (0, kind)
        cells[(7, column)] = (1, kind)
        cells[(1, column)] = (0, pawn)
        cells[(6, column)] = (1, pawn)
    return cells


KEPT = SimpleNamespace(start=_start("01234210", "5"))


def test_the_same_kinds_in_the_same_numbers_are_the_start_whichever_side_she_sits_at() -> None:
    assert not _other_kinds_than_it_begins_with(_start("01234210", "5"), KEPT)
    # Seen from the other side, the royal piece and the strongest stand on each other's files.
    assert not _other_kinds_than_it_begins_with(_start("01243210", "5"), KEPT)


def test_every_kind_read_one_name_up_is_not_the_start() -> None:
    assert _other_kinds_than_it_begins_with(_start("12345321", "6"), KEPT)


def test_one_misread_piece_among_the_rest_is_still_the_game_she_knows() -> None:
    misread = _start("01234210", "5")
    misread[(0, 4)] = (0, "7")
    assert not _other_kinds_than_it_begins_with(misread, KEPT)
    held_misread = SimpleNamespace(start=dict(misread))
    assert not _other_kinds_than_it_begins_with(_start("01234210", "5"), held_misread)


def test_a_first_game_has_nothing_to_hold_it_to() -> None:
    assert not _other_kinds_than_it_begins_with(_start("12345321", "6"), SimpleNamespace(start={}))
    assert not _other_kinds_than_it_begins_with(_start("12345321", "6"), None)


def test_looks_kept_that_cannot_be_read_back_are_said(caplog, monkeypatch) -> None:
    """Read back as none, kept looks would have the next board name its kinds afresh; that is said."""
    import logging

    import core.runtime.what_she_learned as learned
    from core.skills import screen_pursuit_board_of_pieces as board

    monkeypatch.setattr(learned, "recall", lambda record: {"app": "A Board App", "looks": {"kinds": ["not a look"]}})
    with caplog.at_level(logging.WARNING, logger=board.logger.name):
        kept = board._what_she_kept("A Board App")
    assert not kept["looks"].kinds
    assert any("could not be read back" in record.getMessage() for record in caplog.records)
