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


def test_refreshing_an_opening_checks_another_grid_without_replacing_retained_kinds(monkeypatch) -> None:
    from core.agency import playing_pieces_by_kind as play
    from core.perception.pieces_by_their_look import Looks

    bad, good = (SimpleNamespace(rows=8, columns=8, top=top) for top in (200, 160))
    known = SimpleNamespace(start=KEPT.start, rows=8, columns=8)
    retained = Looks(kinds=[object()], cut=0.25)
    monkeypatch.setattr(play, "squares_of_one_ground", lambda _: bad)
    monkeypatch.setattr(play, "_ruled_by_its_period", lambda _: good)

    def read(_, current=None, *, lattice):
        if current is None:
            return None
        assert current.cut_before == retained.cut and current.before == retained.kinds
        return SimpleNamespace(start=_start("12345321", "6") if lattice is bad else KEPT.start, lattice=lattice)

    monkeypatch.setattr(play, "a_board_of_two_sides_at_its_start", read)
    assert play.a_start_known_again(object(), retained, known).lattice is good


def test_a_learned_piece_name_survives_a_checkpoint_and_is_used_in_speech() -> None:
    from core.agency.how_the_pieces_move import HowThePiecesMove
    from core.agency.pieces_by_their_kind import Move, Position
    from core.agency.playing_pieces_by_kind import said_of_a_move

    start = {(0, 0): (0, "0"), (3, 3): (1, "0")}
    learned = HowThePiecesMove.from_the_start(4, 4, start)
    learned.names_observed_at(start, {(0, 0): "Runner", (3, 3): "Turret"})
    assert learned.names == {}
    learned.names_observed_at(start, {(0, 0): "Runner", (3, 3): "runner"})
    saved = learned.as_memory()
    restored = HowThePiecesMove.from_memory(saved)
    assert restored is not None and restored.named_by == {"0": "shown"}
    position = Position(cells=start, turn=0)
    assert said_of_a_move(restored.family(), position, Move((0, 0), (1, 0)), restored, True) == "my runner from a1 to a2"
    saved["named_by"] = {"0": "guessed"}
    assert HowThePiecesMove.from_memory(saved).named_by == {}
    del saved["names"]
    assert HowThePiecesMove.from_memory(saved).names == {}


def test_visual_naming_shows_each_piece_two_ways_and_keeps_established_names(monkeypatch) -> None:
    import asyncio

    import numpy as np

    from core.agency.how_the_pieces_move import HowThePiecesMove
    from core.agency.playing_pieces_by_kind import Seat
    from core.perception import what_things_look_like
    from core.perception.pieces_by_their_look import Lattice, Looks
    from core.skills.screen_pursuit_names_for_her_kinds import object_names_from_appearance

    start = {(0, 0): (0, "0"), (3, 3): (1, "0"), (0, 1): (0, "1"), (3, 2): (1, "1")}
    picture = np.zeros((80, 80, 3), dtype=np.uint8)
    seat = Seat(Lattice(0, 0, 20, 20, 4, 4), Looks(), 0, 4, 4, start)
    shown = []

    async def sighting_at(frame, box):
        shown.append((frame.shape[:2], box))
        return what_things_look_like.Sighting("runner")

    monkeypatch.setattr(what_things_look_like, "sighting_at", sighting_at)
    labels = asyncio.run(object_names_from_appearance(seat, picture, {"1"}))
    assert labels == {(0, 0): ("runner", "runner"), (3, 3): ("runner", "runner")}
    # Each piece in the whole window and in a crop round it, with the box over the piece in both.
    assert [size for size, _ in shown].count((80, 80)) == 2 and len(shown) == 4
    assert all(0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height for (height, width), box in shown)
    learned = HowThePiecesMove.from_the_start(4, 4, start)
    learned.names["1"], learned.named_by["1"] = "runner", "shown"
    learned.names_observed_at(start, labels, preserve_existing=True, by="told apart")
    assert learned.names == {"1": "runner"}
    learned.names["1"] = "turret"
    learned.names_observed_at(start, labels, preserve_existing=True, by="told apart")
    assert learned.names == {"0": "runner", "1": "turret"} and learned.named_by == {"0": "told apart", "1": "shown"}


def test_a_name_kept_before_she_said_how_is_let_go_where_her_eyes_disagree_on_it() -> None:
    """Invented names. The whole window reads both pieces of one kind as "lancer" and crops round them read "mitre",
    as her eyes read En Croissant's bishops as the knight beside them and then as bishops: the kept name goes. A kept
    name both ways bear out stays, now as one her eyes agreed on."""
    from core.agency.how_the_pieces_move import HowThePiecesMove

    start = {(0, 0): (0, "0"), (3, 3): (1, "0"), (0, 1): (0, "1"), (3, 2): (1, "1"),
             (0, 2): (0, "2"), (3, 1): (1, "2")}
    learned = HowThePiecesMove.from_the_start(4, 4, start)
    learned.names.update({"0": "tower", "2": "lancer"})
    readings = {(0, 0): ("tower", "tower"), (3, 3): ("tower", "tower"),
                (0, 1): ("steed", "steed"), (3, 2): ("steed", "steed"),
                (0, 2): ("lancer", "mitre"), (3, 1): ("lancer", "mitre")}
    learned.names_observed_at(start, readings, preserve_existing=True, by="told apart")
    assert learned.names == {"0": "tower", "1": "steed"}
    assert learned.named_by == {"0": "told apart", "1": "told apart"}
    # Read the old way, the whole window only, the wrong name would have been taken.
    whole_only = HowThePiecesMove.from_the_start(4, 4, start)
    whole_only.names_observed_at(start, {square: said[0] for square, said in readings.items()}, by="told apart")
    assert whole_only.names["2"] == "lancer"
    # A piece her eyes read only one way does not agree with itself.
    learned.names["2"] = "lancer"
    learned.names_observed_at(start, {(0, 2): ("lancer", ""), (3, 1): ("lancer", "lancer")}, preserve_existing=True,
                              by="told apart")
    assert "2" not in learned.names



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


def test_a_kind_is_named_by_her_eyes_only_where_the_other_kinds_were_read_too() -> None:
    """LIVE 21 December 2026 her eyes read her queen as "king" and their time ran out before her king: the name was
    kept, and nothing read it again."""
    from core.agency.how_the_pieces_move import HowThePiecesMove

    start = {(0, 0): (0, "0"), (3, 3): (1, "0"), (0, 1): (0, "1"), (3, 2): (1, "1"), (0, 2): (0, "2")}
    first_two = {(0, 0): ("tower", "tower"), (3, 3): ("tower", "tower")}
    learned = HowThePiecesMove.from_the_start(4, 4, start)
    learned.names_observed_at(start, first_two, preserve_existing=True, by="told apart")
    assert learned.names == {}, "the others may be towers as well"
    learned.names_observed_at(start, {**first_two, (0, 1): ("tower", "steed"), (3, 2): ("tower", "steed"),
                                      (0, 2): ("mitre", "mitre")}, preserve_existing=True, by="told apart")
    assert learned.names == {}, "another kind was called a tower too"
    learned.names_observed_at(start, {**first_two, (0, 1): ("steed", "steed"), (3, 2): ("steed", "steed"),
                                      (0, 2): ("mitre", "mitre")}, preserve_existing=True, by="told apart")
    assert learned.names == {"0": "tower", "1": "steed"}, "one piece read alone is a witness and is not named"

    # A name kept as "seen" before this was asked is read again, and let go where another kind is called it.
    kept = learned.as_memory()
    kept["named_by"] = {"0": "seen", "1": "told apart"}
    again = HowThePiecesMove.from_memory(kept)
    assert again is not None and again.named_by == {"1": "told apart"}
    again.names_observed_at(start, {**first_two, (0, 2): ("tower", "tower")}, preserve_existing=True, by="told apart")
    assert again.names == {"1": "steed"}
