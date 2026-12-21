"""A kind of piece is named by how she has seen it go, held against what is written of the pieces its game has
(core/agency/kinds_named_by_how_they_go.py).

LIVE 20 December 2026, all through a game against Stockfish: "I played my piece that runs on the slant from f1 to b5",
"They played their piece that must be kept safe from e8 to g8, crossing with rook". One kind of six was drawn alike in
every font, and her eyes read two of the others as one.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.kinds_named_by_how_they_go import how_it_goes_in_words, named_by_how_they_go
from core.agency.pieces_by_their_kind import FIRST, Position, Step
from core.agency.playing_pieces_by_kind import _names_read_since, said_of_a_move
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

STEPS = {kind: held.steps for kind, held in CHESS.kinds.items()}
#: What is written of each piece here: the very words of how one kind goes, and those a reader could take for another's.
OF = {name: how_it_goes_in_words(STEPS[kind], name) for kind, name in
      {"R": "tower", "N": "rider", "B": "runner", "Q": "lady", "K": "lord", "P": "soldier"}.items()}


def _by_the_words(passage: str, said: list[str]) -> list[float]:
    """A reader that takes a passage at its word: how a piece goes is borne out by the words that say it."""
    return [1.0 if one == passage else -0.5 for one in said]


def test_how_a_kind_goes_is_said_whole_and_a_step_from_its_first_square_is_left_out() -> None:
    assert how_it_goes_in_words(STEPS["R"], "tower") == "The tower moves any number of squares vertically or horizontally."
    assert how_it_goes_in_words(STEPS["Q"], "lady") == \
        "The lady moves any number of squares vertically, horizontally or diagonally."
    assert how_it_goes_in_words(STEPS["K"], "lord") == \
        "The lord moves one square vertically, horizontally or diagonally."
    assert how_it_goes_in_words(STEPS["N"], "rider") == \
        "The rider moves to a square 2 away in one direction and 1 to the side, over anything between."
    assert how_it_goes_in_words(STEPS["P"], "soldier") == \
        "The soldier moves one square forward and captures one square diagonally forward."
    assert how_it_goes_in_words((Step(((1, 1), (1, -1))), Step(((0, 1),), rides=3)), "man") == \
        "The man moves one square diagonally forward or up to 3 squares sideways."
    assert how_it_goes_in_words((), "man") == ""


def test_each_kind_has_the_name_of_what_goes_as_it_does() -> None:
    drawn = {kind: set(OF) for kind in STEPS}
    assert named_by_how_they_go(STEPS, drawn, OF, _by_the_words) == {
        "R": "tower", "N": "rider", "B": "runner", "Q": "lady", "K": "lord", "P": "soldier"}


def test_a_kind_no_font_draws_so_or_two_read_alike_is_not_named() -> None:
    drawn = {kind: set(OF) for kind in STEPS} | {"K": {"rider"}}
    alike = {**OF, "tower": "A piece of the game.", "lady": "A piece of the game."}
    named = named_by_how_they_go(STEPS, drawn, alike, lambda passage, said: (
        [0.4] * len(said) if passage == "A piece of the game." else _by_the_words(passage, said)))
    # The two whose articles say as much of any kind fit either way round, and the lord is drawn as nothing of the sort.
    assert named == {"N": "rider", "B": "runner", "P": "soldier"}


def test_nothing_is_named_where_a_kind_has_not_been_seen_to_go_or_nothing_could_be_read() -> None:
    drawn = {kind: set(OF) for kind in STEPS}
    assert named_by_how_they_go({**STEPS, "Q": ()}, drawn, OF, _by_the_words) == {}
    assert named_by_how_they_go(STEPS, drawn, {**OF, "lady": ""}, _by_the_words) == {}
    assert named_by_how_they_go(STEPS, drawn, OF, lambda passage, said: None) == {}


def test_the_article_read_is_the_one_on_the_sets_own_sense_of_the_word(monkeypatch) -> None:
    import core.epistemics.what_her_record_refutes as reading
    import core.knowledge.local_corpus as corpus
    from core.skills.screen_pursuit_names_for_her_kinds import named_by_what_is_written

    kinds = {"R": "tower", "N": "rider", "B": "runner", "Q": "lady", "K": "lord", "P": "soldier"}
    shelf = {name: [SimpleNamespace(title=name.title(), snippet="A building."),
                    SimpleNamespace(title=f"{name.title()} (Board game)", snippet=OF[name])] for name in OF}
    library = SimpleNamespace(titled_many=lambda names, passage_chars: {name: shelf[name] for name in names})
    monkeypatch.setattr(corpus, "get_local_corpus_store", lambda: library)
    monkeypatch.setattr(reading, "how_far_each_follows", _by_the_words)
    naming = SimpleNamespace(set_of=("WHITE", "BOARD"), names={"R": "tower"},
                             given={kind: (name, "tower") for kind, name in kinds.items()})
    learned = SimpleNamespace(family=lambda: CHESS)
    assert named_by_what_is_written(learned, naming) == kinds
    assert named_by_what_is_written(None, naming) == {}
    naming.set_of = ("WHITE", "CARD")
    assert named_by_what_is_written(learned, naming) == {}


def test_a_move_is_told_by_name_with_whose_piece_it_took_and_whose_it_attacks() -> None:
    learned = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, CHESS.start)
    seat = SimpleNamespace(start=dict(CHESS.start), written_opening_labels={
        square: {"R": "tower", "N": "rider", "B": "runner", "Q": "lady", "K": "lord", "P": "soldier"}[kind]
        for square, (_side, kind) in CHESS.start.items()})
    learned.names, learned.named_by = {"Q": "lord"}, {"Q": "told apart"}
    _names_read_since(seat, learned)
    assert learned.names["Q"] == "lady" and learned.named_by["K"] == "goes as written" and not seat.written_opening_labels
    from dataclasses import replace

    from core.agency.pieces_by_their_kind import moves

    named = replace(CHESS, kinds={kind: replace(held, name=learned.names[kind]) for kind, held in CHESS.kinds.items()})
    here = Position(cells={(0, 4): (FIRST, "K"), (0, 3): (FIRST, "Q"), (6, 3): (1 - FIRST, "P"), (7, 4): (1 - FIRST, "K")},
                    turn=FIRST, unmoved=frozenset())
    takes = next(move for move in moves(named, here) if (move.start, move.end) == ((0, 3), (6, 3)))
    assert said_of_a_move(named, here, takes, learned, True) == \
        "my lady from d1 to d7, taking their soldier, attacking their lord"
    nameless = replace(CHESS, kinds={kind: replace(held, name="") for kind, held in CHESS.kinds.items()})
    told = said_of_a_move(nameless, here, takes, learned, True, whose="their")
    assert told.endswith("attacking my piece that must be kept safe")
