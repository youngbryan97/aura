"""What a text calls things (core/language/what_a_text_calls_things.py), and her board reader asking its questions in
those names.

LIVE 12 December 2026 her board reader asked "a rook moves any number of squares along a row or a column" of Chess's "a
rook can move any number of squares along a rank or file", and it followed at 0.027. Wikipedia's article on Chess says
"eight rows (called ranks) and eight columns (called files)". The grammar and the dictionary here are her own; nothing
is stood in for.
"""
from __future__ import annotations

import pytest

from core.language import what_a_word_names as words
from core.language.english_grammar import indefinite_article
from core.language.what_a_text_calls_things import in_the_names_given, names_given
from core.making import what_a_board_game_is as board_game

needs_wordnet = pytest.mark.skipif(words._verbs() is None, reason="WordNet is not on this host")

CHESS = ("The game is played on a square board of eight rows (called ranks) and eight columns (called files).\n"
         "A rook can move any number of squares along a rank or file.")


@needs_wordnet
def test_a_verb_gives_a_name_where_a_sense_of_it_is_a_kind_of_naming():
    assert [words.gives_a_name(v) for v in ("call", "term", "dub", "title", "name")] == [True] * 5
    assert [words.gives_a_name(v) for v in ("know", "label", "consider", "make", "move")] == [False] * 5
    assert words.gives_a_name("qwzx") is None


@needs_wordnet
def test_a_name_is_read_where_a_verb_of_naming_gives_one_to_a_kind():
    assert names_given([CHESS]) == {"row": "rank", "column": "file"}
    assert names_given(["A row is called a rank."]) == {"row": "rank"}
    assert names_given(["The pieces are called stones."]) == {"piece": "stone"}


@needs_wordnet
def test_a_name_given_to_one_thing_names_no_kind():
    """"A piece called the king" says nothing of what pieces are called, and "a special move called castling" nothing
    of what moves are."""
    assert names_given(["Each player has a piece called the king."]) == {}
    assert names_given(["There is also a special move called castling which moves the king and a rook."]) == {}
    assert names_given(["The players, referred to as White and Black, each control sixteen pieces."]) == {}


@needs_wordnet
def test_a_name_given_to_some_of_a_kind_names_no_kind():
    """Wikipedia's articles, read 12 December 2026: what a clause or a noun before it narrows is not the kind, and its
    name is not the kind's."""
    assert names_given(["A forced variation that involves a sacrifice and usually results in a tangible gain is called "
                        "a combination."]) == {}
    assert names_given(["A sequence leading to checkmate is called a yose (mating attack)."]) == {}
    assert names_given(["They are usually console applications (called engines) which communicate their moves in "
                        "text form."]) == {}
    assert names_given(["Crowned pieces, called kings, can move freely multiple steps in any diagonal direction."]) == {}
    assert names_given(["A piece with such a move is called a dabbabah in some chess variants."]) == {}
    # What it costs: her grammar cannot tell an adjective every row has from one that picks some rows out.
    assert names_given(["Horizontal rows are called ranks."]) == {}


@needs_wordnet
def test_a_word_given_two_names_is_read_as_given_neither():
    assert names_given(["Rows are called ranks.", "Rows are called lines."]) == {}


def test_a_question_is_asked_in_the_names_given_in_its_own_number_and_article():
    names = {"row": "rank", "column": "file"}
    assert in_the_names_given("A rook moves any number of squares along a row or a column.", names, ["rook"]) == (
        "A rook moves any number of squares along a rank or a file.")
    assert in_the_names_given("A piece moves along rows.", names) == "A piece moves along ranks."
    assert in_the_names_given("A piece moves along a row.", {"row": "intersection"}) == (
        "A piece moves along an intersection.")
    assert indefinite_article("hour") == "an" and indefinite_article("unit") == "a"


def test_a_word_the_question_took_from_the_page_is_never_renamed():
    assert in_the_names_given("A row moves one square forward.", {"row": "rank"}, ["row"]) == (
        "A row moves one square forward.")
    assert in_the_names_given("A rook moves one square forward.", {}) == "A rook moves one square forward."


@needs_wordnet
def test_her_board_reader_asks_each_rule_in_the_names_its_page_gives(monkeypatch):
    asked: list[str] = []

    def follows(self, premise, hypotheses):
        asked.extend(hypotheses)
        return [1.0 if "rank" in h else 0.0 for h in hypotheses]

    monkeypatch.setattr(board_game._Rules, "_follows", follows)
    rules = board_game._Rules("Make me a game of Chess", [CHESS])
    assert rules.called == {"row": "rank", "column": "file"}
    moves = [said.format("rook") for said in board_game.MOVES_SAID.values()]
    got = rules.given("A rook can move any number of squares along a rank or file.", moves, kept=["rook"])
    along = list(board_game.MOVES_SAID).index(("slide", "orthogonal"))
    assert "A rook can move any number of squares along a rank or a file." in asked, "in the page's names and mood"
    assert got[along] == 1.0, "a question is as likely as the likeliest way it is asked"
    assert "A rook moves any number of squares along a row or a column." in asked, "and it is still asked as it is"
    assert not any("rank" in h and "forward" in h for h in asked), (
        "a question the premise does not say all of is not asked in the page's names")


def test_a_question_in_names_given_elsewhere_is_asked_only_of_a_sentence_that_says_all_of_it():
    """Asked of every sentence, "players drop their pieces into the files of the board" followed 0.66 from a sentence of
    Chess that says nothing of dropping (LIVE 12 December 2026)."""
    from core.language.asked_in_its_words import restated_in_its_words

    got = restated_in_its_words(["A rook moves any number of squares along a rank or a file.",
                                 "Players drop their pieces into the files of the board."],
                                "A rook can move any number of squares along a rank or file.", ["rook"])
    assert got == ["A rook can move any number of squares along a rank or a file.", None]
    alone = restated_in_its_words(["A rook moves any number of squares along a rank or a file."],
                                  "A rook can move any number of squares along a rank or file.", ["rook"])
    assert alone == ["A rook can move any number of squares along a rank or a file."], "a question alone is weighed too"


def test_what_the_sentence_before_said_a_kind_did_is_the_kind_s_where_it_is_named_again():
    """LIVE 12 December 2026 Chess's knight read no way of moving: its own sentence says where it goes only by what those
    squares are not, and the next says the L of "the move"."""
    page = ('A knight moves to any of the closest squares that are not on the same rank, file, or diagonal. (Thus the '
            'move forms an "L"-shape: two squares vertically and one square horizontally, or two squares horizontally '
            'and one square vertically.) The knight is the only piece that can jump over other pieces.')
    rules = board_game._Rules("", [page])
    clauses = board_game._clauses(rules, "knight")
    shaped = [c for c in clauses if c.startswith("A knight's move")]
    assert shaped and "two squares vertically and one square horizontally" in shaped[0], clauses
    assert not any(c.startswith("A knight forms") for c in clauses), "the move forms the L, not the knight"
