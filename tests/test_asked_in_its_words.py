"""Her questions asked in the words of the page that is to answer them (core/language/asked_in_its_words.py).

LIVE 11 December 2026 her entailment reader took "a piece may move one space diagonally forward" as bearing out "a piece
moves one square diagonally forward" at 0.03, and the same sentence said in the page's words at 1.0. A page's name for a
thing, and the mood its rules are written in, are the page's, and her reader of what follows knows English and none of a
page's names. The grammar here is her own; nothing is stood in for.
"""
from __future__ import annotations

from core.language.asked_in_its_words import asked_in_its_words
from core.making import what_a_board_game_is as board_game


def _moves(name: str) -> list[str]:
    return [said.format(name) for said in board_game.MOVES_SAID.values()]


def _changed(questions: list[str], page: str, kept: list[str]) -> dict[str, str]:
    return {q: r for q, r in zip(questions, asked_in_its_words(questions, page, kept), strict=True) if q != r}


def test_what_her_questions_share_is_named_as_the_page_names_what_stands_in_its_place():
    got = _changed(_moves("man"), "A man may move one point straight or diagonally forward if the point ahead is empty.",
                   ["man"])
    assert got["A man moves one square diagonally forward."] == "A man may move one point diagonally forward."
    assert got["A man moves any number of squares diagonally."] == "A man may move any number of points diagonally.", (
        "a plural is said as English inflects the page's word, where the page has no plural of it")
    stepped = _changed(_moves("man"), "The man moves one step in any direction along the lines of the board.", ["man"])
    assert stepped["A man moves one square in any direction."] == "A man moves one step in any direction."


def test_her_word_said_elsewhere_on_the_page_does_not_hold_its_place():
    """Her own word in another place is not her thing: the square that must be empty is where the piece goes, and what it
    moves by is the step. Her parser reads her "one square forward" with "square" an adjective on "one", and the page's
    "one step" with "one" a numeral on "step"; the two agree that the words are attached."""
    got = _changed(_moves("man"), "A man may move one step forward if the square ahead is empty.", ["man"])
    assert got["A man moves one square forward."] == "A man may move one step forward.", got


def test_what_the_questions_differ_on_is_asked_and_never_renamed():
    """What one question says and another does not is what is asked. Renaming it would make the page's sentence bear out
    whichever question was turned into it."""
    questions = _moves("man")
    page = "A man may move one point orthogonally backward, along a file or a rank."
    for question, restated in zip(questions, asked_in_its_words(questions, page, ["man"]), strict=True):
        for word in {w.strip(",.").lower() for w in question.split()} - {"square", "squares", "moves"}:
            if all(word in {w.strip(",.").lower() for w in other.split()} for other in questions):
                continue
            assert word in restated.lower(), (word, question, restated)


def test_a_word_the_question_took_from_the_page_is_never_renamed():
    """A soldier is not a pawn because it stands where the pawn stands: the pawn is the page's own word, and a sentence of
    soldiers says nothing of it."""
    questions = [said.format("pawn") for said in board_game.MOVES_SAID.values()]
    page = "A soldier may move one point diagonally forward."
    assert asked_in_its_words(questions, page, ["pawn"]) == questions
    assert "A soldier may move one point diagonally forward." in asked_in_its_words(questions, page), (
        "a noun every question has, and none took from the page, is named as the page names it")


def test_a_verb_the_page_denies_lends_the_question_none_of_its_mood():
    """"cannot" is one word of a mood and its negation; its mood alone would say the opposite of the page."""
    got = asked_in_its_words(_moves("man"), "A man cannot move one point backward.", ["man"])
    assert not any(" can " in restated for restated in got), got


def test_a_proper_name_takes_no_determiner():
    questions = [board_game.ROW_SAID.format("pieces", n) for n in board_game._ORDINALS.values()]
    got = asked_in_its_words(questions, "Red's pieces are placed on the first line of the board, at its intersections.")
    assert got[0] == "Red's pieces begin on its first line.", got


def test_a_name_is_taken_only_from_a_sentence_that_says_all_the_question_says():
    """LIVE 11 December 2026 Dablot Prejjesne's "a piece can make multiple jumps" named the squares a piece moves over
    "jumps", Minishogi's "a pawn must be promoted once they reach the furthest rank" named them "rank", and Tori shogi's
    draw by repetition was asked as "The piece must be a position when the same board occurs 2 positions". A noun is named
    the page's way only by a sentence that has every other word of a question that says something, in its place; its verbs
    may be its own, whose paraphrase her entailment reader reads."""
    for page, name in [("A piece can make multiple jumps in one turn even changing direction from one jump to the next.",
                        "piece"), ("A pawn must be promoted once they reach the furthest rank.", "pawn"),
                       ("The general may move one point orthogonally within the palace.", "general")]:
        assert asked_in_its_words(_moves(name), page, [name]) == _moves(name), page
    repeats = [board_game.REPEATS_SAID.format(n) for n in (2, 3, 4)]
    page = "For two positions to be considered the same, the pieces in hand must be the same, as well as the position."
    assert asked_in_its_words(repeats, page) == repeats


def test_what_is_said_of_a_thing_is_never_renamed():
    """"The game is a draw": the draw is what is said of the game, and a page whose game is a loss says the opposite."""
    repeats = [board_game.REPEATS_SAID.format(n) for n in (2, 3, 4)]
    got = asked_in_its_words(repeats, "The match is a loss when the same position occurs 3 times.")
    assert all("draw" in restated for restated in got), got


def test_a_question_with_no_other_is_asked_as_it_is():
    """All of a question alone is what is asked."""
    alone = [board_game.PIECE_SAID.format("man")]
    assert asked_in_its_words(alone, "A man is a token that moves one point forward.", ["man"]) == alone


def test_her_reader_reads_a_rule_said_in_the_page_s_own_words(monkeypatch):
    """Her entailment reader stood in for by one that bears out only what is said in the page's words, as hers did here."""
    from core.epistemics import what_her_record_refutes

    def how_likely_each_follows(premise, hypotheses):
        return [0.9 if h.lower().rstrip(".") in premise.lower() else 0.1 for h in hypotheses]

    monkeypatch.setattr(what_her_record_refutes, "how_likely_each_follows", how_likely_each_follows)
    rules = board_game._Rules("Make me a game", [])
    page = "A man may move one point diagonally forward."
    got = rules.given(page, _moves("man"), kept=["man"])
    asked = list(board_game.MOVES_SAID)
    assert got[asked.index(("step", "forward diagonal"))] == 0.9
    assert got[asked.index(("step", "forward"))] == 0.1, "what is asked stays asked"
    assert rules.given(page, _moves("man")) == got, "a name in every question that the page has too is its own"


def test_more_than_one_of_a_kind_is_said_as_english_says_it():
    """Her board reader asked whether "each side's mans begin on its first row" and "gooses": a plural made by adding "s".
    A name of more than one word is made plural on its head."""
    from core.language.english_grammar import plural

    assert [plural(w) for w in ("man", "goose", "pawn", "sheep", "silver general")] == [
        "men", "geese", "pawns", "sheep", "silver generals"]
    assert board_game._plural("man") == "men"
