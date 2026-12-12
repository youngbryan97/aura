"""A game of pieces on a board of squares is read from its rules into the game piece of her engine (core/making/pieces/game.js),
and nothing of it is a game she was given.

Bryan, 9 December 2026: "those kits should be general. i didnt really want them of specific games. the idea is to be able to
build ANYTHING". The board kit held four games and read what was asked as the nearest of them: a chess explorer was built as
tiles to slide. Her reader (core/making/what_a_board_game_is.py) reads who plays, what is put down, how each kind of piece moves
and takes, where it begins and how it ends, each by entailment from a plain sentence of play, and names what it cannot read.
Her entailment reader is stood in for here; the grammar is her own.
"""
from __future__ import annotations

import asyncio

import pytest

from core.making import looking_it_up, maker
from core.making import what_a_board_game_is as board_game
from core.making.design import Design
from core.making.kits import GAME, IN_TURNS, KITS, GameCourse, game_controls, kit_named
from core.understanding.workbench import Work


@pytest.fixture
def follows(monkeypatch):
    """Her entailment reader, stood in for: a hypothesis follows from a premise where the words beside each other in the list
    are in the premise and in the hypothesis."""
    from core.epistemics import what_her_record_refutes

    pairs: list[tuple[str, str]] = []

    def how_likely_each_follows(premise, hypotheses):
        return [0.9 if any(a in premise.lower() and b in h.lower() for a, b in pairs) else 0.1 for h in hypotheses]

    monkeypatch.setattr(what_her_record_refutes, "how_likely_each_follows", how_likely_each_follows)
    return pairs


def test_a_game_of_putting_pieces_down_is_read_with_its_board_and_its_end(follows):
    follows += [("two players", "two players play"), ("placing", "places a new piece"), ("7 by 7", "the board is 7 by 7."),
                ("five in a row", "gets 5 of their pieces in a row")]
    got = board_game.read("Two players take turns placing stones on a 7x7 board; five in a row wins.")
    assert got.gaps == [] and got.course is not None
    course = got.course
    assert (course["columns"], course["rows"], course["sides"]) == (7, 7, 2), "a size written 7x7 is read as 7 by 7"
    assert course["adds"] == [{"kind": "piece"}] and course["ends"] == [{"when": "line", "n": 5, "then": "wins"}]
    assert GameCourse.model_validate(course).columns == 7, "what is read is what the game piece takes"


def test_a_piece_is_read_a_clause_at_a_time_so_how_it_moves_and_how_it_takes_stay_apart(follows):
    """Read whole, "steps forward and captures diagonally forward" bore out moving diagonally (0.98) and not moving forward
    (0.01), 9 December 2026. Each clause is its own sentence with the kind doing it, read first for whether it is how it takes."""
    follows += [("5 by 5", "the board is 5 by 5."),
                ("steps one square forward", "moves one square forward."),
                ("captures one square diagonally", "captures an opponent's piece."),
                ("captures one square diagonally", "captures diagonally forward."),
                ("row nearest", "soldiers along the row nearest"), ("far side wins", "far side of the board wins"),
                ("begins with soldiers", "a soldier is one of the playing pieces")]
    got = board_game.read("On a 5 by 5 board each player begins with soldiers on the row nearest them. A soldier steps one square "
                          "forward and captures one square diagonally forward. Reaching the far side wins.")
    assert got.gaps == [], got.gaps
    soldier = next(k for k in got.course["kinds"] if k["name"] == "soldier")
    assert soldier["moves"] == [{"how": "step", "dirs": "forward", "to": "empty"}, {"how": "step", "dirs": "forward diagonal", "to": "rival"}], \
        "a way of taking beside the ways it moves is its own, and it moves only onto empty squares"
    assert {"kind": "soldier", "side": "both", "rows": 1, "squares": "all"} in got.course["start"]
    assert {"when": "reach", "then": "wins"} in got.course["ends"]


def test_what_it_does_said_of_they_is_said_of_the_kind_before(follows):
    follows += [("l shape", "in an l shape")]
    clauses = board_game._clauses(board_game._Rules("The knights stand in the corners. They move in an L shape."), "knight")
    assert "A knight move in an L shape." in clauses, clauses


def test_what_cannot_be_read_is_named_and_nothing_is_built(follows):
    got = board_game.read("Build a habit tracker app.")
    assert got.course is None
    assert "how big the board is" in got.gaps and any(g.startswith("any way to play") for g in got.gaps) and "how it ends" in got.gaps


def test_a_game_named_and_not_said_is_looked_up_and_none_found_is_a_gap(follows, monkeypatch):
    asked = []

    async def looked(what):
        asked.append(what)
        return []

    monkeypatch.setattr(board_game, "rules_looked_up", looked)
    got = asyncio.run(board_game.course_of("Make a game of Corners."))
    assert asked == ["Make a game of Corners."] and got.course is None and "its rules, which were not found" in got.gaps


def test_what_was_asked_that_says_how_it_is_played_is_not_looked_up(follows, monkeypatch):
    follows += [("dropping", "drop their pieces into the columns"), ("6 columns", "has 6 columns"), ("5 rows", "has 5 rows"),
                ("three in a row", "gets 3 of their pieces in a row")]

    async def looked(_what):
        raise AssertionError("rules given are not looked up")

    monkeypatch.setattr(board_game, "rules_looked_up", looked)
    got = asyncio.run(board_game.course_of("A dropping game with 6 columns and 5 rows where three in a row wins."))
    assert got.course is not None and got.course["adds"] == [{"kind": "piece", "drop": True}] and got.course["columns"] == 6


def test_the_game_kit_takes_only_what_can_be_played_and_says_how_it_is_pressed():
    assert KITS[IN_TURNS].name == GAME and kit_named("board") is not None, "the four-game board kit is kept for what was made on it"
    with pytest.raises(ValueError):
        GameCourse(columns=3, rows=3, kinds=[{"name": "piece"}], ends=[{"when": "full", "then": "draws"}])
    course = {"columns": 8, "rows": 8, "kinds": [{"name": "man", "moves": [{"how": "step", "dirs": "forward diagonal"}]}], "adds": [],
              "ends": [{"when": "no moves", "then": "loses"}]}
    assert game_controls(course) == [{"input": "pointer", "does": "chooses a piece of yours, then the square it goes to"}]
    assert KITS[IN_TURNS].painted(course) == ["man"], "the kinds that move are painted, and a counter put down is not"


def test_a_game_that_cannot_be_read_is_made_as_before_and_what_was_missing_said(tmp_path, monkeypatch):
    async def read(_asked):
        return board_game.Reading(None, gaps=["how big the board is"])

    monkeypatch.setattr(board_game, "course_of", read)
    work = Work("w", "x")
    made = maker._Maker("Make go.", ask=None, write=None, work=work, folder=tmp_path, browser=object())
    design = Design(name="Go", kind="game", about="x", played=IN_TURNS)
    assert asyncio.run(made._on_a_kit(design, KITS[IN_TURNS])) is design


class _Library:
    """Her library, stood in for: one article, found by its title."""

    def __init__(self, title: str, body: str) -> None:
        self.title, self.text = title, body

    def search_titles(self, name, limit=8, about=()):
        return [type("Hit", (), {"title": self.title, "doc_id": 1})()] if name.lower() == self.title.lower() else []

    def by_title(self, spelling):
        return type("Hit", (), {"title": self.title, "doc_id": 1})() if spelling.lower() == self.title.lower() else None

    def body(self, _doc_id, max_chars=0):
        return self.text


def _no_web(monkeypatch):
    import core.search.engines_in_her_browser as engines
    import core.search.pages_read_whole as pages

    async def nothing(*_args, **_kwargs):
        return {}

    async def no_pages(*_args, **_kwargs):
        return []

    monkeypatch.setattr(engines, "search_in_her_browser", nothing)
    monkeypatch.setattr(pages, "pages_from_browser_results", no_pages)


def test_rules_the_web_does_not_give_are_read_from_her_library_and_why_is_said(monkeypatch):
    """LIVE 10 December 2026, "Make me a game of Halma": the web gave nothing kept, in under a second and saying nothing of
    why, and the game was made by her model. Her library has the article."""
    _no_web(monkeypatch)
    monkeypatch.setattr(looking_it_up, "names_in", lambda _asked: ["Halma"])
    monkeypatch.setattr(board_game, "_how_likely_rules", lambda text: 0.9 if "jump" in text else 0.1)
    library = _Library("Halma", "Halma is a board game. Each player moves one piece a turn, or jumps over pieces.")
    got = asyncio.run(board_game.rules_looked_up("Make me a game of Halma", library=library))
    assert [where for where, _text in got] == ["the article Halma in her library"]
    assert got.why == ["no page could be read from the web for 'What are the rules of Halma?'"]


def test_a_page_her_reader_could_not_read_when_it_came_is_read_again(monkeypatch):
    """Her reader is not to be had while another part of her is loading it: that is not the page failing to be rules."""
    _no_web(monkeypatch)
    monkeypatch.setattr(looking_it_up, "names_in", lambda _asked: ["Halma"])
    tries: list[str] = []

    def busy_then_read(_text):
        tries.append("read")
        return None if len(tries) == 1 else 0.9

    monkeypatch.setattr(board_game, "_how_likely_rules", busy_then_read)
    got = asyncio.run(board_game.rules_looked_up("Make me a game of Halma", library=_Library("Halma", "Pieces jump.")))
    assert len(got) == 1 and len(tries) == 2


def test_what_was_looked_at_is_said_where_no_rules_are_found(follows, monkeypatch):
    async def looked(_what):
        return looking_it_up.Looked([], ["her library has no article on Corners"])

    monkeypatch.setattr(board_game, "rules_looked_up", looked)
    got = asyncio.run(board_game.course_of("Make a game of Corners."))
    assert "its rules, which were not found (her library has no article on Corners)" in got.gaps


def test_a_thing_named_by_a_word_her_reader_does_not_know_is_looked_up_first(monkeypatch):
    from core.epistemics import what_her_record_refutes as refutes

    monkeypatch.setattr(refutes, "spelled_whole", lambda word: word.lower() not in {"corners"})
    assert looking_it_up.names_in("Make a game of Corners.") == ["Corners", "game"]
    monkeypatch.setattr(refutes, "spelled_whole", lambda _word: True)
    assert looking_it_up.names_in("Make a game of Corners.") == ["game", "Corners"], "where every word is known, as said"


def test_how_an_app_works_something_out_is_read_from_her_library_where_the_web_gives_nothing(monkeypatch):
    """The formula lookup goes the same way: an app asked to work out a body mass index with no web has her library's
    article, every page kept that has text, for the formula reader to choose among."""
    from core.making import sums_looked_up

    _no_web(monkeypatch)
    monkeypatch.setattr(looking_it_up, "names_in", lambda _asked: ["body mass index"])
    library = _Library("body mass index", "The BMI is the body mass divided by the square of the body height.")
    got = asyncio.run(sums_looked_up.looked_up("a body mass index calculator", library=library))
    assert [where for where, _text in got] == ["the article body mass index in her library"]


def test_what_is_said_of_a_piece_in_general_makes_no_other_word_a_kind(follows):
    """LIVE 10 December 2026 a rules page of Halma made a kind of piece of "hop", "camp", "objective" and "gameplay": what it
    said a piece does was said of every noun it said anything of. A kind is one the rules say is one of the pieces, and say
    something of by its own name that is a way it moves."""
    follows += [("8 by 8", "the board is 8 by 8."), ("one square in any direction", "moves one square in any direction."),
                ("rows nearest", "pieces along the two rows nearest"), ("far side", "far side of the board wins"),
                ("each player has pieces", "a piece is one of the playing pieces")]
    got = board_game.read("On an 8 by 8 board each player has pieces on the two rows nearest them. A piece moves one square in "
                          "any direction. The camp holds the pieces. The objective is reaching the far side.")
    assert [k["name"] for k in got.course["kinds"]] == ["piece"], got.course["kinds"]


def test_what_it_does_after_a_colon_is_said_of_the_kind_before_the_colon(follows):
    """LIVE 11 December 2026 Hexapawn's rules said "a pawn may be moved in two different ways: it may be moved one square
    vertically forward, or it may capture a pawn one square diagonally ahead of it", and both ways were lost: read apart, "it"
    after the colon was said of nothing."""
    clauses = board_game._clauses(board_game._Rules("A pawn may be moved in two different ways: it may be moved one square forward, "
                                                    "or it may capture a pawn one square diagonally ahead of it."), "pawn")
    assert "A pawn may be moved one square forward." in clauses, clauses
    assert any(c.startswith("A pawn may capture a pawn one square diagonally") for c in clauses), clauses


def test_what_a_player_is_to_do_to_a_piece_said_with_to_is_an_aim_and_not_a_way_it_moves(follows):
    clauses = board_game._clauses(board_game._Rules("The aim of the game is for a player to either advance a pawn to the opposite end "
                                                    "of the board or capture every pawn."), "pawn")
    assert not any(c.startswith("A player") for c in clauses), clauses
    told = board_game._clauses(board_game._Rules("Jump a peg over another peg into an empty hole."), "peg")
    assert any(c.lower().startswith("a player jump") for c in told), "what a player is told to do to it is still read"


def test_an_end_of_a_puzzle_solved_alone_is_not_read_of_a_game_two_play(follows):
    """LIVE 11 December 2026 Hexapawn's rules, played by two, bore out "the puzzle is solved when only one piece is left", and
    its course was won by losing pieces."""
    follows += [("two players", "two players play against each other."), ("5 by 5", "the board is 5 by 5."),
                ("steps one square forward", "moves one square forward."), ("row nearest", "soldiers along the row nearest"),
                ("begins with soldiers", "a soldier is one of the playing pieces"), ("far side wins", "far side of the board wins"),
                ("only one piece is left", "only one piece is left")]
    got = board_game.read("Two players play on a 5 by 5 board, and each begins with soldiers on the row nearest them. A soldier "
                          "steps one square forward. Reaching the far side wins. Play stops when only one piece is left.")
    assert got.course is not None, got.gaps
    assert {"when": "left", "n": 1, "then": "wins"} not in got.course["ends"], got.course["ends"]
    assert {"when": "reach", "then": "wins"} in got.course["ends"]


def test_a_rule_said_only_as_a_condition_is_not_read_as_a_rule_of_the_game(follows):
    """LIVE 11 December 2026 Hexapawn's article said "if one restricts 3×3 hexapawn with the additional rule that capturing is
    always compulsory, the result is the game Dawson's chess", and her reader made taking compulsory in Hexapawn. A clause put
    as the condition of another is supposed, not said to hold; a rule with a condition is still a rule."""
    follows += [("compulsory", "must capture")]
    rules = board_game._Rules("Make me a game")
    supposed = "If one restricts the game with the additional rule that capturing is always compulsory, the result is another game."
    assert rules.given(supposed, [board_game.MUST_TAKE_SAID]) == [0.1]
    assert rules.given("If a player can capture, capturing is compulsory.", [board_game.MUST_TAKE_SAID]) == [0.9]
    assert rules.given("Capturing is compulsory.", [board_game.MUST_TAKE_SAID]) == [0.9]
    assert board_game._supposed("A player loses if they have no legal moves.") == [("they have no legal moves", "A player loses.")]


def test_a_draw_by_the_same_position_is_read_with_its_number_and_a_count_of_moves_is_not(follows):
    """A game the rules draw when the same position comes so many times ends there in the board engine and in her player. A
    draw after so many moves is not read: rules count each player's moves without saying so, and read as moves in all it would
    end a game at half its length."""
    follows += [("two players", "two players play against each other."), ("5 by 5", "the board is 5 by 5."),
                ("steps one square", "moves one square in any direction."), ("row nearest", "soldiers along the row nearest"),
                ("begins with soldiers", "a soldier is one of the playing pieces"), ("cannot move loses", "cannot make a move loses"),
                ("forty moves each", "each player has made 40 moves in a row"), ("threefold", "occurs 3 times")]
    got = board_game.read("Two players play on a 5 by 5 board, and each begins with soldiers on the row nearest them. A soldier "
                          "steps one square any way. A player who cannot move loses. After forty moves each with no capture the game "
                          "is drawn, and so is a threefold repetition of the same position.")
    assert got.course is not None, got.gaps
    assert {"when": "repeats", "n": 3, "then": "draws"} in got.course["ends"], got.course["ends"]
    assert not [e for e in got.course["ends"] if e["when"] == "count"], got.course["ends"]
    assert board_game._NUMBER_WORDS["fifty"] == 50 and board_game._NUMBER_WORDS["threefold"] == 3


def test_a_rule_is_read_from_the_sentences_nearest_it_in_words_as_well_as_in_meaning(monkeypatch):
    """LIVE 11 December 2026 Chess's fifty-move rule ranked 17th of 515 sentences by meaning for a draw after so many moves,
    behind sentences about other ends, and only the six nearest are read. Ranked by its words as well and the two fused, as
    her search fuses its rankings, a sentence that says what is asked about in its words is among those read."""
    import numpy as np

    from core.language import learned_matcher

    filler = [f"Players often discuss opening number {i} at length in their clubs." for i in range(40)]
    rule = "If during the previous 50 moves no pawn has been moved and no capture has been made, either player can claim a draw."
    page = " ".join([*filler, rule])
    # Meaning that puts the rule last, so only its words can bring it among those read.
    monkeypatch.setattr(learned_matcher, "embed_sentences", lambda texts: np.asarray(
        [[0.0, 1.0] if ("50 moves" in t or "without a capture" in t) else [1.0, 0.0] for t in texts]))
    near = board_game._Rules("Make me a game", [page])._near(["The game is a draw after some moves in a row without a capture."])
    assert any(rule in w for w in near), near


def test_those_who_play_are_not_pieces_whatever_the_rules_say_they_do(follows):
    """LIVE 11 December 2026 Kōnane's "a player captures an enemy piece by hopping over it with their own piece" was read as a
    player that hops, and its pieces were never tried. The reader's own word for those who play is read from its own
    sentences of who plays, by grammar."""
    assert board_game._who_plays() == {"player", "person"}
    follows += [("hopping over", "jumps over a piece next to it")]
    got = board_game._named(board_game._Rules("A player captures an enemy piece by hopping over it with their own piece."))
    assert "player" not in got and "piece" in got, got


def test_a_noun_her_dictionary_has_only_with_the_word_before_it_is_judged_whole(follows):
    """Wikipedia's Rules of chess, read 12 December 2026: in "except when capturing en passant" her grammar reads
    "passant" as what is captured, and it was taken for a kind of piece. Her dictionary has no noun "passant" and has "en
    passant" whole, as a capture, which has no body."""
    from core.language import what_a_word_names as words

    if words._nouns() is None:
        pytest.skip("WordNet is not here")
    rules = board_game._Rules("A pawn moves one square forward. It cannot move to those squares when vacant except when "
                              "capturing en passant.")
    got = board_game._named(rules)
    assert "passant" not in got and "pawn" in got, got


def test_only_what_speaks_of_a_thing_as_a_thing_says_it_is_a_piece(follows, monkeypatch):
    """LIVE 11 December 2026 "an ability is one of the playing pieces" followed 0.93 from a sentence of Russian draughts on
    offering a draw, which says nothing of an ability, and "a taking is" 0.98 from Arimaa's "taking an opponent's camel
    hostage", which says "taking" as a doing. That a thing is a piece is read only from what says it, by her grammar, as a
    noun."""
    import numpy as np

    from core.language import learned_matcher

    monkeypatch.setattr(learned_matcher, "embed_sentences", lambda texts: np.ones((len(texts), 2)))
    follows += [("draw", "one of the playing pieces"), ("hostage", "one of the playing pieces"),
                ("camel moves", "a camel is one of the playing pieces")]
    page = ("If a player offers a draw and the other accepts, the game is drawn. Players often talk about their openings. "
            "One powerful tactic is taking an opponent's camel hostage. Clubs meet on Tuesdays. Games last an hour. "
            "A camel moves one square up, down, left or right.")
    rules = board_game._Rules("Make me a game", [page])
    taking = [board_game.PIECE_SAID.format("taking")]
    assert rules.likely(taking) == [0.9], "read from anything near, it follows from what says nothing of it"
    assert rules.likely(taking, about="taking") == [0.0]
    assert rules.likely([board_game.PIECE_SAID.format("camel")], about="camel") == [0.9]
    assert board_game._speaks_of("Hostage-taking occurs near a trap.", "taking")


def test_a_row_is_solved_square_by_square_from_what_stands_next_to_what():
    """Xiangqi's article says where its pieces begin by what stands next to what: "the two advisors start on each side of the
    general", "horses begin the game next to the elephants". Anchored kinds are placed first, then each kind said to stand
    next to one placed takes the free squares beside it, a round at a time; a square two kinds would take at once is left to
    neither."""
    got = board_game._placed(9, {"general": frozenset({4}), "chariot": frozenset({0, 8})},
                             {"advisor": {"general"}, "elephant": {"advisor"}, "horse": {"elephant", "chariot"}})
    assert got == {"general": {4}, "chariot": {0, 8}, "advisor": {3, 5}, "elephant": {2, 6}, "horse": {1, 7}}, got
    assert board_game._placed(9, {"king": frozenset({4}), "queen": frozenset({4})}, {}) == {}
    assert board_game._placed(5, {"king": frozenset({2})}, {"rook": {"king"}, "bishop": {"king"}}) == {"king": {2}}


def test_a_row_listed_end_to_end_by_its_pieces_is_read_by_its_grammar(follows, monkeypatch):
    """Chess's article lists its first row: "in the following order, from left to right: rook, knight, bishop, queen, king,
    bishop, knight, rook". A run of as many names of kinds as the board has columns is that row, read by the parse; which
    row it is, is read from its sentence."""
    import numpy as np

    from core.language import learned_matcher

    monkeypatch.setattr(learned_matcher, "embed_sentences", lambda texts: np.ones((len(texts), 2)))
    follows += [("first rank", "on its first row")]
    page = ("To start the game, White's pieces are placed on the first rank in the following order, from left to right: rook, "
            "knight, bishop, queen, king, bishop, knight, rook. Pawns are placed on each square of the second rank.")
    got = board_game._listed(board_game._Rules("Make me a game", [page]), ["rook", "knight", "bishop", "queen", "king", "pawn"], 8)
    assert {n: (r, set(f)) for n, (r, f, _p) in got.items()} == {
        "rook": (0, {0, 7}), "knight": (0, {1, 6}), "bishop": (0, {2, 5}), "queen": (0, {3}), "king": (0, {4})}, got
    assert board_game._listed(board_game._Rules("Make me a game", [page]), ["rook", "knight", "bishop"], 8) == {}


def test_a_kind_the_page_counts_begins_on_as_many_squares_as_it_counts(monkeypatch):
    """LIVE 11 December 2026 Shogi's "in the second rank, each player places their bishop ..." was read as bishops filling the
    row, nine of them. How many of a kind a side has is read by grammar, a number on its name, where the page gives one
    number for it."""
    import numpy as np

    from core.language import learned_matcher

    monkeypatch.setattr(learned_matcher, "embed_sentences", lambda texts: np.ones((len(texts), 2)))
    page = ("Each player has one king, one bishop, two knights and nine pawns. The pawns stand on the third rank. "
            "A variant gives each player two bishops and one king.")
    got = board_game._counts(board_game._Rules("Make me a game", [page]), ["king", "bishop", "knight", "pawn", "rook"])
    assert got == {"king": 1, "knight": 2, "pawn": 9}, got


def test_a_start_is_as_many_squares_as_the_page_counts_of_its_kind():
    """LIVE 11 December 2026 Minishogi's one pawn a side was read as filling the two rows nearest each side. A start of a kind
    the page counts covers as many squares as it counts, however it was read."""
    assert board_game._covered({"kind": "pawn", "side": "both", "rows": 2, "squares": "all"}, 5) == {10}
    assert board_game._covered({"kind": "man", "side": "both", "rows": 3, "squares": "dark"}, 7) == {10, 11}
    assert board_game._covered({"kind": "pawn", "side": "both", "at": [[2, 1]]}, 5) == {1}
