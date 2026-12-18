"""Where the game stops letting her move and her own rules cannot say why, the window's words say how it ended, read by
what she has learned of them (core/skills/screen_pursuit_what_a_window_says_at_an_end.py).

LIVE 21 November 2026 she said "The game won't let me move any more, so it's over" four times against Stockfish, with
En Croissant reading "0-1 Black wins" beside the board, and her account of one such game called it "a quiet, even
little battle that ended over before anyone broke through". She had lost. Her model read the window after that, and on
30 November 2026 it stopped being asked: which words say what is learned from games whose ending her rules settled.
"""
from __future__ import annotations

import asyncio

import pytest

import core.skills.screen_pursuit_a_way_on as way_on
import core.skills.screen_pursuit_board_of_pieces as board_of_pieces

#: The window as it read at the start of a game, and after one she lost as the side that moved first.
BEFORE = "Aura vs. Stockfish / WHITE / Aura / BLACK / Stockfish / Resign"
AFTER_THE_GAME = ["Aura vs. Stockfish", "WHITE", "Aura", "BLACK", "Stockfish", "0-1", "Black wins", "New Game",
                  "Analyze"]


@pytest.fixture
def window(monkeypatch):
    shown = list(AFTER_THE_GAME)

    async def read(_app):
        return {"ok": True, "layout": [{"text": text, "center_x": 0.5, "center_y": 0.1 * i}
                                       for i, text in enumerate(shown)]}

    async def no_model(*_args, **_kwargs):
        raise AssertionError("her model is not asked who won")

    monkeypatch.setattr(way_on, "_its_own_pixels_read", read)
    monkeypatch.setattr("core.cognition.what_things_are.asked_patiently", no_model)
    return shown


def _read(by_rules: str = "", first_is_hers: bool = True, before: str = BEFORE,
          as_it_went: tuple[str, ...] = ()) -> tuple[str, str]:
    return asyncio.run(board_of_pieces.what_the_window_says_of_the_end(
        "en-croissant", before=before, as_it_went=as_it_went, by_rules=by_rules, first_is_hers=first_is_hers))


def test_words_never_seen_at_a_settled_ending_say_nothing_and_her_model_is_not_asked(window) -> None:
    assert _read() == ("", "")


def _settled_twice_each_way(window) -> None:
    """Endings her rules settled, as she would meet them: twice she lost moving first, twice she won moving first."""
    for _ in range(2):
        window[:] = AFTER_THE_GAME
        _read(by_rules="won:1", first_is_hers=True)
    for _ in range(2):
        window[:] = ["Aura vs. Stockfish", "WHITE", "Aura", "BLACK", "Stockfish", "1-0", "White wins", "New Game",
                     "Analyze"]
        _read(by_rules="won:0", first_is_hers=True)
    window[:] = AFTER_THE_GAME


def test_what_the_window_showed_at_endings_her_rules_settled_says_how_one_ended_where_they_cannot(window) -> None:
    # What a reading keeps is kept as it goes on: the next reading has it.
    _settled_twice_each_way(window)
    # A game given up or out of time: her rules say nothing, the window's words do, and not by its buttons.
    result, words = _read()
    assert result == "lost" and words in ("0-1", "Black wins")
    # The same words, where she moved second: the side that moved second won, and that was her.
    assert _read(first_is_hers=False)[0] == "won"


def test_what_the_window_showed_while_the_game_went_on_says_nothing_of_its_end(window) -> None:
    """LIVE 12 December 2026 a castling in the window's list of moves was read as a score with nobody ahead."""
    for _ in range(2):
        _read(by_rules="won:1", first_is_hers=True)
    window[:] = ["Aura vs. Stockfish", "WHITE", "Aura", "BLACK", "Stockfish", "12.", "0-0", "e5"]
    assert _read() == ("drawn", "0-0"), "what it is that has to be told apart from an ending"
    assert _read(as_it_went=("12.", "0-0")) == ("", "")
    # The end of that game, when it comes, is read as it would have been without the castling.
    window += ["0-1", "Black wins"]
    result, words = _read(as_it_went=("12.", "0-0"))
    assert result == "lost" and words in ("0-1", "Black wins")


def test_endings_of_one_kind_alone_leave_words_that_name_no_side_unread(window) -> None:
    _read(by_rules="won:1", first_is_hers=True)
    _read(by_rules="won:1", first_is_hers=True)
    # A button that came up at every ending she has seen says nothing of this one.
    window[:] = ["Aura vs. Stockfish", "New Game", "Analyze"]
    assert _read() == ("", "")
    # What the window says of a side it named is read. LIVE 7 December 2026 every ending her rules had settled was a
    # loss, and "0-1" and "Black wins" went unread after another.
    window[:] = AFTER_THE_GAME
    assert _read() == ("lost", "Black wins")


def test_words_seen_at_endings_of_both_kinds_say_neither(window) -> None:
    _settled_twice_each_way(window)
    # "New Game" and "Analyze" come up at every ending: they say nothing of this one.
    window[:] = ["Aura vs. Stockfish", "New Game", "Analyze"]
    assert _read() == ("", "")


def test_words_shown_before_the_game_ended_cannot_say_how_it_ended(window) -> None:
    _settled_twice_each_way(window)
    assert _read(before=BEFORE + " / 0-1 / Black wins / New Game / Analyze") == ("", "")



def test_a_button_seen_at_some_endings_of_one_kind_says_nothing_where_the_others_were_too_few_to_show_it(window) -> None:
    """LIVE 14 December 2026 a draw against Stockfish read "1/2-1/2" beside "+ New Game", a button read at 4 of her 11
    losses and at none of her 2 draws. Read as a loss, it disagreed with the draw, and she waited on a finished game."""
    lost = [*AFTER_THE_GAME[:5], "0-1", "Black wins"]
    for game in range(11):
        window[:] = [*lost, "+ New Game"] if game < 4 else [*lost, "+ New Gam"]
        _read(by_rules="won:1", first_is_hers=True)
    for _ in range(2):
        window[:] = [*AFTER_THE_GAME[:5], "1/2-1/2", "+ New Gam"]
        _read(by_rules="drawn", first_is_hers=True)
    window[:] = [*AFTER_THE_GAME[:5], "1/2-1/2", "+ New Game"]
    assert _read()[0] == "drawn"
    # What was seen at every loss and never at a draw still says a loss.
    window[:] = [*lost, "+ New Game"]
    result, words = _read()
    assert result == "lost" and words in ("0-1", "Black wins")


def test_a_button_missing_from_two_draws_by_luck_does_not_say_a_loss(window) -> None:
    """LIVE 17 December 2026 a draw against Stockfish read "1/2-1/2" beside "+ New Game", a button read at 10 of her 18
    losses and neither of her 2 draws. Missing from both is luck one time in five, and the draw went unread."""
    lost = [*AFTER_THE_GAME[:5], "0-1", "Black wins"]
    for game in range(18):
        window[:] = [*lost, "+ New Game"] if game < 10 else [*lost, "+ New Gam"]
        _read(by_rules="won:1", first_is_hers=True)
    for _ in range(2):
        window[:] = [*AFTER_THE_GAME[:5], "1/2-1/2", "+ New Gam"]
        _read(by_rules="drawn", first_is_hers=True)
    window[:] = [*AFTER_THE_GAME[:5], "1/2-1/2", "+ New Game"]
    assert _read() == ("drawn", "1/2-1/2")
    # Read alone, the button says nothing.
    window[:] = [*AFTER_THE_GAME[:5], "+ New Game"]
    assert _read() == ("", "")
