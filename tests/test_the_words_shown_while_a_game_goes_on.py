"""What a game's window shows while the game goes on is no word of its end
(core/skills/the_words_shown_while_a_game_goes_on.py)."""
from __future__ import annotations

import pytest

from core.skills.the_words_shown_while_a_game_goes_on import KEPT_AT_MOST, READ_AGAIN_AFTER, TheWordsShownWhileItGoesOn

pytestmark = pytest.mark.unit


def test_what_was_read_is_no_ending_only_once_the_game_has_gone_on_after_it() -> None:
    words = TheWordsShownWhileItGoesOn()
    assert words.before_she_left() is None
    words.read(["12.", "0-0", "", "12."], began=0.0, ended=0.5)
    assert words.as_it_went == [], "it may have been the end: nothing has happened since"
    assert words.before_she_left() == ["12.", "0-0"]
    words.went_on()
    words.read(["0-0", "0-1"], began=60.0, ended=60.5)
    assert words.as_it_went == ["12.", "0-0"] and words.last_read == ["0-0", "0-1"]
    words.went_on()
    assert words.as_it_went == ["12.", "0-0", "0-1"] and words.last_read == []


def test_reading_takes_a_small_share_of_the_time_however_slow_it_is() -> None:
    words = TheWordsShownWhileItGoesOn()
    now = spent = 0.0
    for turn in range(400):
        takes = 2.0 if turn > 200 else 0.2
        if now >= words.again_at:
            words.read(["a move"], began=now, ended=now + takes)
            spent += takes
        now += 3.0
    assert 0 < spent / now < 1.2 / READ_AGAIN_AFTER


def test_what_is_kept_is_bounded_and_comes_back() -> None:
    words = TheWordsShownWhileItGoesOn()
    for turn in range(KEPT_AT_MOST + 10):
        words.read([str(turn)], began=0.0, ended=0.0)
        words.went_on()
    assert len(words.as_it_went) == KEPT_AT_MOST and words.as_it_went[-1] == str(KEPT_AT_MOST + 9)
    back = TheWordsShownWhileItGoesOn.from_memory(words.as_memory())
    assert back.as_it_went == words.as_it_went and back.last_read == []
    # A game kept before any of this was has none, and nothing then tells its words from its ending's.
    assert TheWordsShownWhileItGoesOn.from_memory(None).before_she_left() is None
