"""What she says unasked ends where a call she wrote out begins, and starts after her private channel ends
(core/brain/her_unprompted_turn.what_she_finished).

LIVE 30 November to 3 December 2026: her remarks on work she was asked for reached the chat and her kept conversation
with "<tool_call> <function=read_file> <path> .../hedgehog-hill/index." in them, cut off where her allowance ran out:
a call written as words, which nothing ran. On 3 December one began with her reasoning and a "</think>" in the middle
of it.
"""
from __future__ import annotations

from pathlib import Path
import pytest

from core.brain.her_unprompted_turn import what_she_finished

#: A person's own folder, wherever this runs: what they name is in it.
HOME = str(Path.home())

pytestmark = pytest.mark.unit


def test_a_remark_ends_where_a_call_she_wrote_out_begins() -> None:
    said = ("I'll read the current source to see what's there and fix the two failing pieces.\n\n"
            f"<tool_call>\n<function=read_file>\n<path>\n{HOME}/apps/hill/index.")
    assert what_she_finished(said) == "I'll read the current source to see what's there and fix the two failing pieces."


def test_a_remark_that_is_only_a_call_says_nothing() -> None:
    assert what_she_finished(f"<tool_call>\n<function=read_file>\n<parameter=path>\n{HOME}/a.") == ""
    assert what_she_finished("<function=web_search>\n<parameter=query>\nsquirrel gravity") == ""


def test_what_came_before_her_private_channel_ended_is_not_said() -> None:
    said = "We have only one tool here, so maybe ask again.\n</think>\n\nThe squirrel sinks through the planks. I fixed it."
    assert what_she_finished(said) == "The squirrel sinks through the planks. I fixed it."


def test_a_remark_with_neither_is_said_as_it_was() -> None:
    said = "The squirrel sinks below the planks between frames. Clamping it to the surface fixes that."
    assert what_she_finished(said) == said
