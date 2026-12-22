"""A list is counted by the items in it, and a repair that cannot help leaves her reply as she laid it out.

21 December, practice run: "List five rivers in South America, one per line, in alphabetical order" was answered with
five plain lines. The shape repair joined them into one line with a full stop, the count then found no list items, the
second draft met the same end, and the flattened line was what she sent.
"""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import assess_user_facing_reply, repair_instruction_shape

RIVERS = "List five rivers in South America, one per line, in alphabetical order. No other text."
FIVE = "Amazon\nOrinoco\nParaná\nRío de la Plata\nUcayali"


def _short(user: str, reply: str) -> bool:
    return "missing_requested_list_count" in assess_user_facing_reply(user, reply).reasons


@pytest.mark.parametrize("user, reply", [
    (RIVERS, FIVE),
    ("List three colours.", "Red, blue and green."),
    ("List three colours, separated by semicolons.", "Red; blue; green"),
    ("Give me a list of 3 reasons to walk.", "It clears the head. It costs nothing. It gets you there."),
    ("List 4 tools you would pack.", "Here is what I would pack:\nA knife\nA torch\nSome cord\nA map"),
])
def test_items_are_counted_however_they_are_set_out_and_kept_that_way(user, reply):
    assert not _short(user, reply)
    assert repair_instruction_shape(user, reply) == reply


@pytest.mark.parametrize("user, reply", [
    (RIVERS, "Amazon\nOrinoco\nParaná"),
    ("List three colours.", "Red and blue."),
    ("Give me three bullets about walking.", "- It clears the head.\n- It costs nothing."),
])
def test_a_list_that_is_short_is_still_short_and_is_not_flattened(user, reply):
    repaired = repair_instruction_shape(user, reply)
    assert _short(user, reply) and _short(user, repaired)
    assert repaired == reply


def test_marks_that_were_asked_for_go_on_the_lines_she_wrote():
    lines = "It clears the head\nIt costs nothing\nIt gets you there"
    assert _short("Give me three bullets about walking.", lines)
    assert repair_instruction_shape("Give me three bullets about walking.", lines) == (
        "- It clears the head\n- It costs nothing\n- It gets you there"
    )
    assert repair_instruction_shape("Give me a numbered list of 3 reasons to walk.", lines) == (
        "1. It clears the head.\n2. It costs nothing.\n3. It gets you there."
    )


def test_too_few_sentences_for_the_paragraphs_asked_for_keep_their_layout():
    reply = "Rain at noon\nSun by four"
    assert repair_instruction_shape("Write three paragraphs about the weather.", reply) == reply
