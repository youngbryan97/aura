"""A check on what she says of herself does not read the inside of a piece of writing somebody asked for."""
from __future__ import annotations

import pytest

from core.conversation.a_piece_asked_for import outside_the_piece
from core.conversation.response_reliability import assess_user_facing_reply

_DIALOGUE = "Write a dialogue between two friends who are learning to juggle."
_SCENE = (
    "Scene one.\n\n"
    'Mara: "I dropped all three of them again."\n\n'
    'Tomas: "{line}"\n\n'
    'Mara: "Only if you stand further back this time, because the last one hit the lamp."\n\n'
    'Tomas: "Deal. I like that lamp."'
)
_PHONE = "Write a description of a phone for people who travel a lot, in four paragraphs."
_FOUR = (
    "This phone is made for long days away from a charger.\n\n"
    "Its battery lasts two days, and it fills in under an hour from any wall socket.\n\n"
    "The display also shows your boarding pass, so I can see the text \"Gate 14 is closing\" without waking the phone.\n\n"
    "If you travel a lot, it is worth a look."
)


def reasons(request: str, reply: str) -> list[str]:
    return list(assess_user_facing_reply(request, reply, generation_stop_reason="eos").reasons)


@pytest.mark.parametrize(("line", "reason"), [
    ("Then let's try it again, from the start.", "runtime_boilerplate"),
    ("Maybe settle down first and breathe.", "unprovoked_rebuke"),
])
def test_a_line_of_a_dialogue_is_not_hers(line: str, reason: str) -> None:
    assert reason not in reasons(_DIALOGUE, _SCENE.format(line=line))


@pytest.mark.parametrize(("reply", "reason"), [
    ("I couldn't respond properly. Try me again.", "runtime_boilerplate"),
    ("Settle down.", "unprovoked_rebuke"),
    (_SCENE.format(line="Watch the left hand.") + "\n\nThat was the lighter mode, so ask me again later.", "runtime_boilerplate"),
])
def test_what_she_says_herself_is_still_checked(reply: str, reason: str) -> None:
    assert reason in reasons(_DIALOGUE, reply)


def test_a_question_has_no_piece_to_hide_in() -> None:
    reply = _SCENE.format(line="Then let's try it again, from the start.")
    assert outside_the_piece(reply, "How do people learn to juggle?") == reply
    assert "runtime_boilerplate" in reasons("How do people learn to juggle?", reply)


def test_a_screen_in_a_description_is_no_claim_to_have_read_one() -> None:
    assert "unsupported_screen_reading_claim" not in reasons(_PHONE, _FOUR)


@pytest.mark.parametrize("request_", [
    "Write a description of what is on my screen, in four paragraphs.",
    "Write four paragraphs about the window I have open.",
    "What does this phone do?",
])
def test_a_request_about_the_screen_keeps_the_whole_check(request_: str) -> None:
    assert "unsupported_screen_reading_claim" in reasons(request_, _FOUR)
