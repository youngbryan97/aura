"""Prose validators must not judge the inside of a code fence.

Three detectors, each written for a real prose defect, were rejecting correct
code answers. Live 2026-08-18 a request for a function plus an explanation
took 112 seconds and returned "I couldn't get to an answer I'd stand behind on
that one".

  * consonant runs mean corrupted language — but a base64 blob or a hex digest
    is a legitimate run of consonants, and inside a fence there is no language
    to corrupt;
  * CJK characters in a reply mean the model drifted into another script —
    unless the question was ABOUT that script. The exemption looked for CJK in
    the user's message, so "write a function to detect chinese characters",
    which carries none, never qualified, and the sample string the answer had
    to show was read as the drift.
"""

from __future__ import annotations

import pytest

from core.conversation.response_reliability import _has_unexpected_cjk_intrusion
from core.synthesis import _locally_corrupted_language


@pytest.mark.parametrize(
    "reply",
    [
        "Use:\n\n```python\nKEY = 'bXlzdHJpbmdzdHJpbmc='\n```\n",
        "```python\nDIGEST = 'a3f9bcdd8e7f4b2c9d'\n```",
        "```python\ndef rev(s):\n    return s[::-1]\n```",
    ],
)
def test_code_is_not_read_as_corrupted_language(reply: str) -> None:
    assert not _locally_corrupted_language(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "The answerrrrr is bcdfghjklmnp.",
        # Corruption in the prose still counts when code is present.
        "The answerrrrr is here:\n\n```python\nx = 1\n```",
    ],
)
def test_corrupted_prose_is_still_caught(reply: str) -> None:
    assert _locally_corrupted_language(reply)


def test_a_sample_string_answers_a_question_about_that_script() -> None:
    assert not _has_unexpected_cjk_intrusion(
        "write a python function to detect chinese characters",
        "Here:\n\n```python\nSAMPLE = '你好世界'\n```\n\nThat matches CJK.",
    )


def test_naming_the_script_in_english_counts_as_asking() -> None:
    assert not _has_unexpected_cjk_intrusion(
        "how do I say hello in chinese?", "You say 你好."
    )


def test_a_code_sample_alone_is_not_drift() -> None:
    assert not _has_unexpected_cjk_intrusion(
        "write a function to reverse a string", "Here:\n\n```python\nx = '你好'\n```\n"
    )


def test_real_script_drift_in_prose_is_still_caught() -> None:
    assert _has_unexpected_cjk_intrusion(
        "write a function to reverse a string",
        "The function reverses it 你好世界 completely.",
    )


# 23 December 2026: a finished answer that gave a person's name in Japanese as well was thrown away whole, and the chat route
# took the characters out of any other that got that far. The strays are from kept replies of closed work.
@pytest.mark.parametrize(("asked", "reply"), [
    ("Who led the party in 1898?", "It was **Sato Kenji** (佐藤健二), who led it for a year."),
    ("What is a hutong?", "A hutong (胡同) is a narrow lane in Beijing."),
    ("What is the Tao?", "The Tao (道, *dào*) means the way."),
    ("Who voiced him?", "He was voiced by Sato Kenji （佐藤健二） in the original."),
    ("What is the kanji for tree?", "The kanji for tree is 木 (ki)."),
    ("Translate hello into ten languages.", "French: bonjour. Spanish: hola. Chinese: 你好. Italian: ciao."),
])
def test_a_name_in_its_own_script_reaches_the_person(asked: str, reply: str) -> None:
    from interface.routes.chat_reply_assessment import _strip_unexpected_cjk_artifacts

    assert not _has_unexpected_cjk_intrusion(asked, reply)
    assert _strip_unexpected_cjk_artifacts(asked, reply) == reply


@pytest.mark.parametrize("reply", [
    "the answer是 (B)", "The answer 是 (B), as shown.", "The euro went from $1.36 to $一.40, which is a move up.",
    'F has "heart rate" again and G has "血 volume" in it.', "The proof is complete (因为 it halts).", "It is (很 good) and it works.",
    "It was Sato Kenji (佐藤健二), and the answer是 yes.",
])
def test_a_word_that_slipped_into_the_sentence_is_still_caught(reply: str) -> None:
    assert _has_unexpected_cjk_intrusion("Compare the two programming languages and say which one is right.", reply)
