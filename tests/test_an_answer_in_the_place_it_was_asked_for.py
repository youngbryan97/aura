"""A reply that gives its answer in the place the request named has answered, however short it is.

24 December 2026, over 135 practice puzzles that say how to give the answer: "The answer is: (D)" to a question about a date was
refused for holding no number, "The answer is: Yes" was sent back as leaving parts of the puzzle unanswered, and
"The answer is: ]" was taken for a reply cut short. Her model thinks first, so a line like that can be the whole of what is said.
The examples are written for the tests.
"""
from __future__ import annotations

import pytest

pytest.importorskip("spacy")

from core.conversation.a_yes_or_a_no import gives_the_answer_asked_for
from core.conversation.response_reliability import assess_user_facing_reply, numeric_answer_missing
from core.conversation.response_surface_checks import _has_truncated_tail
from core.language.options_offered import names_an_option
from core.language.the_place_for_the_answer import what_stands_in_its_place

pytestmark = pytest.mark.usefixtures("grammars_loaded")

HOW = '\n\nThink step by step, and give the final answer with the prefix "The answer is:" and nothing after it.'
DATE = "The kiln was lit on 3 March 2019, and that was 10 days ago. What is the date today in MM/DD/YYYY?\nOptions:\n(A) 03/13/2019\n(B) 02/21/2019" + HOW
SWAPS = ("Ines, Tomas and Wen each hold a cup: Ines the blue one, Tomas the red one and Wen the green one. First, Ines and Wen swap cups. "
         "Then, Tomas and Ines swap cups. At the end, Tomas has the\nOptions:\n(A) blue one\n(B) red one\n(C) green one" + HOW)
CAUSE = ("How would most people answer the question about what caused what?\nRosa left the gate open and Emil left the feed out. A fox needs "
         "both to come in, and it came. Did Rosa leaving the gate open cause the fox to come in?\nOptions:\n- Yes\n- No" + HOW)
SUM = 'What is 17 minus 8, times 3? Finish with "The answer is:" and the number.'


@pytest.mark.parametrize(("asked", "reply"), [
    (DATE, "The answer is: (A)"),
    (DATE, "I counted ten days on from the third.\n\nThe answer is: **A**"),
    (SWAPS, "The answer is: (C)"),
    (CAUSE, "The answer is: Yes"),
])
def test_an_answer_in_its_place_is_an_answer(asked, reply):
    assert gives_the_answer_asked_for(asked, reply)
    assert not numeric_answer_missing(asked, reply)
    judged = assess_user_facing_reply(asked, reply, generation_stop_reason="eos")
    assert not {"numeric_answer_missing", "unanswered_question_part", "truncated_tail"} & set(judged.reasons), judged.reasons


@pytest.mark.parametrize(("asked", "reply"), [
    (DATE, "The answer is: (E)"),                      # no such option
    (DATE, "I would have to look at a calendar."),
    (DATE, "The answer is: a good question."),
    (SWAPS, "Tomas and Ines swap cups."),
    (CAUSE, "The answer is: Rosa"),
    (SUM, "The answer is: quite a lot"),
])
def test_what_is_no_answer_there_is_still_none(asked, reply):
    assert not gives_the_answer_asked_for(asked, reply)


def test_a_sum_still_needs_its_number():
    assert numeric_answer_missing(SUM, "The answer is: quite a lot")
    assert not numeric_answer_missing(SUM, "The answer is: 27")


@pytest.mark.parametrize(("request_", "reply", "stands"), [
    (DATE, "The answer is: (A).", "(A)"),
    ("Add 2 and 3. Put your final answer within \\boxed{}.", "It comes to \\boxed{\\frac{10}{2}} in all.", "\\frac{10}{2}"),
    ("Add 2 and 3. Put your final answer within \\boxed{}.", "It comes to \\boxed{\\frac{10}{2", ""),
    ("What is the capital of Peru?", "The answer is: Lima", ""),   # the request names no place
    (DATE, "", ""),
])
def test_what_stands_in_the_place(request_, reply, stands):
    assert what_stands_in_its_place(request_, reply) == stands


def test_an_option_is_named_by_its_label_or_its_words():
    assert names_an_option(DATE, "b)") and names_an_option(CAUSE, "no")
    assert not names_an_option(DATE, "C") and not names_an_option(CAUSE, "maybe") and not names_an_option("- Yes", "yes")


def test_two_questions_can_have_the_same_answer(monkeypatch):
    from interface.routes import chat, chat_reply_assessment

    first = "Did the ferry to Mull leave before noon? Answer yes or no."
    second = "Is oak a harder wood than balsa? Answer yes or no."
    said = "Yes."
    with chat._conversation_quality_lock:
        pairs = chat._conversation_quality_state_locked().recent_response_pairs
        kept = list(pairs)
        pairs.append((chat_reply_assessment._response_fingerprint(first), chat_reply_assessment._normalize_response_body(said)))
    try:
        assert not chat_reply_assessment._is_same_answer_different_prompt(second, said)
        assert chat_reply_assessment._is_same_answer_different_prompt("What do you make of the new kiln?", said)
        monkeypatch.setattr(chat, "_is_stale_repeated_response", lambda _text: True)
        assert chat_reply_assessment._is_actionably_stale_response(second, said)    # a run of them is still doubted
    finally:
        with chat._conversation_quality_lock:
            pairs.clear()
            pairs.extend(kept)


def test_a_bracket_can_be_the_answer():
    closed = "The first two are closed already, and the square one is still open.\n\nThe answer is: ]"
    assert not _has_truncated_tail(closed, generation_stop_reason="eos")
    assert _has_truncated_tail("The first two are closed already, and the last one is the", generation_stop_reason="eos")
