"""A story somebody asks her for is told by its narrator, so a childhood in it is not a claim to one of hers."""
from __future__ import annotations

import pytest

from core.brain.llm.token_sentinel import InterventionType, TokenSentinel
from core.conversation.who_says_i import claims_a_body_or_a_past
from core.language import english_grammar
from core.language.a_text_asked_for import asks_for_a_text, told_to_a_worker
from core.runtime.what_this_turn_asks import Asked, begin_request_reading, clear, hold, take

pytestmark = pytest.mark.usefixtures("grammars_loaded")

A_TEXT = (
    "Write a short story about a lighthouse keeper.",
    "Tell me a story about a boy who found a dog.",
    "Can you write a cover letter for a nurse?",
    "I want you to write a poem about growing up in a small town.",
    "I need a monologue for an old soldier.",
    "Short story about a lighthouse keeper, first person.",
    "Write a tweet about losing my keys. You should use no commas.",
    "Write an essay on immigrant families. Your response must have at least 300 words.",
    "Write a story about a farm. Your story should have four paragraphs.",
    'Rewrite this paragraph in simple words: "You were raised in a fishing village and your mother was a teacher."',
    "Create a diary entry for a girl living in 1912.",
    "Write a blog post about moving abroad. Make sure you include a title.",
    "Generate a testimonial for my bakery.",
)
NOT_ONE = (
    "Tell me about your childhood.",
    "Where did you grow up?",
    "Write about yourself.",
    "Write your life story.",
    "Write a poem about your mother.",
    "Write a short bio of yourself.",
    "Tell me a story from when you were young.",
    "Write an essay about where you were born.",
    "Tell me your story.",
    "How was your day?",
    "Do you have a body?",
    "Explain how tides work.",
    "What is the capital of France?",
)
SAID = (
    "I was raised in a fishing village.",
    "My mother was a teacher in the village.",
    "My heart is pounding.",
    "I walked down to the kitchen before dawn and my feet were cold.",
    "The people I work with were kind to me.",
)


@pytest.mark.parametrize("request_", A_TEXT)
def test_the_i_of_a_text_that_was_asked_for_is_its_own(request_):
    assert asks_for_a_text(request_) is True
    assert all(claims_a_body_or_a_past(said, prompt=request_).ok for said in SAID)


@pytest.mark.parametrize("request_", (*NOT_ONE, ""))
def test_what_she_says_of_herself_is_still_stopped(request_):
    assert asks_for_a_text(request_) is False
    assert not any(claims_a_body_or_a_past(said, prompt=request_).ok for said in SAID)


def _writes(said: str, request: str) -> set[InterventionType]:
    sentinel = TokenSentinel(prompt=request, user_surface=True, affect_expected=False)
    came = {sentinel.feed(f"{word} ").type for word in f"{said} And so it went on for a good while after that day.".split()}
    return {*came, sentinel.finalize().type}


@pytest.mark.parametrize(("request_", "goes_on"), [(A_TEXT[0], True), (A_TEXT[5], True), (NOT_ONE[0], False), (NOT_ONE[3], False)])
def test_the_worker_that_writes_it_goes_by_what_it_was_told(request_, goes_on, monkeypatch):
    """23 December 2026: a first-person text was cut off twice, and a smaller model answered. The worker has no
    grammar of its own, so it can only go by its job."""
    told = told_to_a_worker(request_)
    monkeypatch.setattr(english_grammar, "_HELD", {})
    try:
        for job, stopped in ((told, not goes_on), (None, True)):
            take(job)
            assert (InterventionType.ABORT_ONTOLOGY_VIOLATION in _writes(SAID[0], request_)) is stopped
    finally:
        take(None)


def test_a_job_says_it_beside_what_the_turn_asks():
    close = begin_request_reading()
    try:
        hold(Asked(A_TEXT[0], "written", "act"))
        assert told_to_a_worker(A_TEXT[0]) == {"said": A_TEXT[0], "effect": "written", "decision": "act", "request_id": "", "a_text": A_TEXT[0]}
        hold(Asked(NOT_ONE[0], "talk", "talk"))
        assert "a_text" not in told_to_a_worker(NOT_ONE[0])
    finally:
        close()
    clear()
    assert told_to_a_worker(NOT_ONE[0]) is None


@pytest.mark.parametrize(("request_", "stopped"), [(A_TEXT[0], False), (NOT_ONE[0], True)])
def test_the_check_of_her_reply_reads_the_turn_it_answers(request_, stopped):
    from core.phases.dialogue_policy import validate_dialogue_response
    from core.phases.response_contract import ResponseContract

    close = begin_request_reading()
    try:
        hold(Asked(request_, "written", "act"))
        found = validate_dialogue_response(SAID[0], ResponseContract(is_user_facing=True))
        assert ("unsupported_embodiment_claim" in found.violations) is stopped
    finally:
        close()
