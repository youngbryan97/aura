"""What a message tells is not what it asks. Found 23 December 2026 by putting public puzzles through her readers of a request: a
story's "he read that ..." was an order to search, "dancing with Melissa" was "are you with me", and 0.5 was a file."""
from __future__ import annotations

import time

import pytest

from core.conversation.asks_about_the_world import wants_outside_evidence
from core.conversation.filesystem_check import requested_file_read
from core.conversation.response_reliability import is_status_check_turn
from core.phases.response_contract import _is_asked_to_search


@pytest.fixture(scope="module", autouse=True)
def grammar():
    from core.language.english_grammar import parse

    until = time.monotonic() + 90
    while parse("She will go.") is None:
        if time.monotonic() > until:
            pytest.skip("her grammar did not load")
        time.sleep(0.5)


@pytest.mark.parametrize("told", [
    "Rosa has a garden. She also read that the spray can harm young plants. Did Rosa cause the plants to dry out?",
    "He met with the accountant to find out if they could help. Who needed help?",
    "My brother googled my name yesterday. How do I get a page taken down?",
])
def test_looking_told_of_somebody_else_is_no_order(told) -> None:
    assert not _is_asked_to_search(told)


@pytest.mark.parametrize("asked", [
    "Can you look up the Antikythera mechanism?", "What's the population of Leeds? Look it up.", "if you don't know, look it up",
    "I want you to search the web for flights to Oslo.", "read the docs for asyncio and explain gather", "maybe do a web search first?",
])
def test_being_asked_to_look_still_counts(asked) -> None:
    assert _is_asked_to_search(asked)


@pytest.mark.parametrize(("said", "outside"), [
    ("How would a typical person answer this? Ines and Omar work for the same company. Ines is ill. Did Ines stop the order?", False),
    ("My power source died. What should I check first?", False),
    ("The current through the wire is 3 A. What is the charge after 5 s?", False),
    ("What can you tell me about the company Hugging Face?", True),
    ("Tell me about Cerebras. Who is the ceo?", True),
    ("Who runs Cerebras? Cite your sources.", True),
    ("What's the latest on the Artemis launch?", True),
])
def test_the_world_is_asked_about_in_what_is_asked(said, outside) -> None:
    assert wants_outside_evidence(said, learn=False) is outside


def test_a_name_that_begins_with_me_is_not_a_presence_check() -> None:
    assert not is_status_check_turn("At the start, Ann is dancing with Melissa, and Bob is dancing with Mel. Who is Ann with?")
    assert is_status_check_turn("still with me?")


def test_a_number_is_no_missing_file() -> None:
    assert requested_file_read("The path is 0.5 miles long and 38.00 m wide. Open the gate. What is its area?") is None
    named = requested_file_read("open the file plan_for_june.csv and tell me the total")
    assert named is not None and not named.exists
