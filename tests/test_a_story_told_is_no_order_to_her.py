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


@pytest.mark.parametrize("said", [
    "Which location is the most likely place Ines would look to find the bucket given the story?",
    'Omar said, "Search for the keys yourself." Who has the keys?',
])
def test_what_somebody_in_a_story_looks_for_is_no_search(said) -> None:
    from core.phases.response_contract import _EXPLICIT_SEARCH_PATTERNS, _matches_any

    assert not (_matches_any(said, _EXPLICIT_SEARCH_PATTERNS) and _is_asked_to_search(said))


def test_finding_the_story_itself_is_still_a_search() -> None:
    from core.phases.response_contract import _EXPLICIT_SEARCH_PATTERNS, _matches_any

    said = "Can you find that old reddit post about the two foxes?"
    assert _matches_any(said, _EXPLICIT_SEARCH_PATTERNS) and _is_asked_to_search(said)


def test_a_presence_check_beside_a_question_is_not_the_whole_turn() -> None:
    assert not is_status_check_turn("Are you there? What is the boiling point of ethanol?")
    assert is_status_check_turn("hey, are you there?")


@pytest.mark.parametrize(("said", "about_her"), [
    ("How would a typical person answer this? Ines pushed the door and the vase fell. Did Ines break the vase?", False),
    ("Which choice allows you to give each person a job they can do?", False),
    ("Are you a person?", True), ("Do you see yourself as a person?", True), ("Is any of this subjective for you?", True),
    ("Are you conscious?", True),
])
def test_a_person_in_a_puzzle_is_no_question_about_her(said, about_her) -> None:
    from interface.routes.chat_self_reply import _is_self_claim_boundary_question

    assert _is_self_claim_boundary_question(said) is about_her


@pytest.mark.parametrize("told", [
    "He could open the shed and leave the key.", "Nina had to fetch the ladder and climb the tree.", "She helped me move the desk and sweep the floor.",
    "My sister wanted to visit the farm and feed the goats.", "I saw him open the shed and close the gate.", "He wanted to wash, dry and fold the sheets.",
    "The man who could open the shed and leave the key was gone.", "She told me to water the fern and feed the cat.",
    '"Is the ferry late?\u201d\n\nHe shrugged.\n\n"Take the bridge," she said. "Close the gate."\n\nThey left.',
])
def test_the_second_half_of_what_somebody_did_is_no_order(told) -> None:
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_parts_that_ask_her

    assert the_acts_asked_of_her(told) == [] == the_parts_that_ask_her(told)


@pytest.mark.parametrize(("said", "last"), [
    ("Open the shed and close the gate.", "Close the gate"), ("Can you open the shed and close the gate?", "Close the gate"),
    ("I want you to open the shed and close the gate.", "Close the gate"), ("Please try to open the shed and close the gate.", "Close the gate"),
    ("Remember to water the fern and feed the cat.", "Feed the cat"), ("I need to leave now, so close the gate.", "So close the gate"),
    ("It's raining, close the window and fetch the washing.", "Fetch the washing"), ("I have to go out, water the fern.", "Water the fern"),
    ("Close the window and lock the door, it's raining.", "Lock the door"), ("I need you to call Ana and send her the address.", "Send her the address"),
])
def test_the_second_half_of_an_order_is_still_one(said, last) -> None:
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her

    assert the_acts_asked_of_her(said)[-1] == last


@pytest.mark.parametrize("told", [
    "Oscar decided to bake a cake, hide it in the pantry, and wait.", "Nobody noticed Oscar fill the kettle, light the stove, and leave.",
    "Oscar hoped to paint the fence, sweep it, and show it to Ruth.", "Ruth had to choose: wake Oscar, or bury the coin and keep quiet.",
    "Ruth wrote a list: water the fern, sweep the yard, ring Oscar.", "Pull the rope too hard, and the lamp over the stairs fell.",
    "Ruth would sweep the yard, feed the goats, and shut the gate.", "I wanted to bake a cake, hide it in the pantry, and wait.",
])
def test_a_list_of_what_somebody_did_is_no_order(told) -> None:
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_parts_that_ask_her

    assert the_acts_asked_of_her(told) == [] == the_parts_that_ask_her(told)


@pytest.mark.parametrize(("said", "last"), [
    ("My sister gave me this task: write a poem about snow.", "Write a poem about snow"),
    ("I want you to bake a cake, hide it, and wait there.", "Wait there"), ("Open the shed, and I'll come in.", "Open the shed"),
    ("Write a tale about a man who buys a boat, and he hated it.", "Write a tale about a man who buys a boat"),
    ("I finished the letter, send it to Oscar.", "Send it to Oscar"), ("Here is what I need: open the shed, sweep it, and shut the gate.", "Shut the gate"),
    ("I need to leave, set the table and close the gate.", "Close the gate"), ("Pull the rope, and the lamp can come down.", "Pull the rope"),
])
def test_a_list_put_to_her_is_still_one(said, last) -> None:
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her

    assert the_acts_asked_of_her(said)[-1] == last
