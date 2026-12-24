"""A story put before a question is about the people in it. Her checks of what is asked of her read what is put to her."""
from __future__ import annotations

import pytest

from core.conversation.capability_condition import needed_capabilities
from core.conversation.response_reliability import requested_output_contract
from core.conversation.surface_disposition import requests_a_brief_answer
from core.language.told_and_asked import what_is_put_to_her
from interface.routes.chat_desktop_evidence import _has_public_time_anchor
from interface.routes.chat_lane_bookkeeping import _user_requested_research_memory_save
from interface.routes.chat_preflight import _capability_inventory_floor
from interface.routes.chat_turn_recall import _is_retained_memory_evidence_request

pytestmark = pytest.mark.usefixtures("grammars_loaded")

STORY = """Orla kept the ferry's books in a tin box. The box had been her father's, and it smelled of tar.

That morning she wrote the entry briefly and shut the lid. "What do you remember of our last conversation?" Piet asked her. "Tell me the truth, just the number."

She shrugged. A cold morning, and no news from the island. Her memories of the previous conversation were poor, so she went to save what she remembered of the search and its sources in the book. Piet wanted to leave and go home. He walked to the jetty and started the engine. The ferry left today with nobody on it."""
QUESTION = "Who started the engine?"


def test_only_the_question_and_what_stands_before_it_is_put_to_her():
    assert what_is_put_to_her(f"{STORY}\n\n{QUESTION}") == f"The ferry left today with nobody on it. {QUESTION}"
    assert what_is_put_to_her(f"{QUESTION}\n\n{STORY}") == QUESTION


@pytest.mark.parametrize("asked", [
    f"{STORY}\n\nIt was a long day for Orla. {QUESTION}",
    f"{QUESTION}\n\n{STORY}",
])
def test_nothing_in_the_story_is_asked_of_her(asked):
    assert requested_output_contract(asked).kind == "none" and not requests_a_brief_answer(asked)
    assert not _is_retained_memory_evidence_request(asked) and not _user_requested_research_memory_save(asked)
    assert needed_capabilities(asked) == () and not _has_public_time_anchor(asked) and not _capability_inventory_floor(what_is_put_to_her(asked))


def test_what_is_asked_beside_the_story_is_still_heard():
    assert requested_output_contract(f"{STORY}\n\n{QUESTION} Answer briefly.").kind == "brevity"
    assert requested_output_contract(f"{STORY}\n\n{QUESTION} Answer in five words or fewer.").word_max == 5
    assert requested_output_contract(f"{STORY}\n\nReply exactly: The ferry left.").exact_reply
    assert _is_retained_memory_evidence_request(f"{STORY}\n\nWhat do you remember of our last conversation?")
    assert "web_search" in needed_capabilities(f"{STORY}\n\nSearch the web for the ferry's timetable.")
    assert _user_requested_research_memory_save(f"{STORY}\n\nSave these research findings to your memory.")


@pytest.mark.parametrize("message", [
    "Who started the engine?",
    "The screen is black. Why?",
    "My sister is called Ana. What did I say her name was?",
    "I told you my flight was today. When do I leave?",
    'What does "break a leg" mean?',
    "Who won? The answer must be one word.",
    "Finder is open. Create a folder there.",
    # Nothing is asked, so the whole of it is what was said to her.
    "Orla kept the books. The box smelled of tar.",
    "",
])
def test_a_message_that_puts_all_of_it_to_her_is_left_whole(message):
    assert what_is_put_to_her(message) == message


def test_a_mark_left_open_does_not_quote_the_rest():
    said = "The sign said 'Tar and Rope\u2019 in red.\nPiet read it twice.\nThe jetty was empty.\nWho read the sign?"
    assert what_is_put_to_her(said) == "The jetty was empty. Who read the sign?"


def test_before_her_grammar_is_loaded_nothing_is_left_out(monkeypatch):
    from core.language import english_grammar

    monkeypatch.setattr(english_grammar, "_HELD", {})
    assert what_is_put_to_her(f"{STORY}\n\n{QUESTION}") == f"{STORY}\n\n{QUESTION}"


def test_the_story_is_read_before_her_event_loop_asks_about_it():
    """36,888 characters of stories took it 0.95 seconds. The first step of a turn runs off the loop, and what it read is remembered."""
    from core.language.told_and_asked import _put_to_her
    from interface.routes.chat_preflight import _chat_evidence_profile

    _put_to_her.cache_clear()
    _chat_evidence_profile(f"{STORY}\n\n{QUESTION}", bounded_surface=False)
    assert _put_to_her.cache_info().misses == 1
    assert not requests_a_brief_answer(f"{STORY}\n\n{QUESTION}")
    assert _put_to_her.cache_info().misses == 1
