"""A story put before a question is about the people in it. Her checks of what is asked of her read what is put to her."""
from __future__ import annotations

import pytest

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
    assert not _has_public_time_anchor(asked) and not _capability_inventory_floor(what_is_put_to_her(asked))


def test_what_is_asked_beside_the_story_is_still_heard():
    assert requested_output_contract(f"{STORY}\n\n{QUESTION} Answer briefly.").kind == "brevity"
    assert requested_output_contract(f"{STORY}\n\n{QUESTION} Answer in five words or fewer.").word_max == 5
    assert requested_output_contract(f"{STORY}\n\nReply exactly: The ferry left.").exact_reply
    assert _is_retained_memory_evidence_request(f"{STORY}\n\nWhat do you remember of our last conversation?")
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


HER_OWN = """I carried the ferry's books home in a tin box. The box had been my father's, and it smelled of tar.

That morning I wrote the entry and shut the lid. There was no news from the island. I thought about the latest paper on the desk, and I asked Piet for his
notes on our last conversation. He shrugged. My brother ran the engine. I could hear it from the quay. We waited for an hour."""


def test_a_story_told_by_somebody_in_it_is_a_story():
    asked = f"{HER_OWN} The gulls came back.\n\nWho ran the engine?"
    assert what_is_put_to_her(asked) == "The gulls came back. Who ran the engine?"
    assert not _is_retained_memory_evidence_request(asked)


@pytest.mark.parametrize("message", [
    "I was hoping for a short answer. The last one ran on. Who won?",
    "I wanted a brief reply. It was far too long. Can we try once more?",
    "I asked about the news yesterday. The answer came late. What did I ask?",
    "My last question was about bread. It was a long day. What did I say?",
    "I was wondering what tools are there. The list was long. Which one is best?",
    "I need the latest news. My sister lives in Rome. What happened there?",
    "I am on a MacBook. It has little room left. What takes up space?",
    "I told you about my dog. We talked for an hour. What is he called?",
    "We talked about bread. It was late. What did we decide?",
    "I was looking for the news. The page was empty. Where is it?",
    "I like short answers. It was a long day. What is an anvil?",
    "I could use the latest figures. The old ones are from May. What are they?",
])
def test_what_somebody_says_of_themself_may_be_meant_for_her(message):
    assert what_is_put_to_her(message).startswith(message.partition(". ")[0])


AS_IT_HAPPENS = """The ferry leaves at six. I carry the tin box down to the quay, and the latest paper blows out of my hand. Piet runs after it.
I open the box on the bench. The entry is gone, and the gulls scream."""


def test_a_story_told_as_it_happens_is_a_story():
    asked = f"{AS_IT_HAPPENS} The engine starts.\n\nWho runs after the paper?"
    assert what_is_put_to_her(asked) == "The engine starts. Who runs after the paper?"


@pytest.mark.parametrize("message", [
    "The shop is shut. I need the latest prices. It opens late. What does bread cost?",
    "The shop is shut. I want a short answer. It opens late. When does it open?",
    "The shop is shut. I am looking for the news. It opens late. Where is it?",
    "The shop is shut. I have opened the file. It opens late. What is in it?",
    "The shop is shut. I think the search is broken. It opens late. Is it?",
    "The shop is shut. My question is about the news. It opens late. What happened?",
    "The shop is shut. What matters is that I need the news. It opens late. What happened?",
])
def test_what_somebody_wants_now_is_put_to_her_wherever_it_stands(message):
    said = message.split(". ")[1]
    assert said in what_is_put_to_her(message)


@pytest.mark.parametrize("message, about_her", [
    ("I packed three lamps and a kettle. My aunt, feeling better by then, gave me two more lamps. How many lamps do I have?", False),
    ("My brother asked me, are you okay, and I dropped four of the nine plates. How many plates are left?", False),
    ("Are you okay though?", True),
    ("You okay", True),
    ("I got the job. How are you feeling after that?", True),
    ("How are you feeling, and how many lamps are left?", True),
])
def test_a_question_is_about_her_condition_only_where_that_is_what_it_asks(message, about_her):
    from core.conversation.response_reliability import is_self_condition_turn

    assert is_self_condition_turn(message) is about_her


async def test_her_answer_is_not_replaced_by_how_she_feels(monkeypatch):
    """At the desktop only her own words are served, so a text of the runtime's put in their place sends nothing at all."""
    from interface.routes import chat_reply_repair

    monkeypatch.setattr(chat_reply_repair, "_build_grounded_self_condition_reply", lambda _message: "I feel settled.")
    left = await chat_reply_repair._repair_final_degraded_reply_assessment_reasons(
        None, None, True, [], "There are five lamps.", "", "Are you okay?")
    assert left is chat_reply_repair._FALL_THROUGH or "settled" not in str(left[0])
