"""What somebody wants written is for her reply unless they name a place, and a reply that is only laid out again is still hers.

23 December 2026, in practice for a public test of keeping to instructions. "At the end of your response, add a postscript"
was heard as a file to write, so she asked "Which file or folder is it done to?" and answered nothing. An answer in three
points was laid out again with no word added, recorded as the runtime's text, and withheld. Every example here is invented.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, ClassVar, Literal

import pytest
from pydantic import BaseModel

from core.cognition.reading_a_request import parts_of
from core.conversation.response_request_coverage import _instruction_coverage_reasons
from core.dialogue import shared_history
from core.language import english_grammar
from core.language.how_a_reply_is_to_be_written import is_writing_for_the_reply
from core.language.words_a_reply_is_to_hold import (
    how_often_words_are_to_be_said,
    words_a_reply_is_to_hold,
)
from core.runtime.argument_types import ArgumentType
from core.runtime.what_is_wanted import Wanted
from interface.routes import chat_reply_repair
from tests.test_reading_a_request import pointing

pytestmark = pytest.mark.skipif(english_grammar.parse("Read this.") is None, reason="her parser is not installed here")


class Press(BaseModel):
    """A tool that puts words in a file."""

    wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants words put in a file.", ("book", "line"))}
    asked_for: ClassVar[dict[str, str]] = {"book": "Which file or folder is it done to?", "line": "What is to be written?"}

    does: Literal["put"] = "put"
    book: Annotated[str, ArgumentType.FILESYSTEM_PATH]
    line: str


PUT = Press.wanted[""].sentence


@pytest.mark.parametrize("clause", [
    "Add a postscript at the end of your response.",
    "At the end of your answer, please add a note starting with P.S.",
    "Add a title at the top.",
    "a postscript starting with P.S.",
    "Write a poem about rain in French.",
])
def test_new_writing_with_no_place_named_goes_in_her_reply(clause):
    assert is_writing_for_the_reply(clause)


@pytest.mark.parametrize("clause", [
    "Write hello to a file.", "Append a line to my notes.", "Add a note to the shared document.", "Delete the note.", "Read a letter.",
    "Save a summary to the folder.", "Create a file.", "Add a line in my journal.", "Send a message to Sam.", "Append hello to it.",
    "Add a paragraph to the report.", "Would you add a note?",
])
def test_what_names_a_place_or_makes_nothing_does_not(clause):
    assert not is_writing_for_the_reply(clause)


def test_a_tool_that_would_have_to_ask_where_is_not_asked_for_writing_in_her_reply():
    said = "How far is the moon? At the end of your response, add a postscript."
    ask = "At the end of your response, add a postscript."
    assert not any(part.read for part in parts_of(said, {"press": Press}, points=pointing({PUT: (ask, 6.0)})))


def test_a_tool_still_asks_where_when_a_file_is_spoken_of():
    said = "Write a note in a file."
    (part,) = parts_of(said, {"press": Press}, points=pointing({PUT: (said, 6.0), Press.asked_for["line"]: ("a note", 5.0)}))
    assert part.read is not None and part.read.open == ("book",)


def test_words_only_laid_out_again_are_still_hers():
    same = chat_reply_repair._says_only_what_she_said
    assert same("1. Sit. 2. Stay. Fetch.", "* Sit.\n* 2. Stay.\n* Fetch.")
    assert same("Sit. Stay. Fetch. Rest.", "- Sit.\n- Stay.\n- Fetch.")
    assert not same("Sit. Stay.", "- Sit.\n- Stay.\n- Good dog.")
    assert not same("Stay. Sit.", "Sit. Stay.")
    assert not same("Sit.", "")


def test_the_mark_that_closes_a_reply_is_layout():
    same = chat_reply_repair._says_only_what_she_said
    assert same("Sit. Stay\n- Fetch", "Sit. Stay\n- Fetch.")
    assert same('He said "stay', 'He said "stay."')
    assert not same("Sit. Stay", "Sit. Stayed.")
    assert not same("Sit. Stay", "Sit. Stay. Good.")
    assert not same("Sit", ".")


def test_an_answer_she_ended_without_its_full_stop_is_still_hers():
    """Through the whole gate. LIVE 23 December 2026: an answer her model had ended was withheld for the full stop the
    gate itself had added."""
    said = ("The canal was dug in two stages. The first ran from the harbor to the old mill, and boats were using it by "
            "the second summer. The second stage took much longer, since the ground beyond the mill was rock")
    trace: dict = {}
    text, *_rest, repaired = asyncio.run(chat_reply_repair._repair_final_degraded_reply_with_provenance(
        trace, stage="final", user_message="How was the canal dug?", reply_text=said, stale=False, same_diff=False,
        off_topic=False, off_topic_reason="", desktop_cognitive_engine_required=True, protected_foreground_lane=True))
    assert repaired and text == said + "."
    assert trace["live_mind_surface_control_receipt"]["authorship_replacement_applied"] is False


@pytest.mark.parametrize(("after", "effect"), [("* Sit.\n* Stay.", "preserved"), ("I cannot say.", "replaced_by_runtime")])
def test_the_record_says_whose_words_the_repaired_reply_has(monkeypatch, after, effect):
    async def repaired(*_args, **_kwargs):
        return after, False, False, False, "", True

    kept = []
    monkeypatch.setattr(chat_reply_repair, "_repair_final_degraded_reply", repaired)
    monkeypatch.setattr(chat_reply_repair, "_append_turn_text_mutation", lambda _trace, **said: kept.append(said["authorship_effect"]))
    asyncio.run(chat_reply_repair._repair_final_degraded_reply_with_provenance({}, stage="final", user_message="Two points.", reply_text="Sit. Stay."))
    assert kept == [effect]


@pytest.mark.parametrize("sentence", [
    'Throw the ball, and the moment the dog turns back toward you say "bring" and hold out a treat.',
    "Could you tell me where you saw the ferry timetable for the winter season?",
])
def test_you_beside_an_act_of_saying_is_not_always_who_said_it(monkeypatch, sentence):
    monkeypatch.setattr(shared_history, "_surface_says_not_an_attribution", lambda _sentence: False)
    assert shared_history.fabricated_shared_history(sentence, "How do I teach a young dog to fetch a ball?") == []


@pytest.mark.parametrize("sentence", [
    "You told me the greenhouse already flooded, so I held off.",
    "As you mentioned, your landlord already fixed the heater.",
    "You're telling me the parcel already arrived, so I won't reorder it.",
])
def test_what_is_said_to_have_been_told_by_them_is_still_checked(monkeypatch, sentence):
    monkeypatch.setattr(shared_history, "_surface_says_not_an_attribution", lambda _sentence: False)
    assert shared_history.fabricated_shared_history(sentence, "How do I teach a young dog to fetch a ball?") == [sentence]


@pytest.mark.parametrize(("request_", "word", "fewest", "most"), [
    ('Write about tea. Use the word "steam" at least 2 times.', "steam", 2, float("inf")),
    ("The word steam should appear 3 or more times.", "steam", 3, float("inf")),
    ("Make sure the word finally appears 2 to 4 times.", "finally", 2, 4),
    ("Write a letter that uses the word leaking less than twice.", "leaking", 0, 1),
    ('The word "steam" should appear at most once.', "steam", 0, 1),
])
def test_how_often_a_word_is_wanted_is_read(request_, word, fewest, most):
    said = dict(how_often_words_are_to_be_said(request_))
    assert (said[word].fewest, said[word].most) == (fewest, most)


@pytest.mark.parametrize("request_", [
    'Use words in capitals (such as "KETTLE") at least 5 times.',
    "Make sure the letter e appears at least 50 times and the word kettle doesn't appear at all.",
    "The word appears twice in the poem I sent.",
    "I saw the word steam three times.",
])
def test_a_count_of_something_else_is_not_a_count_of_a_word(request_):
    assert how_often_words_are_to_be_said(request_) == ()


def test_a_reply_that_says_a_word_too_seldom_is_known_to_and_one_that_may_leave_it_out_can():
    asked = 'Write a line about tea. Use the word "steam" at least 2 times.'
    assert "missing_requested_phrase" in _instruction_coverage_reasons(asked, "Steam curls over the cup.")
    assert "missing_requested_phrase" not in _instruction_coverage_reasons(asked, "Steam on steam curls over the cup.")
    seldom = "Write a line about tea. Use the word steam less than 2 times."
    assert words_a_reply_is_to_hold(seldom) == ()
    assert "missing_requested_phrase" not in _instruction_coverage_reasons(seldom, "The cup is warm.")
