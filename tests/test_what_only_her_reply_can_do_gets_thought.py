"""A turn that asks for something only the reply can bring about is thought about before it is written.

Whether she thinks first follows the room an answer is given (core/runtime/structured_input.py), and that followed a count of
the request's clauses. One clause can ask for a whole text. Of 300 requests asked on 23 and 24 December 2026, 155 were taken
for closed questions; she wrote 147 of them without thinking and 51 came out right, against 86 of the 132 she thought about.
What the turn asks for had been read by then (core/understanding/what_is_asked.py), and the room now follows that reading.
"""
from __future__ import annotations

import pytest

from core.brain.llm.mlx_worker import _answer_is_derived_here
from core.language.what_she_is_asked_to_do import says_what_is_due
from core.runtime.structured_input import A_CLOSED_QUESTIONS_FLOOR, answer_surface_token_floor
from core.runtime.what_this_turn_asks import (
    Asked,
    clear,
    hold,
    in_request_reading,
    not_read,
    the_reply_is_the_work,
    this_turn,
    was_not_read,
)
from core.understanding.what_is_asked import decide, left_to_the_reply
from interface.routes.chat_what_is_asked import read_what_this_turn_asks

A_NOTE = "Write a note to the neighbors about the fence, all in lowercase."


@pytest.fixture(autouse=True)
def _a_turn_of_its_own():
    with in_request_reading():
        yield
    clear()


def read_as(said: str, p: dict[str, float], request_id: str = "") -> Asked:
    effect, decision, asking = decide(p)
    asked = Asked(said, effect, decision, p.get(effect, 0.0), asking, p, request_id=request_id,
                  left_to_the_reply=left_to_the_reply(p, effect, decision))
    hold(asked)
    return asked


@pytest.mark.parametrize(("p", "is_the_work"), [
    ({"written": 0.9, "talk": 0.1}, True),
    ({"computed": 0.7, "talk": 0.3}, True),
    # Nothing is done about it but answering it, though something was asked for.
    ({"written": 0.35, "talk": 0.4, "found": 0.25}, True),
    ({"program": 0.95, "talk": 0.05}, False),
    ({"sent": 0.99, "talk": 0.01}, False),
    ({"talk": 0.9, "written": 0.1}, False),
])
def test_what_a_reply_can_bring_about_is_told_from_what_it_cannot(p, is_the_work):
    effect, decision, _ = decide(p)
    assert left_to_the_reply(p, effect, decision) is is_the_work


def test_one_clause_that_asks_for_a_text_is_no_closed_question():
    assert answer_surface_token_floor(A_NOTE) == A_CLOSED_QUESTIONS_FLOOR  # as it stood, and stands for a turn nobody read
    read_as(A_NOTE, {"written": 0.9, "talk": 0.1})
    floor = answer_surface_token_floor(A_NOTE)
    assert floor > A_CLOSED_QUESTIONS_FLOOR
    assert _answer_is_derived_here({"user_surface_completion_floor": floor})


def test_talk_is_still_answered_at_once():
    said = "Tell me how your morning went."
    read_as(said, {"talk": 0.9, "written": 0.1})
    assert answer_surface_token_floor(said) == A_CLOSED_QUESTIONS_FLOOR


def test_what_other_parts_of_her_took_up_is_only_reported():
    read_as(A_NOTE, {"written": 0.9, "talk": 0.1}, request_id="r-1")
    assert not the_reply_is_the_work(A_NOTE)
    said = "Make me a program that keeps track of my plants."
    read_as(said, {"program": 0.95, "talk": 0.05})
    assert answer_surface_token_floor(said) == A_CLOSED_QUESTIONS_FLOOR


def test_the_reading_of_one_turn_says_nothing_about_other_words():
    read_as(A_NOTE, {"written": 0.9, "talk": 0.1})
    assert answer_surface_token_floor("Who painted the ceiling?") == A_CLOSED_QUESTIONS_FLOOR
    not_read(A_NOTE)
    assert answer_surface_token_floor(A_NOTE) == A_CLOSED_QUESTIONS_FLOOR


@pytest.mark.parametrize(("said", "due"), [
    ("What did sailors eat at sea? The answer should have three parts.", True),
    ("How do clouds form? Every sentence has to begin with a different letter.", True),
    ("A riddle about rivers. It must be short and there must be no commas.", True),
    ("How do clouds form?", False),
    ("Should the answer be short?", False),
    ("I have to leave at six. How long is the walk?", False),
    ("She should be home by now.", False),
    ("The road was wet, so it must have rained.", False),
    ("My sister said \"the lines must rhyme\" and laughed.", False),
])
def test_a_requirement_said_as_a_statement_is_told_from_news(said, due):
    assert says_what_is_due(said) is due


async def test_a_question_with_a_requirement_beside_it_is_thought_about():
    said = "What did sailors eat at sea? The answer should have three parts."
    assert await read_what_this_turn_asks(said, session_id="s") is None
    # It asks for no act, so no door opens for it, as before. Only the room for the reply is another.
    assert this_turn() is None and was_not_read(said)
    assert answer_surface_token_floor(said) > A_CLOSED_QUESTIONS_FLOOR
    plain = "What did sailors eat at sea?"
    assert await read_what_this_turn_asks(plain, session_id="s") is None
    assert answer_surface_token_floor(plain) == A_CLOSED_QUESTIONS_FLOOR
