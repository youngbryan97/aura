"""A question about something named is answered from her library where she is sure, and is left open with what was found where not."""
from __future__ import annotations

import pytest

import core.knowledge.what_her_library_says as library
from core.conversation import library_answers as answers
from core.conversation.supporting_evidence import (
    checked_specialist_observations,
    complete_supported_reply,
)
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from core.knowledge.what_her_library_says import Said
from core.runtime.turn_outcome import TurnOutcome, bind_turn

ASKED = "In what year did James Cook die?"
DIED = "He died in Hawaii in 1779."


@pytest.fixture
def says(monkeypatch):
    """Her library, saying one thing to every question, and the questions it was asked."""
    asked: list[str] = []

    def set_to(*said: Said):
        monkeypatch.setattr(library, "what_it_says", lambda question, **_: asked.append(question) or said)
        monkeypatch.setattr(library, "where_it_is_read", lambda title: f"“{title}”, offline Wikipedia")
        return asked

    return set_to


async def _turn(request: str) -> tuple[tuple[dict, ...], str]:
    with bind_turn(TurnOutcome("library")), bind_turn_evidence_custody(session_id="library", turn_id="library"):
        await answers.keep_what_her_library_says(request)
        return checked_specialist_observations(), complete_supported_reply(request)


@pytest.mark.asyncio
async def test_a_sure_answer_is_the_reply_with_its_sentence_and_its_article(says):
    says(Said("1779", "James Cook", DIED, DIED, 0.93))
    _found, reply = await _turn(ASKED)
    assert reply == f"1779\n\n“{DIED}”\n\n“James Cook”, offline Wikipedia"


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "sentence", "partial"), [
    ("How many visitors did the terminal count?", "The terminal counted 7 million visitors.", "7"),
    ("Who designed the terminal?", "The terminal was designed by Lina Bo Bardi.", "Lina"),
    ("When did Cook die?", "Cook died in Hawaii on 14 February 1779.", "1779"),
])
async def test_an_incomplete_value_keeps_the_full_source_without_settling_the_clause(
    says, question, sentence, partial,
):
    says(Said(partial, "Reference", sentence, sentence, 0.98))
    (found,), reply = await _turn(question)
    assert found["observation"] == sentence and not reply


@pytest.mark.asyncio
async def test_an_answer_that_is_the_articles_title_settles_the_question_with_the_sentence_about_it(says):
    given = "In 2021 it was announced that Conder had been awarded the 2020 Euler Medal."
    says(Said("Marston Conder", "Marston Conder", given, given, 0.93))
    _, reply = await _turn("Who was awarded the 2020 Euler Medal?")
    assert reply == f"Marston Conder\n\n“{given}”\n\n“Marston Conder”, offline Wikipedia"


@pytest.mark.asyncio
async def test_an_explicit_year_question_can_use_the_year_of_a_full_date(says):
    date = "Cook died in Hawaii on 14 February 1779."
    says(Said("1779", "James Cook", date, date, 0.98))
    _, reply = await _turn(ASKED)
    assert reply.startswith("1779")


@pytest.mark.asyncio
async def test_an_answer_she_is_not_sure_of_is_found_but_leaves_the_question_open(says):
    says(Said("1779", "James Cook", DIED, DIED, 0.6))
    (found,), reply = await _turn(ASKED)
    assert "1779" in found["observation"] and reply == ""


@pytest.mark.asyncio
async def test_what_she_is_not_sure_of_is_passed_on_with_how_sure_she_is(says):
    """At this sureness she was right for 108 of 207 practice questions, and her model was given none of it."""
    says(Said("1779", "James Cook", DIED, DIED, 0.42))
    (found,), reply = await _turn(ASKED)
    assert found["observation"].startswith("1779") and "42% sure" in found["scope"] and reply == ""


@pytest.mark.asyncio
async def test_what_is_most_likely_wrong_is_not_passed_on(says):
    says(Said("1779", "James Cook", DIED, DIED, 0.2))
    assert await _turn(ASKED) == ((), "")


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [
    f"{ASKED} Answer in one word, all in capitals.",
    "Which of these explorers died in Hawaii?\nA. James Cook\nB. Francis Drake",
    f"My daughter has a quiz tomorrow about James Cook. {ASKED}",
    "X is a uniform random variable over the interval of [-1 2]. What is the PDF of Y = X2?",
])
async def test_a_question_that_leans_on_the_rest_of_its_request_is_not_looked_up_alone(says, request_):
    asked = says(Said("1779", "James Cook", DIED, DIED, 0.97))
    assert await _turn(request_) == ((), "") and asked == []


@pytest.mark.parametrize("typed", ["who plays theon greyjoy sister in game of thrones", "when did the great fire of london start", "what is the capital of croatia"])
def test_a_question_typed_without_capitals_is_looked_up(typed):
    assert answers.questions_for_her_library(typed) == [typed]


@pytest.mark.parametrize("typed", ["What did they call it?", "What is your favourite film?", "how do I find a car for under $700?"])
def test_a_question_about_her_or_the_person_or_something_said_before_is_not(typed):
    assert answers.questions_for_her_library(typed) == []


def test_a_question_about_something_named_reaches_her_library_by_either_road():
    from core.brain.observable_registry import _matches_corpus

    for question in (ASKED, "Who sketched the Taddei Tondo following its arrival at the Royal Academy?"):
        assert answers.questions_for_her_library(question) == [question] and _matches_corpus(question)


@pytest.mark.asyncio
async def test_a_reason_is_left_for_the_reply_to_put_into_words(says):
    why = "Cook was killed because he tried to take the king hostage."
    says(Said("he tried to take the king hostage", "James Cook", why, why, 0.97))
    (found,), reply = await _turn("Why did the Hawaiians kill James Cook?")
    assert "hostage" in found["observation"] and reply == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("request_", [
    "how are you doing right now?", "Do you like James Cook?", "Write me a poem about James Cook.", "Remind me to call James Cook tomorrow.",
])
async def test_her_library_is_not_read_for_talk_or_for_things_to_do(says, request_):
    asked = says(Said("1779", "James Cook", DIED, DIED, 0.97))
    assert await _turn(request_) == ((), "") and asked == []


@pytest.mark.asyncio
async def test_the_chat_route_reads_her_library_before_it_writes_a_word(says):
    from interface.routes.chat_supporting_evidence import record_computational_support

    asked = says(Said("1779", "James Cook", DIED, DIED, 0.93))
    with bind_turn(TurnOutcome("library")), bind_turn_evidence_custody(session_id="library", turn_id="library"):
        await record_computational_support(ASKED)
        assert complete_supported_reply(ASKED).startswith("1779")
    assert asked == [ASKED]


@pytest.mark.asyncio
async def test_what_her_engines_settle_is_not_looked_up(says):
    from interface.routes.chat_supporting_evidence import record_computational_support

    asked = says(Said("1779", "James Cook", DIED, DIED, 0.93))
    with bind_turn(TurnOutcome("library")), bind_turn_evidence_custody(session_id="library", turn_id="library"):
        await record_computational_support("What is 17 * 23?")
    assert asked == []
