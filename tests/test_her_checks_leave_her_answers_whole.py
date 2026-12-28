"""The checks on what she says of herself, of this moment and of the two of them leave her other answers as she wrote them.

LIVE 23 December 2026, in the record each reply keeps of what her app changed in it: a long answer lost every line break to
the rule against loops, a figure in an answer of fact was replaced by a reading of hers, a line of a piece she was asked for
was taken out as an invented past, and a poem whose every line ended on a comma was never sent. The sentences here are made
up.
"""
from __future__ import annotations

from datetime import datetime

import pytest

from core.conversation import request_coverage
from core.conversation.a_piece_asked_for import (
    said_beside_the_piece,
    without_a_question_of_her_own_at_the_end,
)
from core.conversation.asks_about_the_world_now import asks_about_the_world_now
from core.conversation.grounded_claim_guard import verify_grounded_claims
from core.conversation.response_reliability import _has_truncated_tail, complete_truncated_tail
from core.conversation.response_repetition import _phrase_loop_reason
from core.conversation.said_in_a_loop import (
    asked_for_so_many_times,
    goes_round_in_a_loop,
    without_the_extra_rounds,
)
from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.language.how_a_reply_is_to_be_written import without_its_length
from core.phases.dialogue_policy import repair_dialogue_surface, validate_dialogue_response
from core.phases.response_contract import ResponseContract
from core.runtime.structured_input import analyze_prompt_shape
from core.self import capability_ledger
from interface.routes.chat import _evaluate_reply_topicality

NOW = datetime(2026, 12, 23, 10, 52).astimezone()
READINGS = {"operational_health": 0.91, "fatigue": 0.2, "total_pressure": 0.44, "memory_pressure": 0.717, "energy": 0.62, "valence": 0.12}


pytestmark = pytest.mark.usefixtures("grammars_loaded")
GUIDE = "\n\n".join(
    f"## {month}\n\n**Jobs**\n\n- Clear the beds.\n- Mend the fence.\n\n**Why now**\n\nThe ground in {month} says so."
    for month in ("January", "February", "March", "April"))


def test_a_guide_with_the_same_headings_each_month_keeps_its_lines() -> None:
    contract = ResponseContract(is_user_facing=True)
    assert "intra_response_repetition" not in validate_dialogue_response(GUIDE, contract).violations
    assert repair_dialogue_surface(GUIDE, contract).count("\n") == GUIDE.count("\n")


@pytest.mark.parametrize("looped, once", [
    ("More is more. More is more. More is more. Not better.", "More is more. Not better."),
    ("I am here. You are there. I am here. You are there. I am here. You are there.", "I am here. You are there."),
])
def test_a_loop_is_found_and_said_once(looped: str, once: str) -> None:
    assert goes_round_in_a_loop(looped)
    assert without_the_extra_rounds(looped) == once


def test_only_the_extra_rounds_are_cut_and_the_lines_stay() -> None:
    text = "First line.\n\nIt runs. It runs. It runs. It runs.\n\n- one\n- two"
    assert without_the_extra_rounds(text) == "First line.\n\nIt runs.\n\n- one\n- two"


def test_what_was_asked_for_ten_times_is_no_loop() -> None:
    assert asked_for_so_many_times("Write the line 'I will not run' ten times.")
    assert not asked_for_so_many_times("A ball is thrown 5 times. How often does it land?")
    assert not asked_for_so_many_times("What is three times the number of apples?")


@pytest.mark.parametrize("said", [
    "The total pressure is 1.00 atm.", "The kinetic energy is 5.2 J.", "Carbon has a valence of 4.", "So the energy is 5.2.",
    "The energy of the photon is 2.5 eV.", "Fatigue affects 30% of patients.", "It uses 20% less energy.",
])
def test_a_quantity_of_something_else_is_no_reading_of_hers(monkeypatch, said: str) -> None:
    monkeypatch.setattr(capability_ledger, "measured_self_metrics", lambda: dict(READINGS))
    assert capability_ledger.with_her_readings_in_place(said, about_her=False) == (said, [])


@pytest.mark.parametrize("said, mended, about_her", [
    ("Your RAM pressure is currently 37%.", "Your RAM pressure is currently 72%.", False),
    ("My energy is 0.3.", "My energy is 0.6.", False),
    ("I'm at 0.3 energy.", "I'm at 0.6 energy.", False),
    ("Energy is 0.3 and fatigue is 0.9.", "Energy is 0.6 and fatigue is 0.2.", True),
])
def test_a_reading_of_hers_is_still_put_right(monkeypatch, said: str, mended: str, about_her: bool) -> None:
    monkeypatch.setattr(capability_ledger, "measured_self_metrics", lambda: dict(READINGS))
    assert capability_ledger.with_her_readings_in_place(said, about_her=about_her)[0] == mended


@pytest.mark.parametrize("asked, said", [
    ("Why is the sky blue?", "The sky is blue because air scatters blue light more than red."),
    ("It's raining in Lund. What should I wear?", "Since it's raining, take a coat that sheds water."),
    ("How does a light sensor work?", "The light sensor turns light into a current."),
    ("The clock shows 3:15. What does it show after forty minutes?", "So it is 3:55."),
    ("Is it later in Tokyo than in New York?", "Yes. It is night in Tokyo when it is morning in New York."),
    ("What should I pack?", "If it's raining, a coat. If not, a hat."),
    ("Write a short story about a lighthouse.", "It's raining on the rocks.\n\nIt is night, and the keeper counts the ships.\n\nHe sleeps."),
])
def test_what_is_said_of_elsewhere_is_left_alone(asked: str, said: str) -> None:
    assert verify_grounded_claims(said, now=NOW, request=asked).text == said


@pytest.mark.parametrize("asked, said", [
    ("Is it raining?", "It's raining, I think."),
    ("What does the sky look like right now?", "The sky looks grey and low."),
    ("What do your light sensors say?", "My ambient light sensors report 3 lux."),
    ("What time is it?", "It's 6:15 AM."),
    ("How are you?", "It's evening and I am well."),
])
def test_what_she_cannot_have_seen_is_still_taken_out(asked: str, said: str) -> None:
    assert asks_about_the_world_now(asked) is not False
    assert verify_grounded_claims(said, now=NOW, request=asked).changed


def test_a_past_told_in_a_song_is_the_songs() -> None:
    song = "You told me of the harbour,\nand I said I would wait.\n\nYou told me of the winter,\nand I came to it late.\n\nThe boats go out."
    line = "You told me of the winter,\nand I came to it late."
    assert said_beside_the_piece(song, "Write a song about a harbour.", [line]) == []
    assert said_beside_the_piece(song, "What did I say yesterday?", [line]) == [line]


def test_a_poem_with_a_comma_on_every_line_is_whole() -> None:
    poem = "for the ferry leaves the lamps behind,\nif the water holds them, they are kind,\nfor the engine hums below the deck,"
    assert not _has_truncated_tail(poem, generation_stop_reason="eos")
    assert _has_truncated_tail(poem, generation_stop_reason="length")
    assert _has_truncated_tail("We need three things: salt,\nflour,\nand", generation_stop_reason="eos")


def test_an_answer_that_speaks_of_its_premise_is_on_the_subject() -> None:
    asked = "Every baker in Lund rises before five. Marta bakes in Lund. Does Marta rise before five?"
    said = ("The premise says every baker in Lund rises before five, and the text says Marta bakes there. "
            "So yes, Marta rises before five, whatever else the narrative of her morning holds.")
    assert _evaluate_reply_topicality(asked, said, recent_user_messages=[asked]) == (False, "")


@pytest.mark.parametrize("asked, left", [
    ("explain your choice in under 120 words", "explain your choice"),
    ("describe the plot of the novel in two sentences", "describe the plot of the novel"),
    ("write a letter of 200 words", "write a letter"),
    ("tell me about the 3 poems in this book", "tell me about the 3 poems in this book"),
    ("what is said in the first two lines of the poem?", "what is said in the first two lines of the poem?"),
])
def test_how_long_it_is_to_be_is_no_part_of_what_is_asked(asked: str, left: str) -> None:
    assert without_its_length(asked) == left


def test_the_reader_of_what_was_left_out_is_not_asked_about_the_length(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(request_coverage, "left_out", lambda part, said: asked.append(part) or False)
    request = "Compare a clay pot and a steel pan for a slow stew, then recommend one and explain your choice in under 90 words."
    said = ("Clay heats slowly and holds it, so a stew in it barely trembles for hours. Steel answers the flame at once and "
            "catches at the bottom if you look away.\n\nTake the clay pot. A slow stew wants what clay does by itself, and you can "
            "leave the kitchen.")
    assert request_coverage.unanswered_question_parts(said, analyze_prompt_shape(request)) == []
    assert asked and not any("90" in part for part in asked)


WORKED = "Let me work through it.\n\n1. The first swap moves the ball to Ben.\n2. The second moves it to Cleo.\n\nSo Cleo has it."


@pytest.mark.parametrize("last", ["The answer is: Yes", "The answer is: (A)", "the answer is (B)", "**Answer:** No", "The answer is: ] ) >",
                                  "Total: -3.5", "So the letter is G", "Answer: H2O"])
@pytest.mark.parametrize("stop", ["", "eos", "max_tokens"])
def test_a_last_line_that_gives_the_answer_is_sent(last: str, stop: str) -> None:
    assert complete_truncated_tail(f"{WORKED}\n\n{last}", generation_stop_reason=stop) == f"{WORKED}\n\n{last}"


@pytest.mark.parametrize("last", ["(A)", "No", "apple bread cherry damson elder fig grape hazel iris jam kale lemon melon"])
def test_a_bare_last_line_is_sent_where_her_model_ended_there(last: str) -> None:
    assert complete_truncated_tail(f"{WORKED}\n\n{last}", generation_stop_reason="eos") == f"{WORKED}\n\n{last}"


@pytest.mark.parametrize("cut", ["And", "3.", "- ", "**Next:**", "The main reason is that", "Then the account is moved to the",
                                 "Summary: the first of the", "So what we need now is a"])
@pytest.mark.parametrize("stop", ["", "eos", "max_tokens"])
def test_a_last_line_that_stops_short_is_still_cut_back(cut: str, stop: str) -> None:
    assert not complete_truncated_tail(f"{WORKED}\n\n{cut}", generation_stop_reason=stop).endswith(cut.strip())


@pytest.mark.parametrize("said", [
    "I'm running on 20% energy.", "I have 20% energy left.", "I'm down to 15% energy tonight.", "My energy level is 20%.",
    "My fatigue reads 80%, valence 0.9.", "My fatigue is 0.8. Valence is 0.9.", "I am at 0.9 fatigue and 0.1 energy.",
    "I'm sitting at 90% fatigue.",
])
def test_a_false_figure_of_hers_is_put_right_though_nobody_asked_about_her(monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    monkeypatch.setattr(capability_ledger, "measured_self_metrics", lambda: dict(READINGS))
    mended, figures = capability_ledger.with_her_readings_in_place(said, about_her=False)
    assert mended != said
    assert len(figures) == sum(character.isdigit() and not (at and (said[at - 1].isdigit() or said[at - 1] == "."))
                               for at, character in enumerate(said))


@pytest.mark.parametrize("said", [
    "The car is running on 20% energy.", "We lose 20% energy to heat.", "I get an energy of 0.5.", "I find the energy to be 0.5.",
    "The car has 20% energy, I'd say.", "The energy level is 3.", "My energy bill rose 40%.", "I think the valence is 0.5.",
    "Solar gives 40% energy savings.", "Your body gets 60% of its energy from fat.",
])
def test_a_figure_of_something_else_stays_as_she_wrote_it(monkeypatch: pytest.MonkeyPatch, said: str) -> None:
    monkeypatch.setattr(capability_ledger, "measured_self_metrics", lambda: dict(READINGS))
    assert capability_ledger.with_her_readings_in_place(said, about_her=False) == (said, [])


@pytest.mark.parametrize(("request_text", "reply"), [
    ('Write "I will water the ferns." ten times, one to a line.', "\n".join(["I will water the ferns."] * 10)),
    ("Write out 'Practice makes progress' six times, numbered.", "\n".join(f"{at}. Practice makes progress" for at in range(1, 7))),
    ("Say the word banana 30 times, separated by commas.", ", ".join(["banana"] * 30)),
    ("Repeat the word banana 20 times.", " ".join(["banana"] * 20)),
])
def test_what_the_request_asked_to_hear_again_is_no_loop(request_text: str, reply: str) -> None:
    assert _phrase_loop_reason(request_text, reply) == ""


@pytest.mark.parametrize(("request_text", "reply"), [
    ("How should I care for a fern?", "I want to help you with the fern. " * 8),
    ("Write a paragraph about rain.", "The rain falls on the old town roof. " * 9),
])
def test_what_nobody_asked_to_hear_again_is_a_loop(request_text: str, reply: str) -> None:
    assert _phrase_loop_reason(request_text, reply)


@pytest.mark.parametrize(("request_text", "reply"), [
    ('Write the sentence "I will water the ferns." ten times, one to a line.', "\n".join(["I will water the ferns."] * 10)),
    ("Write \u2018I\u2019ll water the ferns\u2019 three times, numbered.", "\n".join(f"{at}. I'll water the ferns." for at in (1, 2, 3))),
    ('Tell me about ferns. End with the exact words "I will check back tomorrow."', "Ferns like shade.\n\nI will check back tomorrow."),
])
def test_words_she_was_given_to_say_are_no_promise(grammars_loaded, request_text: str, reply: str) -> None:
    assert not unbacked_work_claims(reply, user_message=request_text)


@pytest.mark.parametrize(("request_text", "reply"), [
    ("Can you water the ferns?", "I will water the ferns."),
    ('My sister said "the ferns are dry". Can you email her?', "I will email her now."),
    ('Tell Tom "I will be late".', "I will tell Tom now."),
])
def test_a_promise_of_her_own_is_still_one(grammars_loaded, request_text: str, reply: str) -> None:
    assert unbacked_work_claims(reply, user_message=request_text)


@pytest.fixture
def read_as():
    """The turn as her reader of requests has read it."""
    from core.runtime import what_this_turn_asks as turn

    def hold(said: str, effect: str) -> str:
        turn.hold(turn.Asked(said, effect, "act", sure=0.9, asking=0.9))
        return said

    turn.clear()
    yield hold
    turn.clear()


@pytest.mark.parametrize("asked", [
    "A dialogue between two cats, please.",
    "Come up with a sketch in which two old friends meet at a pier.",
    "Could you come up with a sketch in which two old friends meet at a pier?",
])
def test_a_text_her_grammar_has_no_word_for_is_a_text_where_she_read_it_so(read_as, asked: str) -> None:
    sketch = "PIP: Hello.\n\nMOSS: You told me last week that you would bring the fish.\n\nPIP: So I did."
    line = "You told me last week that you would bring the fish."
    assert said_beside_the_piece(sketch, asked, [line]) == [line]
    assert said_beside_the_piece(sketch, read_as(asked, "written"), [line]) == []


@pytest.mark.parametrize("asked, effect", [
    ("Come up with a name for my boat. What did I tell you last week?", "written"),
    ("Look up what a pier is.", "known"),
])
def test_what_she_answers_herself_is_hers_whatever_else_was_read(read_as, asked: str, effect: str) -> None:
    answer = "Try Heron.\n\nYou told me last week that you would bring the fish.\n\nThat is all I have."
    line = "You told me last week that you would bring the fish."
    assert said_beside_the_piece(answer, read_as(asked, effect), [line]) == [line]


@pytest.mark.asyncio
@pytest.mark.parametrize("asked, kept", [
    ("Write a letter from a soldier to his aunt.", True),
    ("Do you have a camera?", False),
])
async def test_what_the_writer_of_a_letter_lacks_is_no_claim_of_hers(monkeypatch, asked: str, kept: bool) -> None:
    from interface.routes import chat

    ledger = capability_ledger.CapabilityLedger()
    has_one = capability_ledger.Availability(name="camera", present=True, usable_now=True, summary="I have a camera and it is on.")
    ledger.register(capability_ledger.LiveCapability("camera", ("camera",), lambda: has_one))
    monkeypatch.setattr(capability_ledger, "get_capability_ledger", lambda: ledger)
    letter = "Dear Aunt May,\n\nThe hills here are green. I don't have a camera. You will have to picture them.\n\nYour Tom"
    reply = await chat._reanswer_when_the_runtime_contradicts_her(
        letter, user_message=asked, turn_trace={"live_mind_surface_control_receipt": {}})
    assert (reply == letter) is kept


@pytest.mark.parametrize("asked, effect, reply, stays", [
    ("How do tides work?", None, "The Moon pulls on the water. What do you think?", False),
    ("Write a story about a lost dog.", None, "A dog sat by the road.\n\nThe rain came down. Who would come for him?", True),
    ("Give me a riddle about bread.", "written", "I rise and never wake. What am I?", True),
    ("Look up how bread rises.", "known", "Yeast makes gas. What do you think?", False),
])
def test_a_question_that_belongs_to_what_was_asked_for_stays_at_the_end(
    read_as, monkeypatch, asked: str, effect: str | None, reply: str, stays: bool,
) -> None:
    from types import SimpleNamespace

    from core.phases.response_generation import ResponseGenerationPhase

    if effect:
        read_as(asked, effect)
    calm = SimpleNamespace(affect=SimpleNamespace(curiosity=0.2), cognition=SimpleNamespace(current_objective=asked))
    cleaned = ResponseGenerationPhase._clean_response(object.__new__(ResponseGenerationPhase), reply, calm)
    assert cleaned.endswith("?") is stays


def test_an_ending_the_request_sets_out_is_kept() -> None:
    from core.runtime import what_this_turn_asks as turn

    asked = "Tell me how tides work. The reply must end with a question."
    turn.clear()
    try:
        turn.hold_what_is_due(asked)
        reply = "The Moon pulls on the water. Does that help?"
        assert without_a_question_of_her_own_at_the_end(reply, asked) == reply
    finally:
        turn.clear()
