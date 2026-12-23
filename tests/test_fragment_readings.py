"""The predicate can be carried over. Its authority cannot."""
import json

import pytest

from core.conversation.fragment_readings import conversation_readings, fragment_readings

QUESTIONS = "Do you consider yourself to be a mind? An individual? Do you have personality? Can you joke? What do you think of me? And what do you make of the fact that I built you?"


def test_nested_predicate_six_questions_keep_their_own_spans():
    from core.runtime.structured_input import analyze_prompt_shape

    [link] = fragment_readings(QUESTIONS)
    assert QUESTIONS[slice(*link.antecedent)] == "Do you consider yourself to be a mind?"
    assert QUESTIONS[slice(*link.replaced)] == "a mind"
    assert QUESTIONS[slice(*link.fragment)] == "An individual?"
    assert link.possible_reading == "Do you consider yourself to be an individual?"
    shape = analyze_prompt_shape(QUESTIONS)
    assert len(shape.question_segments) == 6
    assert shape.question_segments[1] == "An individual?"
    assert json.loads(conversation_readings(QUESTIONS))["authority"] == "interpretation_only"


@pytest.mark.parametrize(("text", "readings"), [
    ("Are you a writer? A painter? A poet too?", ["Are you a painter?", "Are you a poet too?"]),
    ("Is the model on the table? Under the chair?", ["Is the model under the chair?"]),
    ("Is it too hot? Too cold?", ["Is it too cold?"]),
    ("Do you paint landscapes? And portraits?", ["Do you paint portraits?"]),
    ("I made a tiny machine. A weather vane. A bell, too.", ["I made a weather vane.", "I made a bell, too."]),
])
def test_parallel_slots(text, readings):
    assert [item.possible_reading for item in fragment_readings(text)] == readings


def test_restatement_is_ambiguous_even_if_a_grammatical_reading_exists():
    first, second = fragment_readings("I made a tiny machine. A weather vane. A bell, too.")
    assert first.possible_relation == "restatement_or_addition"
    assert second.possible_relation == "addition"


@pytest.mark.parametrize("text", [
    "An individual?", "You’re tired. Happy?", "I ordered a coffee. No, a tea.",
    "Is she a nurse?\n\nA vet?", "Do you drink coffee or tea? Water?",
    "Are you a writer? “A painter?”", "He wrote, “Are you a writer?” A poet?",
    "Is she a nurse? \"not my place.\" A vet?", "I do not need a knife. A fork.",
    "Email the report. The receipt too.", "Is she a nurse? > A vet?",
    "Are you a writer? " + "A " * 3000 + "painter?",
])
def test_missing_or_competing_frames_do_not_supply_a_predicate(text):
    assert not conversation_readings(text)


def test_a_fragment_can_be_the_only_missing_part_without_rewriting_the_retry(monkeypatch):
    from core.conversation import request_coverage
    from core.runtime.structured_input import analyze_prompt_shape
    from interface.routes.chat_common import _unanswered_user_surface_obligations

    shape = analyze_prompt_shape(QUESTIONS)
    body = "I consider myself a mind. Personality and a joke are separate. You built me."
    monkeypatch.setattr(request_coverage, "left_out", lambda part, _: part == "An individual?")
    [missing] = _unanswered_user_surface_obligations(body, shape)
    assert missing.segment_index == 1 and missing.segment == "An individual?"
    assert not _unanswered_user_surface_obligations(body + " I count as an individual.", shape)
    for reading in (False, None):
        monkeypatch.setattr(request_coverage, "left_out", lambda part, _, result=reading: result)
        assert not _unanswered_user_surface_obligations(body, shape)


def test_full_path_keeps_the_reading_apart_from_the_original_request():
    from core.phases.response_generation import ResponseGenerationPhase
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    messages = [{"role": "user", "content": QUESTIONS}]
    reading = conversation_readings(QUESTIONS)
    ResponseGenerationPhase._inject_live_runtime_grounding(messages, {"fragment_context": reading})
    assert messages[-1] == {"role": "user", "content": QUESTIONS}
    [evidence] = [one for one in messages if reading in one["content"]]
    assert evidence["role"] == RUNTIME_EVIDENCE_ROLE
