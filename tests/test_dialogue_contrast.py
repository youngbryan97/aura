"""Evidence for irony depends on who heard and witnessed each statement."""

import pytest

from core.cognition.dialogue_contrast import asked_about_dialogue_contrast

FIRST = 'Nia told Wes, “The pump is quiet.” '
SEEN = 'Wes saw that the pump was not quiet. '
LAST = 'Wes replied, “The pump is quiet.” '
QUESTION = 'Was Wes being sarcastic?'


def test_an_echo_with_known_counterevidence_supports_an_interpretation_without_deciding_intent():
    text = FIRST + SEEN + LAST + QUESTION
    reading = asked_about_dialogue_contrast(text)
    assert "An ironic reading is plausible" in reading.answers[0][1]
    assert "“the pump was not quiet”" in reading.answers[0][1]
    assert text[slice(*reading.answers[0][0])] == QUESTION
    assert "intent open" in reading.how


@pytest.mark.parametrize("text", [
    FIRST.replace("told Wes", "told Liam") + SEEN + LAST + QUESTION,
    FIRST + SEEN.replace("Wes saw", "Liam saw") + LAST + QUESTION,
    FIRST + LAST + QUESTION,
    FIRST + SEEN.replace("not quiet", "quiet") + LAST + QUESTION,
    LAST + SEEN + FIRST.replace("Nia told Wes", "Wes said") + QUESTION,
])
def test_neither_a_literal_echo_nor_a_private_observation_is_enough(text):
    result = asked_about_dialogue_contrast(text)
    assert "leaves open" in result.answers[0][1]


def test_opposed_observations_are_reported_as_disputed():
    reading = asked_about_dialogue_contrast(FIRST + SEEN + "Wes saw that the pump was quiet. " + LAST + QUESTION)
    assert "conflicting evidence" in reading.answers[0][1]


@pytest.mark.parametrize("text", [
    FIRST + SEEN + LAST + "Was Liam being sarcastic?",
    FIRST + SEEN + LAST + QUESTION + " Send the answer to Nia.",
    FIRST + "Wes heard that the pump was not quiet. " + LAST + QUESTION,
    FIRST + SEEN.replace("the pump", "it") + LAST + QUESTION,
])
def test_speaker_reference_hearsay_and_extra_requests_need_their_own_binding(text):
    assert asked_about_dialogue_contrast(text) is None
