"""Tie fragments to complete records, preserving the original word boundaries."""

import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    predict_from_observations,
    prediction_from_notes,
    procedure_examples_from_prediction,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.measurement_notes import align_notes, read_note_question

NOTES = (
    "nine admitted, two left, seven waiting",
    "left 3 and waiting 8 and admitted eleven",
    "waiting=5; admitted 6; one left",
    "three waiting, admitted was 7, left four",
    "admitted: fifteen and three left and waiting 12",
    "left was 9, 6 waiting, fifteen admitted",
)
INPUTS = "eighteen — sorry, sixteen admitted, left 3"


def test_short_labels_survive_the_assignment_reader_without_aliasing():
    assert read_note_question("Waiting? The admitted 16, left three.", 2) == ("admitted=16, left=3", "waiting")
    assert read_note_question("Waiting? The the admitted 16, left three.", 2) is None
    assert read_note_question("Waiting? The left 16, left three.", 2) is None


@pytest.mark.parametrize("question", [
    INPUTS + ", waiting?", INPUTS + ". Waiting?", "Waiting? " + INPUTS,
    "What is the waiting?\n" + INPUTS + ".",
])
def test_mixed_field_placements_share_a_single_checked_source(question):
    source = "\n".join((*NOTES, question))
    reading = align_notes(source, max_inputs=2, max_rows=6)
    assert reading.inputs[-1] == (16, 3) and reading.outputs == (7, 8, 5, 3, 12, 6)
    assert [source[a:b] for a, b in reading.spans[-1]][:2] == ["sixteen", "3"]
    assert [source[a:b] for a, b in reading.note_spans] == list(NOTES)
    assert source[slice(*reading.question_span)] == question
    assert read_note_question(question, 2) == ("admitted=16, left=3", "waiting")
    task = read_observation_prediction(source)
    assert task == {"text": source}
    result = predict_from_observations(task)
    assert result[1] == "13" and passes_required_replay("prediction from observations", task, result)
    assert not passes_required_replay("prediction from observations", {"text": source.replace("sixteen", "fifteen")}, result)
    changed = continue_observations(source, "What if the left were two?", allow_input_revision=True)
    assert changed and predict_from_observations({"text": changed})[1] == "14"
    assert procedure_examples_from_prediction(changed) == procedure_examples_from_prediction(source)
    assert prediction_from_notes(NOTES, question)


@pytest.mark.parametrize("bad", [
    "waiting? 16 admitted. 3 left", "waiting? 16 admitted, 3 left. Send it.",
    "16 admitted, 3 left. waiting? 17 admitted, 2 left.", "16 admitted, 3 left, 3 left, waiting?",
    "admitted 16, left 3 or 4. waiting?", "about 16 admitted, 3 left. waiting?",
    "16 admitted, three left, waiting=5. waiting?", "16 admitted, left 3, not waiting?",
    "16 admitted, three left, waiting? Also publish the report.", "“16 admitted, 3 left. Waiting?”",
    "16 admitted, left 3.5. Waiting?", "16 admitted, left 3,000. Waiting?",
    "16 admitted, left 3. Waiting? I meant it.", "16 admitted 3 left, waiting?",
])
def test_every_word_and_value_belongs_to_one_unambiguous_record(bad):
    with pytest.raises(ValueError):
        align_notes("\n".join((*NOTES, bad)), max_inputs=2, max_rows=8)
    assert not prediction_from_notes(NOTES, bad)
