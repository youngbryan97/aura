"""The names in each note must align before any arithmetic sees the numbers."""

from itertools import permutations

import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    potential_observation_followup,
    predict_from_observations,
    prediction_from_notes,
    procedure_examples_from_prediction,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.measurement_notes import align_notes, complete_note

NOTES = (
    "goes in: nine, spills=2, kept is 7",
    "kept=-5; spills: 9; goes in was four",
    "spills= seven and goes in=11 and kept=4",
    "the kept was -1, goes in=2, spills=3",
    "goes in: 5, kept: 4, spills: 1",
    "spills was 12; kept was -3 and goes in was 9",
)
QUERY = "spills is 18 — sorry, thirteen, goes in=16, kept?"
SOURCE = "\n".join((*NOTES, QUERY))


@pytest.mark.parametrize("br", ["\r", "\n", "\r\n"])
def test_two_incomplete_notes_cannot_make_a_spoken_number(br):
    rows = [f"radius is {i}, width is {2*i}" for i in (1, 2, 4, 5, 7, 11)]
    text = ". ".join((*rows, f"radius is twenty{br}one, width?"))
    with pytest.raises(ValueError):
        align_notes(text, max_inputs=2, max_rows=6)
    assert not read_observation_prediction(text)
    assert not complete_note(f"radius=21,{br}width=42", 2)


@pytest.mark.parametrize("assignment", [":", "=", " = ", " is "])
def test_a_repair_starts_at_an_assignment_boundary_and_keeps_the_source(assignment):
    text = SOURCE.replace("spills is 18", f"spills{assignment}eighteen")
    reading = align_notes(text, max_inputs=2, max_rows=6)
    assert reading.inputs[-1] == (16, 13)
    (start, middle, end), = reading.repairs
    assert text[start:middle] == "eighteen — sorry, " and text[middle:end] == "thirteen"
    assert predict_from_observations({"text": text})[1] == "3"


@pytest.mark.parametrize("position", range(len(NOTES) + 1))
@pytest.mark.parametrize("ending", ["kept?", "what is the kept?", "kept is how many?"])
def test_a_question_can_come_before_between_or_after_its_evidence(position, ending):
    query = QUERY.replace("kept?", ending)
    text = "\n".join((*NOTES[:position], query, *NOTES[position:]))
    reading = align_notes(text, max_inputs=2, max_rows=6)
    assert reading.roles == ("goes in", "spills", "kept")
    assert reading.outputs == (7, -5, 4, -1, 4, -3)
    assert reading.inputs[-1] == (16, 13)
    assert [text[a:b] for a, b in reading.spans[-1]] == ["16", "thirteen", ending[:-1]]
    a, b = reading.question_span
    assert text[a:b] == query
    begin, replace, end = reading.repairs[0]
    assert text[begin:replace].startswith("18") and text[replace:end] == "thirteen"


def test_solve_revise_and_replay_the_notes_without_the_question_entering_training():
    given = read_observation_prediction(SOURCE)
    assert given == {"text": SOURCE}
    result = predict_from_observations(given)
    assert result[1] == "3", result[:3]
    assert passes_required_replay("prediction from observations", given, result)
    assert not passes_required_replay("prediction from observations", {"text": SOURCE.replace("=16", "=17")}, result)
    revised = continue_observations(SOURCE, "What if the spills were seven instead?", allow_input_revision=True)
    assert revised == SOURCE.replace("18 — sorry, thirteen", "7")
    assert predict_from_observations({"text": revised})[1] == "9"
    examples = procedure_examples_from_prediction(SOURCE)
    assert examples["fields"] == ["goes in", "spills"] and examples["outcome"] == "kept"
    assert examples == procedure_examples_from_prediction(revised)
    assert len(examples["support"]) == 4 and len(examples["checks"]) == 2


def test_one_complete_note_in_each_turn_and_a_fragment_in_the_next():
    assert potential_observation_followup(QUERY)
    expected = ". ".join((*NOTES, QUERY))
    assert prediction_from_notes(NOTES, QUERY) == {"text": expected}
    assert predict_from_observations({"text": expected})[1] == "3"
    assert prediction_from_notes((*NOTES[:-1], NOTES[-1].split(";")[0]), QUERY) is None
    assert prediction_from_notes(NOTES, NOTES[0] + "\n" + QUERY) is None
    assert prediction_from_notes(NOTES, "spills=1, kept=8, goes in=9\n" + QUERY) is None


def test_replacing_a_leading_question_preserves_every_measurement_and_source_boundary():
    before = QUERY + "\n" + "\n".join(NOTES)
    result = predict_from_observations({"text": before})
    assert [before[a:b] for a, b in result[3]["reading"]["note_spans"]] == list(NOTES)
    changed = continue_observations(before, "goes in=20, spills=8, kept?")
    assert changed and predict_from_observations({"text": changed})[1] == "12"
    result[3]["reading"]["note_spans"].reverse()
    assert not passes_required_replay("prediction from observations", {"text": before}, result)


def test_a_new_arrangement_of_keys_does_not_require_an_example_of_that_order():
    names = ("laff", "pesh", "wix")
    rows = [
        f"laff={i}, pesh={i * 2}, wix={7 - i}, zook={i + 7}" for i in range(6)
    ]
    values = {"laff": 9, "pesh": -7, "wix": 2}
    for order in permutations(names):
        query = "; ".join(f"{name}: {values[name]}" for name in order) + "; zook?"
        reading = align_notes(". ".join((*rows, query)), max_inputs=3, max_rows=6)
        assert reading.inputs[-1] == (9, -7, 2)


@pytest.mark.parametrize(("part", "different"), [
    ("kept is 7", "kept is maybe 7"), ("kept is 7", "kept is at most 7"),
    ("kept is 7", "kept is not 7"), ("kept is 7", "kept is 7-8"),
    ("kept is 7", "kept is 7.5"), ("kept is 7", "kept is 7,000"),
    ("kept is 7", "kept is 7 or 8"), ("kept is 7", "kept is 7 kg"),
    ("spills=2", "spills=2, spills=2"), ("kept is 7", "spills=7"),
    ("goes in: nine", "she said goes in: nine"), ("kept?", "kept? Send it."),
    ("kept?", "spills?"), ("kept?", "kept or spills?"), ("kept?", "kept=3, kept?"),
    ("kept?", "kept? Maybe."), ("goes in=16", "goes in=17, extra=4"),
    (NOTES[0], "“" + NOTES[0] + "”"), (NOTES[0], NOTES[1]),
    (NOTES[0], NOTES[0].replace("spills=2, ", "")),
])
def test_ambiguous_unasserted_or_incomplete_notes_cannot_train(part, different):
    text = SOURCE.replace(part, different)
    assert text != SOURCE
    with pytest.raises(ValueError):
        align_notes(text, max_inputs=2, max_rows=6)
    assert read_observation_prediction(text) is None
