"""Direction must be identifiable without trying operations on the data."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.observation_prediction import continue_observations, measurement_reply, predict_from_observations
from core.cognition.worked_apart import passes_required_replay
from core.learning.observation_pairs import read_pairs
from core.learning.observed_procedure import verifies_observed_procedure_source, work_observed_procedure

NOTES = json.loads((Path(__file__).parent / "fixtures/notebook_development.json").read_text())
SCALAR = "feed 3 gave lift 6. lift 10 for feed 5. feed 7, lift 14. 16 from 8. What is the lift for feed 6?"
RECORD = (
    "labels -> arrival order:\n"
    "[7, 9, 4] -> [4, 9, 7]. I recorded [5, 3, 2] from [2, 3, 5].\n"
    "For [4, 2, 4, 1] I saw [1, 4, 2, 4]. [2, 6] came back as [6, 2]."
)


@pytest.mark.parametrize("index", [2, 4])
def test_examples_preserve_every_input_output_and_the_position_of_the_question(index):
    case = NOTES[index]
    text = case["text"]
    notation = json.loads(read_native_request(text))
    assert notation["backend"] == "prediction from observations"
    request = notation["inputs"]
    claim = predict_from_observations(request)
    assert claim[3]["status"] == "proved" and claim[3]["result"] == case["expected"]
    evidence = claim[3]["reading"]
    field, = case["fields"]
    pairs = [[row[field], row[case["outcome"]]] for row in case["cases"]]
    assert pairs == evidence["cases"]
    assert [[json.loads(text[i:j]) for i, j in spans] for spans in evidence["value_spans"]] == pairs
    start, end = evidence["question_input"]
    assert json.loads(text[start:end]) == case["query"][field]
    assert passes_required_replay(notation["backend"], request, claim)
    evidence["value_spans"][0].reverse()
    assert not passes_required_replay(notation["backend"], request, claim)


@pytest.mark.parametrize("case", [item for item in NOTES if item["expected"] is None])
def test_missing_information_and_other_tasks_are_not_prediction_requests(case):
    assert read_native_request(case["text"]) is None


@pytest.mark.parametrize("text", [
    SCALAR.replace("16 from 8", "maybe 16 from 8"),
    SCALAR.replace("lift 10", "height 10"),
    SCALAR.replace("16 from 8", "16 from 3"),
    SCALAR.replace("16 from 8", "16 or 17 from 8"),
    SCALAR.replace("feed 6?", "feed 6? Save the reply."),
    SCALAR.replace("feed 6?", "feed [6]?"),
    SCALAR.replace("16 from 8", "16 from 8 for 5"),
    SCALAR.replace("16 from 8", "16 from 8.3"),
    SCALAR.replace("16 from 8", "16 from 8!"),
    SCALAR.replace("feed 7", "feed 7 to 9"),
    '"' + SCALAR + '"',
    "Do this first. " + SCALAR,
    NOTES[2]["text"].replace("the log show", "the register show"),
    NOTES[2]["text"].replace("from yesterday on that feeder", "from a different feeder"),
    NOTES[2]["text"].replace("on that feeder", "on that welder"),
    NOTES[4]["text"].replace("tray weights", "tray counts"),
    NOTES[4]["text"].replace("same machine", "same grain mill"),
])
def test_nothing_can_silently_change_which_task_the_pairs_belong_to(text):
    with pytest.raises(ValueError):
        read_pairs(text, asking=True, max_rows=23)
    assert read_native_request(text) is None


def test_direction_is_identical_when_the_readings_make_the_rule_impossible():
    assert predict_from_observations({"text": SCALAR})[3]["result"] == 12
    changed = SCALAR.replace("10 for feed 5", "88 for feed 5")
    assert read_pairs(changed, asking=True, max_rows=23).rows == ((3, 6), (5, 88), (7, 14), (8, 16))
    assert predict_from_observations({"text": changed})[3]["status"] == "unresolved"


def test_short_input_revision_does_not_edit_a_report_that_uses_the_same_value():
    source = "What is the lift for feed 6? feed 3 gave lift 6 and lift 10 for feed 5 and feed 7, lift 14 and 16 from 8."
    revision = "What if the feed were 9?"
    assert continue_observations(source, revision) is None
    assert continue_observations(source, "What if the lift were 9?", allow_input_revision=True) is None
    revised = continue_observations(source, revision, allow_input_revision=True)
    assert revised == source.replace("feed 6?", "feed 9?")
    answer = predict_from_observations({"text": revised})[3]
    assert answer["result"] == 18
    assert answer["reading"]["cases"] == [[3, 6], [5, 10], [7, 14], [8, 16]]


def test_observations_after_the_question_can_take_a_distinguishing_measurement():
    source = "What is the echo for load -9? load 5 gave echo 5. 2 from 2. 8 from 8. 11 from 11."
    _, _, question, proof = predict_from_observations({"text": source})
    assert proof["status"] == "unresolved"
    combined = measurement_reply(source, question, 10)
    assert predict_from_observations({"text": combined})[3]["result"] == 9


def test_heading_and_independent_cases_are_both_required_for_keeping():
    status, _, artifact = work_observed_procedure(RECORD, "notes", apply=False)
    assert status == "checked"
    assert verifies_observed_procedure_source(RECORD, "notes", artifact, apply=False, retained_artifact=None)
    for altered in (RECORD.partition("\n")[2], RECORD.replace("[6, 2]", "[2, 6]"),
                    RECORD.replace("labels -> arrival order", "labels -> labels")):
        assert not verifies_observed_procedure_source(altered, "notes", artifact, apply=False, retained_artifact=None)
        assert work_observed_procedure(altered, "notes", apply=False)[0] == "open"


@pytest.mark.parametrize("a,b", [("::", "|"), ("◇", ":::•"), ("·", "※")])
def test_local_column_order_is_induced_before_calculation_and_can_reverse_between_sources(a, b):
    for left, right in ((a, b), (b, a)):
        pairs = (
            f"start 2 {left} stop 4. 10 stop {right} 5 start.\n"
            f"7 {left} 14. 22 {right} 11."
        )
        text = pairs + " What is the stop for start 9?"
        actual = predict_from_observations({"text": text})[3]
        assert actual["result"] == 18
        assert actual["reading"]["learned_columns"] == {left: ["start", "stop"], right: ["stop", "start"]}
        assert actual["reading"]["cases"] == [[2, 4], [5, 10], [7, 14], [11, 22]]
        assert work_observed_procedure("start -> stop:\n" + pairs, "owner", apply=False)[0] == "checked"
        for wrong in (text.replace("start 2", "2"), text.replace(f"7 {left} 14", f"7 stop {left} 14 start"),
                      text.replace(f"22 {right} 11", "22 ⋮ 11")):
            assert read_native_request(wrong) is None


def test_the_final_check_cannot_teach_the_layout_required_to_read_it():
    text = "air -> rise:\nair 3 | rise 6. 8 | 16. rise 10 :: air 5. 14 :: 7."
    assert work_observed_procedure(text, "notes", apply=False)[0] == "open"


@pytest.mark.asyncio
async def test_chat_keeps_a_rule_from_a_report_and_applies_it_under_the_owner(tmp_path, monkeypatch):
    from interface.routes import chat_floor_analysis, chat_preflight
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    for index in (2, 4):
        with scoped_turn("one", "ask"):
            response = await chat_floor_analysis.run_explicit_native_problem(NOTES[index]["text"])
        result = json.loads(response.body)
        assert result["status"] == "native_problem_checked" and str(NOTES[index]["expected"]) in result["response"]
        assert not result["live_turn_contract"]["model_generation_used"]
    with scoped_turn("one", "learning"):
        response = await chat_floor_analysis.run_explicit_native_problem("Learn and keep a procedure from these observations:\n" + RECORD)
    assert json.loads(response.body)["status"] == "native_problem_checked"
    reuse = 'Apply procedure for "arrival order" to labels=[-7, 3, 4, 1].'
    with scoped_turn("one", "application"):
        reply = await chat_floor_analysis.run_explicit_native_problem(reuse)
    assert "[1, 4, 3, -7]" in json.loads(reply.body)["response"]
    with scoped_turn("two", "application"):
        other = await chat_floor_analysis.run_explicit_native_problem(reuse)
    assert json.loads(other.body)["status"] == "native_problem_unresolved"
