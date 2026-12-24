"""Observations with integer sequences use the ordinary checked prediction lane."""

import pytest

from core.cognition.native_problem import work_out_native_directive
from core.cognition.observation_prediction import (
    continue_observations,
    predict_from_observations,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from tests.test_observed_sequence_procedures import LOOKUP, REVERSE

MIXED = LOOKUP + " When the sample slot is 1 and the pulse readings are [40, -15, 23], what is the selected pulse?"
LIST = REVERSE + " What is the reading order when the trace marks are [17, -5, 6, 11]?"


@pytest.mark.asyncio
@pytest.mark.parametrize(("said", "expected"), [(MIXED, -15), (LIST, [11, 6, -5, 17])])
async def test_native_prediction_executes_and_replays_typed_programs(said, expected):
    reply = await work_out_native_directive(said, within_s=8)
    assert reply is not None and reply.complete, reply
    evidence = reply.receipt["worker_evidence"]
    assert evidence["complete_search"] and evidence["result"] == expected
    assert len(evidence["observation_receipts"]) == 4


@pytest.mark.parametrize("last_case", ["[10]", "[]"])
def test_fitting_list_procedures_must_be_defined_on_every_observation(last_case):
    rows = ("When the track marks are [1, 2], the replay marks are [1, 2]. "
            "When the track marks are [3, 4, 8], the replay marks are [3, 4, 8]. "
            "When the track marks are [9, 11], the replay marks are [9, 11]. "
            f"When the track marks are {last_case}, the replay marks are {last_case}.")
    supplied = {"text": rows + " What are the replay marks when the track marks are [6, 1, 6]?"}
    claim = predict_from_observations(supplied)
    evidence = claim[3]
    assert evidence["complete_search"]
    if last_case == "[]":
        # Sorting and unique have a nonempty input requirement on the Floor.
        assert evidence["status"] == "proved" and evidence["result"] == [6, 1, 6]
    else:
        assert evidence["status"] == "unresolved"
        assert all(isinstance(item["prediction"], list) for item in evidence["disagreement"])
    assert passes_required_replay("prediction from observations", supplied, claim)


@pytest.mark.parametrize("said", [
    MIXED.replace("[40, -15, 23]", "40"),
    MIXED.replace("sample slot is 1 and", "sample slot is false and"),
    LIST.replace("reading order is []", "reading order is 0"),
    LIST.replace("[17, -5, 6, 11]", "[17, [-5], 6, 11]"),
])
def test_a_list_scalar_mismatch_or_a_broken_list_cannot_be_reinterpreted(said):
    assert read_observation_prediction(said) is None


def test_a_spoken_revision_preserves_the_entire_list():
    revised = continue_observations(MIXED, "What if 2 sample slot instead?", allow_input_revision=True)
    assert revised is not None and revised.endswith(
        "When the sample slot is 2 and the pulse readings are [40, -15, 23], what is the selected pulse?",
    )
    proof = predict_from_observations({"text": revised})[3]
    assert proof["status"] == "proved" and proof["result"] == 23


def test_a_short_revision_can_inflect_the_previous_field_name(grammars_loaded):
    revised = continue_observations(MIXED, "What if 2 sample slots instead?", allow_input_revision=True)
    assert revised is not None
    assert revised.endswith(
        "When the sample slot is 2 and the pulse readings are [40, -15, 23], what is the selected pulse?",
    )
    assert predict_from_observations({"text": revised})[3]["result"] == 23
    assert continue_observations(MIXED, "What if 2 selected pulses instead?", allow_input_revision=True) is None


def test_spoken_repair_has_offsets_in_original_list_question_and_can_be_revised():
    utterance = "Okay, " + MIXED.replace("sample slot is 1 and", "sample slot is 0, sorry, I meant 1 and")
    asked = {"text": utterance}
    claim = predict_from_observations(asked)
    assert claim[3]["result"] == -15 and "0 → 1" in claim[2]
    (start, kept, end), = claim[3]["speech"]["repairs"]
    assert utterance[start:kept] == "0, sorry, I meant " and utterance[kept:end] == "1"
    assert passes_required_replay("prediction from observations", asked, claim)
    revised = continue_observations(utterance, "What if 2 sample slot instead?", allow_input_revision=True)
    assert revised == "Okay, " + MIXED.replace("sample slot is 1 and", "sample slot is 2 and")
    assert predict_from_observations({"text": revised})[3]["result"] == 23


def test_typed_repair_does_not_turn_a_range_into_an_observation():
    uncertain = MIXED.replace("sample slot is 1 and", "sample slot is around 0, sorry, I meant 1 and")
    assert read_observation_prediction(uncertain) is None


def test_an_explicit_repair_can_touch_a_list_bracket():
    said = LIST.replace("[17, -5, 6, 11]", "[0, sorry, I meant 17, -5, 6, 0, sorry, I meant 11]")
    asked = {"text": said}
    claim = predict_from_observations(asked)
    assert claim[3]["result"] == [11, 6, -5, 17]
    assert len(claim[3]["speech"]["repairs"]) == 2
    assert passes_required_replay("prediction from observations", asked, claim)
