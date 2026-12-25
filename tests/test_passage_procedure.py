"""Reuse a procedure when only the form of a question identifies the inputs."""

import json
from copy import deepcopy

import pytest

from core.cognition.observation_prediction import procedure_examples_from_prediction
from core.learning.observed_procedure import (
    INPUTS_SCHEMA,
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from tests.test_prose_observations import REPEATED, _trials
from tests.test_spoken_measurements import EXAMPLE

QUESTION = "In room 9 the operator fills 13 molds. Each holds 4 tiles. The rack carries how many tiles?"
SPOKEN = "In room nine the operator fills thirteen molds. Each holds four tiles. The rack carries how many tiles?"
CORRECTED = (
    "Well, in room nine the operator fills sixteen, make that thirteen molds. "
    "Each holds four tiles. The rack carries how many tiles?"
)


def acquire(text):
    source = json.dumps(procedure_examples_from_prediction(text))
    status, why, artifact = work_observed_procedure(source, "observations", apply=False)
    assert status == "checked", why
    assert verifies_observed_procedure_source(source, "observations", artifact, apply=False, retained_artifact=None)
    return json.loads(json.dumps(artifact))


@pytest.mark.parametrize("fresh", [QUESTION, SPOKEN])
def test_reuses_the_whole_case_without_learning_from_the_forecast(fresh):
    artifact = acquire(REPEATED)
    examples = artifact["examples"]
    assert "fills 8" not in str(examples)
    assert examples["support"][0] == {"inputs": [2, 5], "output": 10}
    assert len(examples["checks"]) == 2 and "fields" not in examples
    assert examples == procedure_examples_from_prediction(REPEATED.replace("fills 8", "fills 444"))
    status, why, receipt = work_observed_procedure(fresh, "desk", apply=True, retained_artifact=artifact)
    assert status == "checked" and receipt["result"] == 52, why
    assert not receipt["input_previously_checked"]
    assert verifies_observed_procedure_source(fresh, "desk", receipt, apply=True, retained_artifact=artifact)
    assert not verifies_observed_procedure_source(fresh + " ", "desk", receipt, apply=True, retained_artifact=artifact)
    assert work_observed_procedure(examples["example"], "repeat", apply=True,
                                   retained_artifact=artifact)[2]["input_previously_checked"]


def test_neither_named_operands_nor_an_untyped_vector_can_skip_the_setting():
    artifact = acquire(REPEATED)
    for words in (
        QUESTION.replace("room 9", "room 12"), QUESTION.replace("holds 4", "holds at least 4"),
        QUESTION.replace("fills 13", "fills how many").replace("carries how many", "carries 13"),
        QUESTION.replace("tiles", "rocks"), QUESTION.replace("holds 4", "holds 4.5"),
        QUESTION + " Then act.", "13, 4", "molds=13, tiles=4", "Just kidding, " + QUESTION,
        json.dumps({"schema": INPUTS_SCHEMA, "inputs": [13, 4]}),
    ):
        assert work_observed_procedure(words, "changed", apply=True, retained_artifact=artifact)[0] == "open"


def test_question_position_can_precede_all_operands():
    text = _trials("{2} lumens reach the sensor with {0} beams of {1} lumens each", (13, 4, "How many"))
    artifact = acquire(text)
    question = "How many lumens reach the sensor with 8 beams of 7 lumens each?"
    status, why, proof = work_observed_procedure(question, "apply", apply=True, retained_artifact=artifact)
    assert status == "checked" and proof["result"] == 56, why


def test_keeps_observed_corrections_and_replays_a_new_spoken_correction():
    corrected_report = EXAMPLE.replace("carries ten tiles", "carries eight ... make that ten tiles")
    artifact = acquire(corrected_report)
    examples = artifact["examples"]
    assert "eight ... make that ten" in examples["measurements"]
    assert "fourteen" not in examples["measurements"]
    assert examples["example"] == (
        "in room nine the operator fills two molds. Each holds five tiles. The rack carries how many tiles?"
    )
    assert examples["support"][0] == {"inputs": [2, 5], "output": 10}
    status, why, receipt = work_observed_procedure(CORRECTED, "apply", apply=True, retained_artifact=artifact)
    assert status == "checked" and receipt["result"] == 52, why
    assert verifies_observed_procedure_source(CORRECTED, "apply", receipt, apply=True, retained_artifact=artifact)
    for changed in (
        CORRECTED.replace("make that", "maybe"), CORRECTED.replace("Well,", "Just joking,"),
        CORRECTED.replace("room nine", "room eleven"),
    ):
        assert work_observed_procedure(changed, "apply", apply=True, retained_artifact=artifact)[0] == "open"


def test_cannot_discover_a_new_role_from_the_checks():
    example = _trials("{} cogs at {} each gave {} ticks", (13, 4, "how many"),
                      rows=((2, 5, 10), (3, 5, 15), (7, 3, 21), (5, 6, 30)))
    with pytest.raises(ValueError):
        procedure_examples_from_prediction(example)


def test_source_reconstruction_rejects_changed_words_numbers_partition_and_types():
    original = acquire(REPEATED)["examples"]
    for field in ("measurements", "example", "extra", "changed", "boolean", "moved"):
        examples = deepcopy(original)
        if field in ("measurements", "example"):
            examples[field] = examples[field].replace("room 9", "room 5")
        elif field == "extra":
            examples["fields"] = ["x", "y"]
        elif field == "moved":
            examples["checks"].append(examples["support"].pop())
        else:
            examples["support"][0]["inputs"][0] = True if field == "boolean" else 42
        assert work_observed_procedure(json.dumps(examples), "changed", apply=False)[0] == "open"
    bad = procedure_examples_from_prediction(REPEATED.replace("carries 30", "carries 31"))
    assert work_observed_procedure(json.dumps(bad), "bad check", apply=False)[0] == "open"
