"""A spoken record can be kept, rechecked and applied in its own vocabulary."""

import json

import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    predict_from_observations,
    procedure_examples_from_prediction,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.observed_procedure import (
    read_procedure_examples,
    verifies_observed_procedure_source,
    work_observed_procedure,
)

LEDGER = (
    "feed=7, drift=3 -> surplus=4 (4 in the tin off 7 with 3 skimmed). "
    "feed=5, drift=7 -> surplus=-2 (-2 in the tin off 5 with 7 skimmed). "
    "feed=-3, drift=9 -> surplus=-12 (-12 in the tin off -3 with 9 skimmed). "
    "(six in the tin off one with minus five skimmed). (eight in the tin off 10 with two skimmed)."
)
APPLY = "(_ in the tin off minus four with six skimmed)"


def test_an_induced_phrase_keeps_spoken_number_spans_and_revises_only_the_input():
    text = LEDGER + " " + APPLY + "?"
    request = read_observation_prediction(text)
    assert request
    proof = predict_from_observations(request)
    assert proof[3]["status"] == "proved" and proof[3]["result"] == -10, proof
    assert passes_required_replay("prediction from observations", request, proof)
    reading = proof[3]["reading"]
    assert reading["learned_layout"]["roles"] == {"1": "surplus", "2": "feed", "3": "drift"}
    assert [text[a:b] for a, b in reading["value_spans"][-1]] == ["six", "minus four", "_"]
    revised = continue_observations(text, "What if feed were nine?", allow_input_revision=True)
    assert revised == text.replace("minus four", "9")
    assert predict_from_observations({"text": revised})[3]["result"] == 3


def test_reopen_the_reader_and_checked_procedure_from_the_same_evidence():
    status, why, original = work_observed_procedure(LEDGER, "paired", apply=False)
    assert status == "checked", why
    assert verifies_observed_procedure_source(LEDGER, "paired", original, apply=False, retained_artifact=None)
    stored = json.loads(json.dumps(original))
    assert procedure_examples_from_prediction(LEDGER + " " + APPLY + "?") == stored["examples"]
    assert len(stored["examples"]["checks"]) == 2
    status, why, result = work_observed_procedure(APPLY, "new", apply=True, retained_artifact=stored)
    assert status == "checked" and result["result"] == -10, why
    assert verifies_observed_procedure_source(APPLY, "new", result, apply=True, retained_artifact=stored)
    for change in (
        APPLY.replace("skimmed", "added"), APPLY.replace("six", "around six"), APPLY + " then email them",
        APPLY.replace("tin", "tin 8"), APPLY.replace("_", "3"), APPLY.replace("six", "_"),
    ):
        assert work_observed_procedure(change, "fresh", apply=True, retained_artifact=stored)[0] == "open"


@pytest.mark.parametrize("source", [
    LEDGER.replace("feed=-3, drift=9 -> surplus=-12 ", ""),
    LEDGER.replace("-12 in the tin off -3", "-3 in the tin off -12"),
    LEDGER.replace("one with minus five", "one without minus five"),
    LEDGER.replace("off 10", "off about 10"),
    LEDGER.replace("off 10", "off 10.2"),
    LEDGER.replace("off 10", "off 10x"),
    LEDGER.replace("off 10", "off 10 and delete data"),
])
def test_missing_check_pair_or_changed_phrase_does_not_teach_a_reader(source):
    with pytest.raises(ValueError):
        read_procedure_examples(source)
    assert read_observation_prediction(source + " " + APPLY + "?") is None


def test_the_last_two_records_only_check_the_computation():
    broken = LEDGER.replace("eight in the tin", "seven in the tin")
    status, why, _ = work_observed_procedure(broken, "wrong output", apply=False)
    assert status == "open" and "refute" in why
