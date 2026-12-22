"""Original observations exercise the path from prose to a replayable computation."""

import pytest

from core.learning.observed_procedure import (
    NAMED_EXAMPLES_SCHEMA,
    _digest,
    compare_checked_procedures,
    verifies_observed_procedure_source,
    work_observed_procedure,
)

DEMONSTRATION = (
    "When the assembly count is 4 and the panel offset is 5, the display total is 9. "
    "The display total was 1 when the panel offset was -2 and the assembly count was 3.\n\n"
    "When the panel offset is 17 and the assembly count is 2, the display total is 19. "
    "The display total was -4 when the assembly count was -7 and the panel offset was 3."
)
APPLICATION = "The panel offset is 14 and the assembly count is 19."

BOOLEAN_OBSERVATIONS = (
    "When the blue button is false and the green button is false and the mode switch is false, the signal is false. "
    "The signal is true when the blue button is true and the green button is false and the mode switch is false. "
    "When the green button is true and the mode switch is false and the blue button is false, the signal is true. "
    "The signal is false when the mode switch is true and the blue button is false and the green button is false. "
    "When the blue button is true and the green button is true and the mode switch is false, the signal is false. "
    "The signal is true when the mode switch is true and the green button is false and the blue button is true."
)
_BOOLEAN_ASSIGNMENT = "the green button is true and the mode switch is true and the blue button is false"
BOOLEAN_INPUTS = _BOOLEAN_ASSIGNMENT.capitalize() + "."
BOOLEAN_QUERY = f"{BOOLEAN_OBSERVATIONS} What is the signal when {_BOOLEAN_ASSIGNMENT}?"


def test_inline_prediction_selects_the_algebra_from_the_observed_value_types():
    from core.cognition.observation_prediction import predict_from_observations

    integer = DEMONSTRATION + " What is the display total when the panel offset is 14 and the assembly count is 19?"
    _, _, _, calculated = predict_from_observations({"text": integer})
    assert calculated["status"] == "proved" and calculated["result"] == 33
    assert calculated["complete_search"] is True

    _, _, _, logical = predict_from_observations({"text": BOOLEAN_QUERY})
    assert logical["status"] == "proved" and logical["result"] is True
    assert logical["law_evidence"]["terms"] == [["blue button"], ["green button"]]
    assert logical["law_evidence"]["checked_correct"] == 2

    broken = BOOLEAN_QUERY.replace("the signal is false. The signal is true when the mode switch is true",
                                   "the signal is true. The signal is true when the mode switch is true")
    _, _, _, rejected = predict_from_observations({"text": broken})
    assert rejected["status"] == "unresolved" and rejected["law_evidence"]["status"] == "refuted"


def test_prose_is_read_fitted_and_checked_in_both_orientations():
    status, _, receipt = work_observed_procedure(DEMONSTRATION, "fixture", apply=False)
    assert status == "checked"
    examples = receipt["examples"]
    assert examples["schema"] == NAMED_EXAMPLES_SCHEMA
    assert examples["fields"] == ["assembly count", "panel offset"]
    assert len(examples["support"]) == len(examples["checks"]) == 2
    assert verifies_observed_procedure_source(
        DEMONSTRATION, "fixture", receipt, apply=False, retained_artifact=None,
    )

    renamed = (DEMONSTRATION.replace("assembly count", "daily shipment")
               .replace("panel offset", "expedited return").replace("display total", "net inventory"))
    status, _, other = work_observed_procedure(renamed, "warehouse", apply=False)
    assert status == "checked"
    comparison, _, relation = compare_checked_procedures(receipt, other)
    assert comparison == "checked" and relation["same_structure"]
    assert not relation["role_alignment_unique"] and "role_alignment" not in relation

    # Keep the learned computation but bind new values to the new source's
    # names. The prose reverses the order of the retained input columns.
    _answer = APPLICATION.replace("assembly count", "daily shipment").replace("panel offset", "expedited return")
    status, _, application = work_observed_procedure(_answer, "new values", apply=True, retained_artifact=other)
    assert status == "checked"
    assert application["result"] == 33 and not application["input_previously_checked"]
    assert verifies_observed_procedure_source(
        _answer, "new values", application, apply=True, retained_artifact=other,
    )
    assert work_observed_procedure(APPLICATION, "new values", apply=True, retained_artifact=other)[0] == "open"

    # Labels cannot be altered and re-sealed with a matching source digest.
    receipt["examples"]["fields"][0] = "alternate count"
    receipt["receipt_sha256"] = _digest({key: value for key, value in receipt.items() if key != "receipt_sha256"})
    assert not verifies_observed_procedure_source(
        DEMONSTRATION, "fixture", receipt, apply=False, retained_artifact=None,
    )


def test_noncommuting_operations_require_the_input_mapping_to_be_discovered():
    left_text = (
        "When the available length is 8 and the trim length is 3, the usable length is 5. "
        "The usable length is -5 when the available length is 4 and the trim length is 9. "
        "The usable length is 3 when the trim length is 7 and the available length is 10. "
        "When the trim length is 2 and the available length is 5, the usable length is 3."
    )
    right_text = (
        "When the booked inventory is 3 and the gross inventory is 14, the net stock balance is 11. "
        "The net stock balance is -3 when the gross inventory is 9 and the booked inventory is 12. "
        "When the gross inventory is 7 and the booked inventory is 21, the net stock balance is -14. "
        "The net stock balance is 13 when the booked inventory is 4 and the gross inventory is 17."
    )
    left_status, _, left = work_observed_procedure(left_text, "material", apply=False)
    right_status, _, right = work_observed_procedure(right_text, "inventory", apply=False)
    assert left_status == right_status == "checked"
    assert left["program"]["expression"] != right["program"]["expression"]
    status, _, correspondence = compare_checked_procedures(left, right)
    assert status == "checked" and correspondence["same_structure"] and correspondence["role_alignment_unique"]
    assert correspondence["role_alignment"] == {
        "available length": "gross inventory",
        "trim length": "booked inventory",
    }
    assert correspondence["checked_inputs"] == 8 and correspondence["counterexample"] is None


@pytest.mark.parametrize("source", [
    DEMONSTRATION.replace("The display total was -4", "The display total was -3"),
    DEMONSTRATION.replace("offset was -2", "offset was -2 or -3"),
    DEMONSTRATION.replace("assembly count was -7", "assembly count was 2").replace("offset was 3", "offset was 17"),
    DEMONSTRATION + " Save the result to another file.",
    "{" + DEMONSTRATION,
])
def test_unsound_or_partial_observation_sets_do_not_close(source):
    status, _, receipt = work_observed_procedure(source, "fixture", apply=False)
    assert status == "open"
    assert "program" not in receipt
