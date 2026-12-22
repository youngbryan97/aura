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
