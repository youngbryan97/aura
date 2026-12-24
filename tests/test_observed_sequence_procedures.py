"""List measurements select the same typed learner as scalar observations."""

import pytest

from core.learning.observed_procedure import (
    verifies_observed_procedure_source,
    work_observed_procedure,
)
from core.learning.prose_observations import read_named_values

LOOKUP = (
    "When the sample slot is 2 and the pulse readings are [11, 4, 37], the selected pulse is 37.\n"
    "The selected pulse was -7 when the pulse readings were [12, -7, 3, 8] and the sample slot was 1\n"
    "pulse readings: [29,\n13, 17]; sample slot=0 -> selected pulse=29\n"
    "When the pulse readings are [9, 5, 7, 2, 28], sample slot is 3, the selected pulse is 2."
)
REVERSE = (
    "When the trace marks are [1, 2, -1], the reading order is [-1, 2, 1]. "
    "The reading order was [7, 3, -2] when the trace marks were [-2, 3, 7]. "
    "trace marks = [4, 4, 9] → reading order = [9, 4, 4]\n"
    "When the trace marks are [], the reading order is []."
)


@pytest.mark.parametrize(("source", "input_text", "wanted"), [
    (LOOKUP, "Sample slot: 1 and pulse readings=[40, -15, 23].", -15),
    (REVERSE, "Trace marks are [17, -5, 6, 11].", [11, 6, -5, 17]),
])
def test_supported_and_held_out_lists_compile_against_the_floor(source, input_text, wanted):
    status, detail, artifact = work_observed_procedure(source, "observations", apply=False)
    assert status == "checked", detail
    assert len(artifact["support_receipts"]) == len(artifact["check_receipts"]) == 2
    assert verifies_observed_procedure_source(source, "observations", artifact,
                                             apply=False, retained_artifact=None)
    status, detail, result = work_observed_procedure(input_text, "new measurement", apply=True,
                                                    retained_artifact=artifact)
    assert status == "checked", detail
    assert result["result"] == wanted and result["input_previously_checked"] is False
    assert verifies_observed_procedure_source(input_text, "new measurement", result,
                                             apply=True, retained_artifact=artifact)


@pytest.mark.parametrize("literal", ["[11, [4], 37]", "[11, 4, 37", "[11, 4.0, 37]", "[11, 4, 37] or [1, 2]"])
def test_uncertain_or_malformed_lists_cannot_be_split_into_scalar_observations(literal):
    status, _, receipt = work_observed_procedure(LOOKUP.replace("[11, 4, 37]", literal), "bad", apply=False)
    assert status == "open" and "program" not in receipt


def test_scalar_readers_do_not_silently_accept_lists():
    with pytest.raises(ValueError, match="scalar"):
        read_named_values("Trace marks are [11].")


@pytest.mark.asyncio
async def test_owner_chat_keeps_and_applies_a_list_procedure(tmp_path, monkeypatch):
    import json
    import re
    from unittest.mock import AsyncMock

    from interface.routes import chat_floor_analysis, chat_preflight
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("sequencer", "first"):
        learned = await chat_floor_analysis.run_explicit_native_problem(
            "Learn and keep a procedure from these observations:\n" + REVERSE,
        )
    reply = json.loads(learned.body)
    assert reply["status"] == "native_problem_checked", reply
    reference = re.search(r"\b[0-9a-f]{64}\b", reply["response"]).group()
    with scoped_turn("sequencer", "fresh"):
        applied = await chat_floor_analysis.run_explicit_native_problem(
            f"Apply procedure {reference} to Trace marks are [3, -5, 5].",
        )
    answer = json.loads(applied.body)
    assert answer["status"] == "native_problem_checked", answer
    assert "computes [5, -5, 3]" in answer["response"]


def test_a_kept_list_procedure_replays_against_the_actual_spoken_correction():
    spoken = "Okay, " + LOOKUP.replace("sample slot was 1", "sample slot was 0, sorry, I meant 1")
    status, detail, procedure = work_observed_procedure(spoken, "spoken cases", apply=False)
    assert status == "checked", detail
    request = "Okay, sample slot is 0, sorry, I meant 1 and pulse readings are [40, -15, 23]."
    status, detail, receipt = work_observed_procedure(request, "new case", apply=True, retained_artifact=procedure)
    assert status == "checked", detail
    assert receipt["result"] == -15
    assert verifies_observed_procedure_source(spoken, "spoken cases", procedure,
                                             apply=False, retained_artifact=None)



def test_an_incomplete_application_names_the_required_list_and_rejects_extra_fields():
    status, detail, procedure = work_observed_procedure(LOOKUP, "observed cases", apply=False)
    assert status == "checked", detail
    request = "The sample slot is 2 and trace marks are [3, 1, 8]."
    status, detail, receipt = work_observed_procedure(request, "incomplete case", apply=True,
                                                    retained_artifact=procedure)
    assert status == "open" and "result" not in receipt
    assert "“pulse readings” (integer list)" in detail
    assert "Unrecognized input “trace marks”" in detail
