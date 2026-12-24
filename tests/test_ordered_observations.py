"""Bind an entire record to its locally declared column order."""
import json
from unittest.mock import AsyncMock

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.observation_prediction import continue_observations, measurement_reply, predict_from_observations
from core.cognition.worked_apart import passes_required_replay
from core.learning.observed_procedure import verifies_observed_procedure_source, work_observed_procedure
from core.learning.ordered_observations import ordered_question

LOG = (
    "(supply, loss) -> balance:\n"
    "(7, 3) gave 4, -2 from (5, 7).\n"
    "(-3, 9) → -12; 6 for (1, -5)."
)
QUERY = " What's the balance with loss 6 and supply -4?"
LOCAL = (
    "We call the travel lever an oak and the stop lever a rim. "
    "My chart in rim/oak order reads (2, 4) gave 8, (5, -1) gave -5, (-3, -3) gave 9 and (6, 7) gave 42. "
    "Now the travel lever is on 8 and the rim's at -3, what should I get?"
)
DESCRIBED = (
    "Each triple in the tote log lists filled, used and spilled in that order. "
    "The remaining amount for (9, 3, 1) was 5. The remaining amount is 4 for (5, 0, 1), "
    "for (8, 2, 3) it was 3 and for (6, -1, 2), 5. "
    "What remaining amount should I get with 2 spilled, 12 filled and 7 used?"
)
ORDINAL = (
    "Every pair lists outflow second and inflow first. "
    "The balance was 4 for (7, 3), for (5, 7) it was -2. "
    "The balance for (-3, 9) was -12 and for (1, -5), 6. "
    "What is the balance with 6 outflow and -4 inflow?"
)


@pytest.mark.parametrize("text, expected, values", [
    (LOG + QUERY, -10, [-4, 6]),
    (LOCAL, -24, [-3, 8]),
    (LOCAL.replace("travel lever is on 8", "oak is on 6, sorry, I meant 8"), -24, [-3, 8]),
    (DESCRIBED, 3, [12, 7, 2]),
    (ORDINAL, -10, [-4, 6]),
    ("(j/z/v) -> weight: (3, 4, 6) -> 13. (6, 9, 2) -> 17. (-9, 11, 3) -> 5. "
     "(5, 2, -6) -> 1. What is the weight for v=-1, j=3, z=8?", 10, [3, 8, -1]),
])
def test_order_is_read_from_the_declaration_and_the_named_query(text, expected, values):
    notation = json.loads(read_native_request(text))
    assert notation["backend"] == "prediction from observations"
    result = predict_from_observations(notation["inputs"])
    proof = result[3]
    assert proof["status"] == "proved" and proof["result"] == expected, result[2]
    assert passes_required_replay(notation["backend"], notation["inputs"], result)
    reading = proof["reading"]
    assert reading["inputs"][-1] == values
    for row, inputs in zip(reading["value_spans"], reading["inputs"], strict=True):
        assert [int(text[a:b]) for a, b in row[:-1]] == inputs
    reading["input_columns"].reverse()
    assert not passes_required_replay(notation["backend"], notation["inputs"], result)


def test_the_input_order_does_not_resolve_two_rules_that_fit_only_positive_first_inputs():
    text = LOCAL.replace("(-3, -3) gave 9", "(3, -3) gave -9")
    result = predict_from_observations({"text": text})
    assert result[3]["status"] == "unresolved"
    assert result[3]["distinct_predictions"] == [-24, 24]
    assert result[3]["proposed_observation"]["inputs"] == [-3, 4]
    assert measurement_reply(text, result[2] + " Changed.", -12) is None
    assert measurement_reply(text, result[2], [-12]) is None
    for measured in (12, -12):
        rebound = measurement_reply(text, result[2], measured)
        assert f"(-3, 4) -> {measured}." in rebound
        answer = predict_from_observations({"text": rebound})
        assert answer[3]["result"] == 2 * measured
        assert passes_required_replay("prediction from observations", {"text": rebound}, answer)


def test_same_sign_observations_do_not_settle_mixed_sign_inputs():
    text = LOCAL.replace("(5, -1) gave -5", "(5, 1) gave 5")
    assert predict_from_observations({"text": text})[3]["distinct_predictions"] == [-24, 24]


def test_revision_updates_one_query_slot_and_no_example():
    changed = continue_observations(LOG + QUERY, "What if the loss were 9?", allow_input_revision=True)
    assert changed == LOG + QUERY.replace("loss 6", "loss 9")
    assert predict_from_observations({"text": changed})[3]["result"] == -13
    alias = continue_observations(LOCAL, "What if the travel lever were 12?", allow_input_revision=True)
    assert alias == LOCAL.replace("on 8", "on 12")


@pytest.mark.parametrize("text", [
    LOG.replace("supply, loss", "loss, loss") + QUERY, LOG.replace("supply, loss)", "supply, loss") + QUERY,
    LOG.replace("5, 7", "7, 3") + QUERY, LOG.replace("7, 3", "7, 3, 9") + QUERY,
    LOG.replace("gave 4", "gave about 4") + QUERY, LOG.replace("gave 4", "didn't give 4") + QUERY,
    LOG.replace("-12;", "-12.5;") + QUERY, LOG + QUERY.replace("loss 6", "tax 6"),
    LOG.replace("-12; 6", "-12.6") + QUERY, LOG.replace("-12; 6", "-12,600") + QUERY,
    LOG.replace("(supply, loss)", "Right, supply, loss") + QUERY,
    LOCAL.replace("My chart", "My chart is reversed"),
    LOG + QUERY.replace("balance", "change"), LOG + QUERY.replace("loss 6", "supply 6"),
    LOG + QUERY.replace(" and supply -4", ""), LOG + QUERY + " Save a copy.",
    LOG + QUERY.replace("?", " and?"), LOG + QUERY.replace("?", ",?"),
    "Skip the third row. " + LOG + QUERY, LOCAL.replace("an oak", "a rim"),
    LOCAL.replace("rim/oak", "oak/new"), LOCAL.replace("travel lever is", "hidden lever is"),
    LOCAL.replace("rim's at", "oak's at"), LOCAL.replace("what should I get", "what time is it"),
    DESCRIBED.replace(" in that order", ""), DESCRIBED.replace("The remaining amount is", "The expected amount is"),
    DESCRIBED.replace("The remaining amount for (9, 3, 1) was 5", "For (9, 3, 1), it was 5"),
    DESCRIBED.replace("12 filled and 7 used", "12 filled and 7 filled"),
    DESCRIBED.replace("tote log lists", "tote log and email Bryan lists"),
    ORDINAL.replace("outflow second", "outflow first"),
    ORDINAL.replace("Every pair lists", "Every pair lost"),
])
def test_missing_changed_contradictory_and_extra_roles_stay_open(text):
    with pytest.raises(ValueError):
        ordered_question(text, 23)
    assert read_native_request(text) is None


def test_a_column_named_right_is_not_a_discourse_marker():
    text = LOG.replace("(supply, loss)", "Right, loss") + QUERY.replace("supply", "right")
    assert ordered_question(text, 23).roles == ("right", "loss", "balance")


def test_sorted_storage_preserves_the_original_column_roles():
    status, why, record = work_observed_procedure(LOG, "here", apply=False)
    assert status == "checked", why
    assert record["examples"]["fields"] == ["loss", "supply"]
    assert verifies_observed_procedure_source(LOG, "here", record, apply=False, retained_artifact=None)
    assert not verifies_observed_procedure_source(
        LOG.replace("supply, loss", "loss, supply"), "here", record, apply=False, retained_artifact=None,
    )
    status, why, receipt = work_observed_procedure("supply=12, loss=5", "here", apply=True, retained_artifact=record)
    assert status == "checked" and receipt["result"] == 7, why


@pytest.mark.asyncio
async def test_the_same_record_works_in_the_owner_route(tmp_path, monkeypatch):
    from interface.routes import chat_floor_analysis, chat_preflight
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    for index, words in enumerate((LOCAL, DESCRIBED, "Learn and keep a procedure from these observations:\n" + LOG,
                                   'Apply procedure for "balance" to loss=12 and supply=5.')):
        with scoped_turn("local-schema", f"trial-{index}"):
            response = await chat_floor_analysis.run_explicit_native_problem(words)
        body = json.loads(response.body)
        assert not body["live_turn_contract"]["model_generation_used"]
        assert body["status"] == "native_problem_checked", body["response"]
    assert "computes -7" in body["response"]
