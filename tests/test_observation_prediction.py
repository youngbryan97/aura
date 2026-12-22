"""Inline observations enter the exact reasoning lane without a task-specific reader."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.cognition.native_problem import native_directive_input, work_out_native_directive
from core.cognition.observation_prediction import predict_from_observations
from core.cognition.worked_apart import passes_required_replay
from tests.test_prose_observations import BOOLEAN_QUERY, DEMONSTRATION, REPEATED

QUERY = DEMONSTRATION + " What is the display total when the panel offset is 14 and the assembly count is 19?"


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "answer"), ((QUERY, "33"), (BOOLEAN_QUERY, "true"), (REPEATED, "72")))
async def test_owner_chat_answers_the_inline_problem_from_a_checked_prediction(monkeypatch, message, answer):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    request = SimpleNamespace(headers={"X-Idempotency-Key": f"observation-{uuid4().hex}"},
                              client=SimpleNamespace(host="test"))
    response = await chat.api_chat(chat.ChatRequest(message=message), request, None, None)
    reply = json.loads(response.body)
    assert reply["status"] == "native_problem_checked", reply
    assert reply["live_turn_contract"]["model_generation_used"] is False
    assert f"yielded {answer}." in reply["response"]


@pytest.mark.asyncio
async def test_disagreeing_rules_leave_the_new_result_open():
    text = (
        "When the panels are 4 and the adjustment is 0, the total is 4. "
        "When the panels are 3 and the adjustment is 0, the total is 3. "
        "When the panels are 2 and the adjustment is 0, the total is 2. "
        "When the panels are 5 and the adjustment is 0, the total is 5. "
        "When the adjustment is 2 and the panels are 10, what would be the total?"
    )
    result = await work_out_native_directive(text, within_s=8)
    assert result is not None and not result.complete
    evidence = result.receipt["worker_evidence"]
    assert evidence["status"] == "unresolved" and evidence["complete_search"]
    assert evidence["prediction_count"] > 1
    assert "disagree" in result.text
    pair = evidence["disagreement"]
    assert len({entry["prediction"] for entry in pair}) == 2
    assert all(len(entry["observation_receipts"]) == 4 for entry in pair)
    probe = evidence["proposed_observation"]
    assert probe["fields"] == ["adjustment", "panels"]
    assert probe["inputs"] == [2, 4]
    assert len(set(probe["predictions"])) == len(probe["execution_receipts"]) == 2
    assert "result" not in evidence


def test_a_replay_rejects_a_substituted_result():
    given = {"text": QUERY}
    claimed = predict_from_observations(given)
    assert passes_required_replay("prediction from observations", given, claimed)
    assert not passes_required_replay("prediction from observations", given, (*claimed[:1], "34", *claimed[2:]))


@pytest.mark.parametrize("text", [
    QUERY.replace("the panel offset is 14 and ", ""),
    QUERY.replace("the display total when", "the mass when"),
    QUERY + " What about a second calculation?",
    "An additional condition applies. " + QUERY,
])
def test_partial_questions_do_not_reach_the_exact_prediction_lane(text):
    assert native_directive_input(text) is None

def test_worker_replay_rechecks_the_prose_alignment_as_well_as_the_prediction():
    given = {"text": REPEATED}
    claimed = predict_from_observations(given)
    assert passes_required_replay("prediction from observations", given, claimed)
    claimed[3]["reading"]["target_column"] = 1
    assert not passes_required_replay("prediction from observations", given, claimed)
