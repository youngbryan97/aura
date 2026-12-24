"""Ground an ordinary forecast in the supplied named objects."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.cognition.observation_prediction import (
    continue_observations,
    is_observation_note,
    predict_from_observations,
    prediction_from_notes,
    procedure_examples_from_prediction,
    read_observation_prediction,
)

OBSERVATIONS = (
    "When tags are [pine, pine, fir], tally is 2.",
    "tally was 1 when tags were [trail, rock, sky].",
    "tags=[cerulean, cerulean, purple, cerulean] -> tally=3.",
    "tags=[torch, dune, sand, dune] -> tally=1.",
)
QUESTION = 'If the tags are [when, "unit 7", when, "unit 7", when], what would the tally be?'


def test_one_ordinary_question_produces_a_source_bound_prediction():
    source = "\n".join((*OBSERVATIONS, QUESTION))
    read = read_observation_prediction(source)
    assert read == {"text": source}
    _, prediction, detail, proof = predict_from_observations(read)
    assert prediction == "3" and proof["result"] == 3
    assert "2 separate checks" in detail and "prediction" in detail
    assert proof["status"] == "proved" and proof["rule_receipt"] and proof["forecast_receipt"]
    examples = procedure_examples_from_prediction(source)
    assert len(examples["support"]) == len(examples["checks"]) == 2
    assert "when" not in examples["object_names"] and "unit 7" not in examples["object_names"]
    changed = source.replace("purple", "green")
    _, _, _, new_proof = predict_from_observations({"text": changed})
    assert new_proof["result"] == 3 and new_proof["rule_receipt"] != proof["rule_receipt"]


def test_notes_replay_and_contradictory_observations_refute_the_fitted_rule():
    assert all(map(is_observation_note, OBSERVATIONS))
    read = prediction_from_notes(OBSERVATIONS, QUESTION)
    assert predict_from_observations(read)[3]["result"] == 3
    contradicted = OBSERVATIONS[:3] + (OBSERVATIONS[-1].removesuffix("1.") + "2.",)
    _, _, detail, evidence = predict_from_observations(prediction_from_notes(contradicted, QUESTION))
    assert "refute" in detail and "result" not in evidence


def test_complete_lines_with_a_spoken_opening_need_no_written_periods():
    source = "Okay, " + "\n".join((*(line.removesuffix(".") for line in OBSERVATIONS), QUESTION))
    read = read_observation_prediction(source)
    assert predict_from_observations(read)[3]["result"] == 3


def test_source_words_cannot_make_a_past_or_wrong_outcome_eligible_for_forecast():
    for question in (
        QUESTION.replace("would the tally be", "was the tally"),
        QUESTION.replace("tally", "volume"),
        QUESTION.replace("tally be?", "tally be? Send the value too."),
    ):
        assert read_observation_prediction(" ".join((*OBSERVATIONS, question))) is None


def test_short_list_revision_preserves_the_checked_rows_and_requires_the_prior_result():
    source = " ".join((*OBSERVATIONS, QUESTION))
    revised = "What if tags were [birch, flint, ash, ash]?"
    assert continue_observations(source, revised) is None
    question = continue_observations(source, revised, allow_input_revision=True)
    assert procedure_examples_from_prediction(question) == procedure_examples_from_prediction(source)
    assert predict_from_observations({"text": question})[3]["result"] == 1
    assert continue_observations(source, "Same with tally=[oak, ash]", allow_input_revision=True) is None
    assert continue_observations(source, "What if tags were 7?", allow_input_revision=True) is None


@pytest.mark.asyncio
async def test_owner_route_answers_and_keeps_a_rule_from_an_ordinary_question(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def send(words, session):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id=session)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert reply["status"] == "native_problem_checked", reply
        assert not reply["live_turn_contract"]["model_generation_used"]
        return reply["response"]

    session = "forecast-" + uuid4().hex
    answer = await send("\n".join((*OBSERVATIONS, QUESTION)), session)
    assert "yielded 3" in answer
    retry = await send("What if tags were [birch, flint, ash, ash]?", session)
    assert "yielded 1" in retry
    kept = await send("Keep that rule.", session)
    assert "2 distinct check cases" in kept
    fresh = await send("What would the tally be if tags are [ash, ash, oak]?", session + "-fresh")
    assert "computes 2" in fresh
