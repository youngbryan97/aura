"""Choose additional measurements and bind replies to the delivered questions."""

import json

import pytest

from core.cognition.observation_prediction import continue_observations, predict_from_observations
from core.cognition.worked_apart import passes_required_replay
from core.learning.procedure_induction import TaskInstance
from core.learning.separating_measurement import separating_measurement

REORDER = (
    "When the load is [1, 2], the echo is [1, 2]. When the load is [3, 4, 8], the echo is [3, 4, 8]. "
    "When the load is [9, 11], the echo is [9, 11]. When the load is [10], the echo is [10]. "
    "What is the echo when the load is [6, 1, 6]?"
)
MAGNITUDE = (
    "When the load is 5, the echo is 5. When the load is 2, the echo is 2. "
    "When the load is 8, the echo is 8. When the load is 11, the echo is 11. "
    "What is the echo when the load is -9?"
)
COUPLED = (
    "size=2, trim=2 -> echo=2. size=5, trim=5 -> echo=5. "
    "size=9, trim=9 -> echo=9. size=11, trim=11 -> echo=11. "
    "What is the echo when trim=13 and size=3?"
)
ORDERED = "(size, trim) -> echo: (5, 4) gave 10. (12, -1) gave 24. (0, 5) gave 0. (8, 7) gave 16. " \
          "What is the echo for trim=2 and size=-9?"


@pytest.mark.parametrize(("source", "candidate", "reading", "expected"), [
    (REORDER, [6, 6, 1], [1, 6], [1, 6]),
    (REORDER, [6, 6, 1], [1, 6, 6], [1, 6, 6]),
    (REORDER, [6, 6, 1], [6, 6, 1], [6, 1, 6]),
    (MAGNITUDE, -10, 10, 9),
    (MAGNITUDE, -10, -10, -9),
])
def test_the_observer_resolves_a_prediction_by_supplying_one_other_case(source, candidate, reading, expected):
    request = {"text": source}
    claim = predict_from_observations(request)
    proof = claim[3]
    assert proof["status"] == "unresolved" and "result" not in proof
    proposal = proof["proposed_observation"]
    assert proposal["inputs"] == [candidate] and proposal["worst_remaining_predictions"] == 1
    assert proposal["predictions"][0] != proposal["predictions"][1]
    assert len(set(proposal["execution_receipts"])) == 2 and f"load = {candidate}" in claim[2]
    assert passes_required_replay("prediction from observations", request, claim)
    measured = f"When the load is {candidate}, the echo is {reading}."
    combined = continue_observations(source, measured)
    answer = predict_from_observations({"text": combined})[3]
    assert answer["status"] == "proved" and answer["result"] == expected and answer["observations"] == 5
    assert continue_observations(source, measured + " Save it.") is None
    assert continue_observations(source, measured.replace("the load", "the weight")) is None
    proposal["inputs"][0] = [42]
    assert not passes_required_replay("prediction from observations", request, claim)


def test_candidate_inputs_must_leave_space_for_another_observation():
    rows = tuple(TaskInstance((i,), i) for i in range(23))
    assert separating_measurement(rows, (-3,), predictions=frozenset({-3, 3}), depth=2) is None


def test_a_reply_needs_the_actual_measurement_request_and_the_right_type():
    from core.cognition.observation_prediction import measurement_reply

    request = predict_from_observations({"text": MAGNITUDE})[2]
    assert measurement_reply(MAGNITUDE, request, 10)
    assert measurement_reply(MAGNITUDE, request.replace("-10", "-11"), 10) is None
    assert measurement_reply(MAGNITUDE, request, (10,)) is None
    assert measurement_reply(REORDER, request, 10) is None
    assert measurement_reply("Could you find 10 files?", request, 10) is None


def test_a_different_answer_or_a_cross_session_read_cannot_settle_the_question():
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes.chat_floor_analysis import _continued_prediction

    history = [stamp_runtime_payload({"session_id": "owner", "exchange_id": "one",
                                      "user": REORDER, "aura": "The echo is [901]."})]
    reading = "load=[6, 6, 1] -> echo=[1, 6]"
    assert _continued_prediction(history, reading, "someone else") is None
    assert _continued_prediction(history, "load=[6, 6, 2] -> echo=[1, 6]", "owner") is None
    notation, _ = _continued_prediction(history, reading, "owner")
    given = json.loads(notation)["inputs"]
    assert "[901]" not in given["text"] and predict_from_observations(given)[3]["result"] == [1, 6]


@pytest.mark.parametrize("words", [
    "around 10", "I think it was 10.", "She said 10", "I got [1] and [2].", "10?",
    "I got 10. Send it.", "It was 9 or 10.", "It was 2 minutes.", '“I got 10.”',
])
def test_a_mention_or_guess_cannot_supply_the_observation(words):
    from core.learning.prose_observations import reported_value

    assert reported_value(words) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "answer", "expected"), [
    (MAGNITUDE, "I got 10.", "9"), (MAGNITUDE, "-10", "-9"),
    (MAGNITUDE.replace("is -9?", "is minus nine?"), "I got ten.", "9"),
    (COUPLED, ("I got two.", "It was one."), "2"),
    (REORDER, "It was [1, 6].", "[1, 6]"), (REORDER, "[6, 6, 1]", "[6, 1, 6]"),
    (COUPLED, ("I got 2.", "It was 1."), "2"),
    (ORDERED, "I got 18.", "18"),
    (ORDERED, "I got -18.", "-18"),
])
async def test_a_fragment_binds_to_the_measurement_requested_in_the_delivered_reply(
    source, answer, expected, monkeypatch, tmp_path,
):
    from copy import deepcopy
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_floor_analysis

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    session = "probe-" + uuid4().hex
    assess = chat_floor_analysis._answered_measurement
    checked = []

    def verify(history, value, session, turn):
        result = assess(history, value, session, turn)
        if result:
            for key, substitute in (
                ("aura", "Give me a number."), ("user", source.replace("echo", "payment")),
                ("said_after", ["What is your age?"]), ("answer_provenance", {}),
                ("answer_incomplete", True), ("measurement_problem_sha256", "a" * 64),
                ("dialogue_binding", "0" * 64), ("delivery_turn_id", turn), ("session_id", "other"),
            ):
                altered = deepcopy(history)
                altered[-1][key] = substitute
                assert assess(altered, value, session, turn) is None
            if len(history) > 1 and source == COUPLED:
                assert assess(history[-1:], value, session, turn) is None
                assert assess(history[::-1], value, session, turn) is None
                for key, substitute in (("work_notices", ["report"]), ("answer_provenance", {}),
                                        ("dialogue_binding", "0" * 64), ("session_id", "elsewhere")):
                    altered = deepcopy(history)
                    altered[-2][key] = substitute
                    assert assess(altered, value, session, turn) is None
            checked.append(result)
        return result

    monkeypatch.setattr(chat_floor_analysis, "_answered_measurement", verify)
    responses = answer if isinstance(answer, tuple) else (answer,)
    for index, words in enumerate((source, *responses)):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex},
                                  client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=words, session_id=session), request, None, None)
        reply = json.loads(response.body)
        assert reply["live_turn_contract"]["model_generation_used"] is False
        if index < len(responses):
            assert reply["status"] == "native_problem_unresolved", reply
            assert reply["response"].endswith("observed value of echo?")
            if source == COUPLED:
                assert f"size = {(5, 2)[index]}, trim = 13" in reply["response"]
        else:
            assert len(checked) == len(responses) and reply["status"] == "native_problem_checked", reply
            assert f"yielded {expected}." in reply["response"]

    if source == MAGNITUDE and answer == "I got 10.":
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex},
                                  client=SimpleNamespace(host="test"))
        follow = chat.ChatRequest(message="What if the load were -12?", session_id=session)
        response = await chat.api_chat(follow, request, None, None)
        revised = json.loads(response.body)
        assert revised["status"] == "native_problem_checked" and "yielded 12." in revised["response"]
        assert not revised["live_turn_contract"]["model_generation_used"]

    if source == ORDERED and answer == "I got -18.":
        async def turn(words):
            request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex},
                                      client=SimpleNamespace(host="test"))
            response = await chat.api_chat(chat.ChatRequest(message=words, session_id=session), request, None, None)
            return json.loads(response.body)

        kept = await turn("Keep that rule.")
        assert kept["status"] == "native_problem_checked", kept
        assert "all 2 distinct check cases" in kept["response"]
        applied = await turn('Apply procedure for "echo" to size=-9 and trim=2.')
        assert "computes -18" in applied["response"]
        assert "outcome hasn't been observed" in applied["response"]
        assert not applied["live_turn_contract"]["model_generation_used"]
