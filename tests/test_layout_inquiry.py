"""Recover an unknown convention without inspecting checks to pick a reading."""
import json

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.observation_prediction import (
    predict_from_observations,
    read_observation_prediction,
)
from core.cognition.worked_apart import passes_required_replay
from core.learning.observed_procedure import read_procedure_examples
from core.learning.ordered_observations import complete_layout, layout_gap

NOTES = (
    "b=two, a=four -> c=two (2 | 2 | 4). b=3, a=6 -> c=3 (3 | 3 | 6). "
    "(5 | -4 | 1). (-7 | 10 | 3)."
)
QUERY = " What is c when a=9 and b=4?"
SOURCE = NOTES + QUERY
EVENT = "b=5, a=eight -> c=three (5 | three | 8)"


def test_one_new_pair_distinguishes_slots_without_exposing_checks():
    assert read_observation_prediction(SOURCE) is None
    request = json.loads(read_native_request(SOURCE))
    claim = predict_from_observations(request["inputs"])
    assert claim[3]["status"] == "unresolved" and "result" not in claim[3]
    gap = claim[3]["proposed_layout"]
    assert gap["groups"] == [{"slots": ["1", "2"], "roles": ["b", "c"]}]
    assert passes_required_replay(request["backend"], request["inputs"], claim)
    gap["groups"][0]["roles"].reverse()
    assert not passes_required_replay(request["backend"], request["inputs"], claim)
    # A later report that would distinguish them still cannot select a mapping.
    exposed = SOURCE.replace("(5 |", "a=1, b=5 -> c=-4 (5 |")
    assert layout_gap(exposed).question() == claim[2]
    assert complete_layout(SOURCE, claim[2] + " ", EVENT) is None
    combined = complete_layout(SOURCE, claim[2], EVENT)
    assert EVENT in combined and combined.endswith(QUERY)
    prediction = predict_from_observations({"text": combined})
    assert prediction[3]["result"] == 5
    assert passes_required_replay(request["backend"], {"text": combined}, prediction)
    examples, _ = read_procedure_examples(combined.removesuffix(QUERY))
    assert examples["checks"] == [{"inputs": [1, 5], "output": -4}, {"inputs": [3, -7], "output": 10}]
    assert len(examples["support"]) == 3
    assert complete_layout(exposed, claim[2], EVENT.replace("5 | three", "three | 5")) is None


def test_named_slots_keep_their_identity_when_the_witness_reorders_them():
    source = ("b=2, a=4 -> c=2 (m=2, j=2, r=4). b=3, a=6 -> c=3 (r=6, j=3, m=3). "
              "(j=-4, m=5, r=1). (r=3, m=-7, j=10)." + QUERY)
    question = layout_gap(source).question()
    assert "m and j" in question
    combined = complete_layout(source, question, "When a was 8 and b was 5, c was 3 (r=8, j=3, m=5).")
    assert predict_from_observations({"text": combined})[3]["result"] == 5


@pytest.mark.parametrize("answer", [
    "5", "(5 | 3 | 8)", "b=5, a=8 -> c=3", EVENT + ". " + EVENT, EVENT + ". Send that.",
    "b=4, a=8 -> c=4 (4 | 4 | 8)", "b=3, a=6 -> c=3 (3 | 3 | 6)",
    EVENT.replace("c=", "d="), EVENT.replace(" | ", ", "), "She said “" + EVENT + "”",
    EVENT.replace("| 8", "| 18"),
])
def test_incomplete_inconsistent_and_quoted_replies_do_not_complete_the_layout(answer):
    assert complete_layout(SOURCE, layout_gap(SOURCE).question(), answer) is None


@pytest.mark.parametrize("text", [
    SOURCE.replace("3 | 3 | 6", "3 | 3 | 5"), SOURCE.replace("3 | 3 | 6", "3 | 6 | 6"),
    SOURCE.replace("What is c", "What is d"), SOURCE.replace("a=9", "a=9 or 2"),
    SOURCE.replace("What is", "Send this. What is"), SOURCE.replace("(-7 |", "(a |"),
])
def test_a_contradiction_or_unreadable_clause_is_not_an_inquiry(text):
    assert layout_gap(text) is None


@pytest.mark.asyncio
async def test_owner_route_requires_the_delivered_inquiry_to_take_a_new_witness(tmp_path, monkeypatch):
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
    session = "notation-" + uuid4().hex
    carry = chat_floor_analysis._continued_prediction
    checked = []

    def inspect(history, words, scope):
        result = carry(history, words, scope)
        if words == EVENT and result:
            for key, value in (
                ("aura", "Which one?"), ("user", SOURCE.replace("a=9", "a=5")),
                ("measurement_problem_sha256", "a" * 64), ("answer_provenance", {}),
                ("session_id", "other"), ("dialogue_binding", "0" * 64), ("work_notices", ["report"]),
                ("answer_incomplete", True), ("said_after", ["Another question?"]),
            ):
                altered = deepcopy(history)
                altered[-1][key] = value
                assert carry(altered, words, scope) is None
            checked.append(result)
        return result

    monkeypatch.setattr(chat_floor_analysis, "_continued_prediction", inspect)
    for words, status, expected in [
        (SOURCE, "unresolved", layout_gap(SOURCE).question()),
        (EVENT, "checked", "yielded 5."),
        ("What if b were minus two?", "checked", "yielded 11."),
    ]:
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        reply = json.loads((await chat.api_chat(chat.ChatRequest(message=words, session_id=session),
                                               request, None, None)).body)
        assert reply["status"] == "native_problem_" + status, reply
        assert expected in reply["response"]
        assert not reply["live_turn_contract"]["model_generation_used"]
    assert len(checked) == 1
