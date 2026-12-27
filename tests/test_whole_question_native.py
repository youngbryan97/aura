"""The chat endpoint keeps the pure answer and replays it from the exact wording."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.cognition.native_problem import read_native_request
from core.cognition.whole_question_problem import work_whole_question
from core.cognition.worked_apart import passes_required_replay

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.asyncio
@pytest.mark.parametrize(("wording", "kind", "answer"), [
    ("The alphabet is vco. Sort these words alphabetically: co, o, v, vc", "letter order", "v, vc, co, o"),
    ("Bench to bay takes 27 minutes. Bench to rack takes 4 minutes. Rack to bay takes 5 minutes. "
     "Fastest route from bench to bay?", "routes through stated connections", "Bench → rack → bay takes 9 minutes"),
    ("Linen plus canvas is 31. Canvas is four thirds of linen. Linen is 3/4 of canvas. "
     "What is linen?", "exact quantity relations", "93/7"),
    ("After the dog barked, the phone buzzed. Before the dog barked, the door opened. "
     "What happened first?", "event precedences", "the door opened"),
    ('Rin told Sami, “The pump is quiet.” Sami saw that the pump was not quiet. Sami replied, “The pump is quiet.” '
     'Was Sami being sarcastic?', "attributed dialogue contrast", "An ironic reading is plausible."),
    ("A drawer contains 7 copper pins and 3 silver pins. We draw two pins at random without replacement, "
     "what is the probability of exactly one silver pin?", "counting samples from a stated inventory", "7/15"),
    ("Ari is free from 9am to noon. Dev is free from 10am to 1pm. Mina is free from 11am to 2pm. "
     "When can Ari, Dev and Mina meet?", "shared availability", "From 11 a.m. to noon."),
])
async def test_plain_chat_binds_and_delivers_one_replayed_answer(tmp_path, monkeypatch, wording, kind, answer):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **kwargs: SimpleNamespace(verdict=Verdict.APPROVE)))

    native = json.loads(read_native_request(wording))
    assert native["backend"] == "whole question reasoning" and native["inputs"]["text"] == wording
    replay = work_whole_question(native["inputs"])
    assert replay[-1]["reading"] == kind and answer in replay[1]
    assert passes_required_replay(native["backend"], native["inputs"], replay)
    assert not passes_required_replay(native["backend"], native["inputs"], (replay[0], "forged", *replay[2:]))
    assert not passes_required_replay(native["backend"], native["inputs"],
                                     (*replay[:3], {**replay[-1], "question_span": [0, 1]}))

    incoming = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
    response = await chat.api_chat(chat.ChatRequest(message=wording, session_id=uuid4().hex), incoming, None, None)
    payload = json.loads(response.body)
    assert payload["status"] == "native_problem_checked", payload
    assert answer in payload["response"] and payload["live_turn_contract"]["model_generation_used"] is False


def test_a_mixed_request_never_routes_its_unread_part_to_the_whole_question_worker():
    wording = "Amber plus jade is six. Amber is twice jade. What is jade? Also turn the camera on."
    assert read_native_request(wording) is None
