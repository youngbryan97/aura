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
    ("Reserve plus buffer is at most twelve. Reserve is at least seven. Must buffer be at most five?",
     "exact linear bounds", "Yes."),
    ("The sum of intake and reserve is ten. The product of intake and reserve is sixteen. "
     "What is the sum of the squares of intake and reserve?", "polynomial consequences", "68"),
    ("If $p+q=12$ and $pq=27$, what is $p^3+q^3$?", "polynomial consequences", "756"),
    ("If $p+q=7$ and $pq=1$, what is $p^3+q^3$?", "polynomial consequences", "322"),
    (r"If $p+q=9$ and $pq=14$, what is $\frac{p^2+q^2}{pq}$?", "polynomial consequences", "53/14"),
    ("After the dog barked, the phone buzzed. Before the dog barked, the door opened. "
     "What happened first?", "event precedences", "the door opened"),
    ("R is equidistant from (0,0) and (6,0). What is the x-coordinate of R?",
     "planar coordinate relationships", "3"),
    ("How many binary strings of length 8 contain no 11?", "counting constrained sequences", "55"),
    ('Each sequence contains six symbols. The only symbols are "ABC". '
     'How many sequences begin with "B" and end with "C"?', "counting constrained sequences", "81"),
    ("A fair coin is tossed five times. What is the probability of getting exactly three heads?",
     "counting constrained sequences", "5/16"),
    ('Rin told Sami, “The pump is quiet.” Sami saw that the pump was not quiet. Sami replied, “The pump is quiet.” '
     'What supports a sarcastic reading of Sami’s reply?', "attributed dialogue contrast", "An ironic reading is plausible."),
    ("A drawer contains 7 copper pins and 3 silver pins. We draw two pins at random without replacement, "
     "what is the probability of exactly one silver pin?", "counting samples from a stated inventory", "7/15"),
    ("Ari is free from 9am to noon. Dev is free from 10am to 1pm. Mina is free from 11am to 2pm. "
     "When can Ari, Dev and Mina meet?", "shared availability", "From 11 a.m. to noon."),
    ("Find a one-hour meeting for Maya and Jun on Monday or Tuesday between 9:00 and 13:00. "
     "Maya is free on Monday and Tuesday from 10:00 to 12:00. Jun is free on Monday and Tuesday from 11:00 to 13:00.",
     "shared availability", "Monday, 11:00 - 12:00."),
    ('Nola restored “Red Room”. Lev painted “Red Room”. Lev painted “Lantern”. '
     'What did Nola restore and Lev paint?', "joining stated relationships", "Red Room"),
    ('Mira painted “Kite”. Jon framed “Kite”. Leon painted “Wind”. Sora painted “Stone”. Lee framed “Stone”. '
     'Mira is a vorlin. Leon is not a vorlin. Would Sora be a vorlin?',
     "inducing a relation from examples", "includes Sora"),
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


@pytest.mark.parametrize("wording", [
    "The sum of reed and rope is 16. What is reed?",
    "The siren sounded before the operator left. The panel lit before the operator left. What happened first?",
    'Rin told Sami, “The lift is clean.” Sami saw that the lift was not clean. Sami replied, “The lift is clean.” '
    'Was Sami being sarcastic?',
])
def test_a_proved_limitation_does_not_count_as_an_answer_to_the_unresolved_question(wording):
    result = work_whole_question({"text": wording})
    assert result[-1]["status"] == "unresolved"
    assert passes_required_replay("whole question reasoning", {"text": wording}, result)


@pytest.mark.asyncio
async def test_the_resident_worker_discards_a_late_result_and_drains_the_read(monkeypatch):
    import asyncio
    from threading import Event

    from core.cognition import whole_question_problem as module

    loop = asyncio.get_running_loop()
    started, released, drained = asyncio.Event(), Event(), Event()

    def worker(given):
        loop.call_soon_threadsafe(started.set)
        assert released.wait(5)
        drained.set()
        return ("?", "late", "finished late", {"status": "proved"})

    monkeypatch.setattr(module, "work_whole_question", worker)
    task = asyncio.create_task(module.replay_with_resident_reader({"text": "question"}, within_s=0.01))
    try:
        await asyncio.wait_for(started.wait(), 5)
        await asyncio.sleep(0.03)
        assert not task.done() and not drained.is_set()
    finally:
        released.set()
    with pytest.raises(TimeoutError):
        await task
    assert drained.is_set()
