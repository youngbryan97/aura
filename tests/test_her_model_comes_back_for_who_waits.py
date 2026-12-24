"""Her model stopped in the middle of an answer is waited for, and asked again, where the asker said they would wait.

LIVE 24 December 2026: other work on the machine took its memory for two seconds, and her model was stopped to keep it safe. The
question she was on got nothing after 13 s, and the next one went to the smallest model on the disk while hers was loading. Both
had come with a wait of 40 minutes.
"""
from __future__ import annotations

import pytest

from core.brain import inference_gate
from core.brain.inference_gate import InferenceGate
from core.runtime import response_policy
from tests.test_inference_gate_tiering import _SequenceRecordingClient

COLD = {"state": "cold", "last_ready_at": 5.0, "conversation_ready": False, "readiness_blockers": ["worker_not_ready"]}
READY = {"state": "ready", "last_ready_at": 9.0, "conversation_ready": True, "readiness_blockers": []}
ASKED = "Work out what objective a careful lighthouse keeper should pursue at night, and when the keeper should stop."
ANSWER = "The keeper should hold the lamp lit from dusk, log each hour it burned, and stop once full daylight has made it needless."


@pytest.fixture(autouse=True)
def _nobody_waiting():
    response_policy.the_asker_will_wait(None)
    yield
    response_policy.the_asker_will_wait(None)


@pytest.fixture
def gate(monkeypatch):
    made = InferenceGate()
    made.lane, made.brought_back = dict(COLD), []

    async def comes_back(timeout=None):  # noqa: ASYNC109 - the gate's own signature
        made.brought_back.append(timeout)
        made.lane = dict(READY)
        return made.lane

    monkeypatch.setattr(made, "get_conversation_status", lambda: made.lane)
    monkeypatch.setattr(made, "ensure_foreground_ready", comes_back)
    return made


def test_a_reload_is_waited_for_as_long_as_a_first_load_may_take() -> None:
    limit = InferenceGate.__new__(InferenceGate)._foreground_warmup_timeout
    assert limit(COLD, 206.0) == 15.0, "nobody said they would wait"
    response_policy.the_asker_will_wait(2400)
    assert limit(COLD, 206.0) == 206.0 and limit(COLD, 90.0) == 180.0
    response_policy.the_asker_will_wait(60)
    assert 15.0 < limit(COLD, 206.0) <= 60.0, "no longer than they have"
    response_policy.the_asker_will_wait(5)
    assert limit(COLD, 206.0) == 15.0


async def test_the_lane_is_brought_back_only_for_who_waits(gate) -> None:
    assert (await gate._lane_for_another_try())["state"] == "cold" and gate.brought_back == []
    response_policy.the_asker_will_wait(2400)
    assert (await gate._lane_for_another_try())["state"] == "ready" and 2390 < gate.brought_back[0] <= 2400
    await gate._lane_for_another_try()
    assert len(gate.brought_back) == 1, "a lane that is up is waited for by nobody"


@pytest.mark.parametrize("why", [TimeoutError(), RuntimeError("foreground_warmup_deferred:memory_pressure")])
async def test_a_model_that_stays_away_leaves_the_turn_as_it_was(gate, monkeypatch, why) -> None:
    async def stays_away(timeout=None):  # noqa: ASYNC109 - the gate's own signature
        raise why

    monkeypatch.setattr(gate, "ensure_foreground_ready", stays_away)
    response_policy.the_asker_will_wait(2400)
    assert (await gate._lane_for_another_try())["state"] == "cold"


@pytest.mark.parametrize("wait, asked, given", [(2400, 2, ANSWER), (None, 1, None)])
async def test_an_answer_stopped_part_way_is_begun_again(gate, monkeypatch, wait, asked, given) -> None:
    client, gate.lane = _SequenceRecordingClient([None, ANSWER]), dict(READY)
    answers, gate._mlx_client = client.generate_text_async, client

    async def stopped_the_first_time(prompt, **kwargs):
        said = await answers(prompt, **kwargs)
        if said is None:
            gate.lane = dict(COLD)
        return said

    monkeypatch.setattr(client, "generate_text_async", stopped_the_first_time)
    monkeypatch.setattr(inference_gate.asyncio, "sleep", _at_once)
    response_policy.the_asker_will_wait(wait)
    said = await gate.generate(ASKED, context={"origin": "api", "prefer_tier": "primary", "history": [], "own_lane_required": True})
    assert len(client.kwargs) == asked and (said or None) == given


async def _at_once(_seconds, result=None):
    return result
