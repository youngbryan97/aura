"""Someone who asks a hard question may say how long they will wait, and every clock in the turn then holds that.

Her model's thinking on a hard question runs to 26,000 tokens (LIVE 21 December 2026, 40 questions of BBEH: half took
more than 13,963). A turn ended at 480 seconds and 8,192 tokens whoever was asking, and her thinking was held to half of
what was left, so she answered such questions before she had worked them out.
"""
from __future__ import annotations

import asyncio
import types

import pytest
from pydantic import ValidationError

from core.brain.inference_gate import InferenceGate
from core.brain.llm import mlx_worker, thinking_reserve
from core.runtime import response_policy
from core.runtime.the_turn_clock import ask_the_turn_for, close_the_turn_clock, open_a_turn_clock
from interface.routes.chat import ChatRequest

NAME = "Aura-Test-27B-persona"
ORDINARY = response_policy.USER_FACING_COMPLETION_DEADLINE_MAX_S


@pytest.fixture(autouse=True)
def _nothing_carried_between_tests():
    response_policy.the_asker_will_wait(None)
    thinking_reserve.forget()
    yield
    response_policy.the_asker_will_wait(None)
    close_the_turn_clock()
    thinking_reserve.forget()


def _limits():
    lane = types.SimpleNamespace(name="foreground_extended", max_input_tokens=24_576, max_output_tokens=8_192)
    return types.SimpleNamespace(qualified=True, served_context_tokens=32_768, profile_sha256="0" * 64,
                                 prefill_chunk_tokens=1_024, lane=lambda name: lane)


def test_the_request_says_it_and_what_is_said_is_bounded() -> None:
    assert ChatRequest(message="q").will_wait_s is None
    assert ChatRequest(message="q", will_wait_s=1800).will_wait_s == 1800
    for refused in (5, 1e9, -1):
        with pytest.raises(ValidationError):
            ChatRequest(message="q", will_wait_s=refused)


def test_every_clock_in_the_turn_reads_the_one_ceiling() -> None:
    clock = open_a_turn_clock(100.0)
    ask_the_turn_for(9000.0, "greedy")
    assert clock.budget() == ORDINARY, "nobody said they would wait"
    response_policy.the_asker_will_wait(1800)
    ask_the_turn_for(9000.0, "greedy")
    assert clock.budget() == 1800.0
    assert response_policy.most_a_turn_may_take(0.2) == 1800.0


def test_the_wait_is_this_turns_alone() -> None:
    async def turn(seconds: float | None) -> float:
        response_policy.the_asker_will_wait(seconds)
        await asyncio.sleep(0)
        return response_policy.most_a_turn_may_take()

    async def both() -> list[float]:
        return list(await asyncio.gather(turn(1800), turn(None)))

    assert asyncio.run(both()) == [1800.0, ORDINARY]


def test_the_answer_clock_is_the_wait_and_not_a_forecast_of_it() -> None:
    def clock() -> tuple[float, float]:
        return InferenceGate._generate_with_metadata_sink_part_26(100.0, 1, 130.0, 20.0, 700, 1_212, 512, 60.0)

    assert clock()[1] == 130.0, "an ordinary turn gets what it is forecast to need"
    response_policy.the_asker_will_wait(1800)
    primary, whole = clock()
    assert whole == pytest.approx(1800.0, abs=1.0) and 0 < 1800.0 - primary < 60.0


class _Clock:
    """The machine's clock, moved by hand."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now


def test_a_second_answer_has_what_the_first_left_of_their_wait(monkeypatch) -> None:
    """LIVE 23 December 2026: 2,400 s were named, the first answer took 1,320 s and was sent back, the second was given 2,400 s
    again, and it was finished at 2,752 s with nobody there."""
    clock = _Clock()
    monkeypatch.setattr(response_policy, "time", clock)
    assert response_policy.what_is_left_of_their_wait() is None and not response_policy.another_would_outlast_them(clock.now)
    response_policy.the_asker_will_wait(2400)
    began = clock.now
    clock.now += 900.0
    assert InferenceGate._generate_with_metadata_sink_part_26(100.0, 1, 130.0, 20.0, 700, 1_212, 512, 60.0)[1] == 1500.0
    assert not response_policy.another_would_outlast_them(began), "another 900 s fit in the 1,500 s left"
    assert InferenceGate._foreground_retry_schedule(900.0, 1500.0) == (2.0,)
    clock.now += 420.0
    assert response_policy.what_is_left_of_their_wait() == 1080.0
    assert response_policy.another_would_outlast_them(began), "another 1,320 s do not fit in 1,080 s"
    assert InferenceGate._foreground_retry_schedule(1320.0, 1500.0) == ()
    assert response_policy.how_long_the_asker_waits() == response_policy.most_a_turn_may_take() == 2400.0
    clock.now += 5_000.0
    primary, whole = InferenceGate._generate_with_metadata_sink_part_26(100.0, 1, 130.0, 20.0, 700, 1_212, 512, 60.0)
    assert 0 < primary < whole < 15.0, "a wait that is over leaves a moment to say so, and no more"


@pytest.mark.asyncio
@pytest.mark.parametrize(("left", "tries"), [(100.0, 1), (5_000.0, 2)])
async def test_a_draft_fit_to_serve_stands_where_another_would_outlast_them(monkeypatch, left, tries) -> None:
    from core.providers import engine_connection_pool
    from interface.routes import chat
    from tests.chat_lane_support import patch_chat_lane

    asked = "Name one use of a wool blanket, in exactly two sentences."
    drafts = ["A wool blanket keeps you warm in bed.",
              "A wool blanket keeps you warm in bed. It also smothers a small fire."]
    clock = _Clock()

    class _Engine:
        calls = 0

        async def think(self, *_args, **_kwargs):
            clock.now += 300.0
            self.calls += 1
            return types.SimpleNamespace(content=drafts[min(self.calls, 2) - 1], metadata={})

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async def nobody_spoke_before(*_args, **_kwargs):
        return []

    engine, trace = _Engine(), {}
    monkeypatch.setattr(response_policy, "time", clock)
    monkeypatch.setattr(engine_connection_pool, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed", lambda **_kwargs: (True, "test_ready"))
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", nobody_spoke_before)
    monkeypatch.setattr(chat.ServiceContainer, "get",
                        staticmethod(lambda name, default=None: engine if name == "cognitive_engine" else default))
    # What the chat module reads for the start of the turn is the clock the wait is kept on.
    monkeypatch.setattr(response_policy, "another_would_outlast_them",
                        lambda _began: (response_policy.what_is_left_of_their_wait() or 0.0) < 300.0)
    response_policy.the_asker_will_wait(300.0 + left)
    reply = await chat._run_cognitive_engine_chat_turn(
        asked, visible_user_message=asked, origin="user", timeout_s=60.0, lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui", require_engine=True, turn_trace=trace)
    assert engine.calls == tries, trace
    if tries == 1:
        assert not reply and trace["repair_retry_budget_exhausted"] is True
        assert chat._servable_draft_or_none("", asked) == drafts[0], "and the draft is what the last exit serves"
    else:
        assert reply == drafts[1]


@pytest.mark.parametrize(("waits", "needed", "given", "answers", "to_be_set"), [
    (None, 60.0, None, True, False),   # an ordinary turn whose clock is long enough
    (None, 130.0, None, True, True),   # and one whose clock is not
    (2400, 60.0, None, True, True),    # they said how long they will wait: a plain request has that clock too
    (2400, 60.0, None, False, False),  # a call of her own inside the turn keeps the clock it was given
    (2400, 60.0, 90.0, True, False),   # the world gives this answer 90 seconds
    (50, 60.0, None, True, False),     # and a wait shorter than the clock takes nothing away
])
def test_the_wait_they_named_is_the_clock_of_a_plain_request_too(waits, needed, given, answers, to_be_set) -> None:
    response_policy.the_asker_will_wait(waits)
    assert InferenceGate._the_clock_is_to_be_set(needed, 103.0, {"answer_within_s": given}, answers_somebody=answers) is to_be_set


@pytest.mark.asyncio
@pytest.mark.parametrize(("owes_an_answer", "waits", "least", "most"), [
    (True, 2400, 2_300.0, 2_400.0),   # her reply at the desktop, to somebody who said how long they will wait
    (True, None, 0.0, 200.0),         # to somebody who did not
    (False, 2400, 0.0, 200.0),        # a call of her own on the way to it
])
async def test_the_wait_reaches_a_plain_reply_asked_for_the_way_the_desktop_asks(monkeypatch, owes_an_answer, waits, least, most) -> None:
    from core.brain.llm_health_router import HealthAwareLLMRouter
    from tests.test_her_reply_through_think_is_chat import carried_by_think

    said = "Where is Dunbar, and what do the boats do there?"
    held = await carried_by_think(HealthAwareLLMRouter, said, origin="desktop_quick_user", foreground_request=True, prefer_tier="primary",
                                  messages=[{"role": "user", "content": said}], semantic_completion_contract=owes_an_answer)
    assert held["internal_inference"] is True, "what think carries is marked as a call of her own"
    seen: list[float] = []

    class _Client:
        async def generate_text_async(self, prompt, **kwargs):
            seen.append(kwargs["deadline"].remaining)
            return "Dunbar is on the coast east of Edinburgh, and its boats go out for crab and lobster."

    monkeypatch.setattr(InferenceGate, "_model_now_serving", lambda *_a, **_k: NAME)
    for _ in range(12):
        thinking_reserve.record_decode_rate(generated_tokens=1000, elapsed_s=20.0, model=NAME)
    gate = InferenceGate()
    gate._mlx_client = _Client()
    response_policy.the_asker_will_wait(waits)
    await gate.generate(said, context={**held, "visible_user_message": said, "protected_foreground_lane": True,
                                       "allow_mesh_cognition": False, "max_tokens": 512})
    assert seen and least < seen[0] <= most


def test_her_thinking_may_use_the_window_that_was_measured(monkeypatch) -> None:
    monkeypatch.setattr(mlx_worker, "_qualified_serving_limits_for_model", lambda path: _limits())
    monkeypatch.setattr(mlx_worker, "_seconds_left_on", lambda job: 3000.0)
    for _ in range(12):
        thinking_reserve.record_decode_rate(generated_tokens=1000, elapsed_s=50.0, model=NAME)
    tokenizer = types.SimpleNamespace(encode=lambda text: [0] * 1_000)
    assert mlx_worker._window_left_for({}, NAME, "a prompt", tokenizer) == 0
    left = mlx_worker._window_left_for({"the_asker_waits": True}, NAME, "a prompt", tokenizer)
    assert 31_000 < left < 32_768 - 1_000
    channel, room = mlx_worker._channel_and_room({"the_asker_waits": True}, 1_024, NAME, left)
    assert room == left and channel == left - 1_024
    assert mlx_worker._serving_lane_output_cap(NAME, "foreground_extended", room, left) == left
    assert mlx_worker._serving_lane_output_cap(NAME, "foreground_extended", room) == 8_192


def test_a_clock_that_cannot_pay_for_the_window_bounds_the_thinking(monkeypatch) -> None:
    monkeypatch.setattr(mlx_worker, "_seconds_left_on", lambda job: 500.0)
    for _ in range(12):
        thinking_reserve.record_decode_rate(generated_tokens=1000, elapsed_s=50.0, model=NAME)
    channel, room = mlx_worker._channel_and_room({"the_asker_waits": True}, 1_024, NAME, 31_000)
    assert 5_000 < room <= 10_000 and channel == room - 1_024


def test_the_thinking_has_what_the_answer_did_not_ask_for() -> None:
    assert mlx_worker._private_stream_allowance({}, 8_192, 7_626, 1_024) == 7_168
    assert mlx_worker._private_stream_allowance({}, 8_192, 7_626, 8_000) == 4_096, "never less than half, as before"
    assert mlx_worker._private_stream_allowance({"semantic_output_token_cap": 128}, 192, 1_158, 64) == 64


def test_what_a_model_was_measured_at_is_found_by_its_name_or_its_path() -> None:
    path = f"/somewhere/models/{NAME}"
    for spent in (7_626,) * 12:
        thinking_reserve.record_reasoning_cost(reasoning_chars=spent, surface_chars=0, generated_tokens=spent, model=path)
    assert thinking_reserve.reserve_tokens(NAME) == thinking_reserve.reserve_tokens(path) > 6_000
    assert thinking_reserve.reserve_tokens("Another-27B") != thinking_reserve.reserve_tokens(NAME)


@pytest.mark.parametrize(("foreground", "seconds", "told"), [(True, 1800, True), (True, None, False), (False, 1800, False)])
def test_the_job_her_worker_is_sent_says_that_the_asker_waits(monkeypatch, foreground, seconds, told) -> None:
    from core.brain.llm import mlx_client

    class _BuiltError(Exception):
        pass

    async def stop_here(req, *_args, **_kwargs):
        raise _BuiltError

    monkeypatch.setattr(mlx_client, "attach_endogenous_state", stop_here)
    response_policy.the_asker_will_wait(seconds)
    job: dict = {"stop_sequences": []}
    # The call has taken foreground_request out of its arguments by the time the job is built.
    with pytest.raises(_BuiltError):
        asyncio.run(mlx_client.MLXLocalClient._generate_inner_whether_somebody_waiting(
            types.SimpleNamespace(model_path=NAME), None, foreground, {}, False, job))
    assert job["the_asker_waits"] is told
