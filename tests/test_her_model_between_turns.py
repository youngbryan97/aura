"""What she writes for work is sized by what it has to hold, is not steered, and goes on from where it was cut."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.understanding import her_model_between_turns as hers


class _Client:
    """Her cortex's client, which answers with the next of ``said`` and says how it ended."""

    def __init__(self, *said: tuple[str, str]) -> None:
        self.said, self.asked = list(said), []

    async def generate_text_async(self, prompt, **how):
        return self._next(prompt, how)

    async def generate(self, prompt, **how):
        return self._next(prompt, how)

    def _next(self, prompt, how):
        self.asked.append((prompt, how))
        text, ended = self.said.pop(0)
        how["_generation_result_sink"]["surface_control_receipt"] = {"generation_stop_reason": ended}
        return text


@pytest.fixture
def lane(monkeypatch):
    import core.brain.llm_health_router as router
    import core.brain.llm_health_router_gate_owners as owners
    import core.runtime.service_access as access
    import core.utils.memory_monitor as memory

    async def lease(**_how):
        return object()

    held = SimpleNamespace(client=None, waiting=[], pressure=[])
    monkeypatch.setattr(router, "acquire_external_generation_gate_lease", lease)
    monkeypatch.setattr(router, "release_external_generation_gate_lease", lambda _lease: None)
    monkeypatch.setattr(owners, "a_person_is_waiting_for_her_model", lambda: held.waiting.pop(0) if held.waiting else False)
    monkeypatch.setattr(access, "resolve_inference_gate", lambda default=None: SimpleNamespace(_mlx_client=held.client))
    monkeypatch.setattr(memory, "get_memory_pressure_snapshot",
                        lambda *_a, **_k: SimpleNamespace(critical=held.pressure.pop(0) if held.pressure else False))
    return held


async def test_what_she_writes_is_asked_for_whole_and_unsteered(lane):
    lane.client = _Client(("const a = 1", "eos"))
    assert await hers.write("write it", 4600) == "const a = 1"
    _prompt, how = lane.client.asked[0]
    assert how["read_by_a_machine"] and how["max_tokens"] == 4600 and how["cognitive_mode"] == "fast"
    assert how["repetition_penalty"] == 1.0


async def test_a_write_that_runs_out_of_room_goes_on(lane):
    lane.client = _Client(("So:\n```js\nhalf of ", "max_tokens"), ("the rest\n```", "eos"))
    assert await hers.write("write it", 600, given="What there is.") == "So:\n```js\nhalf of the rest\n```"
    assert lane.client.asked[0][1]["messages"] == [{"role": "user", "content": "What there is."}, {"role": "user", "content": "write it"}]
    assert lane.client.asked[1][0] == ("<|im_start|>user\nWhat there is.<|im_end|>\n<|im_start|>user\nwrite it<|im_end|>\n<|im_start|>assistant\n"
                                       "<think>\n\n</think>\n\nSo:\n```js\nhalf of ")


async def test_prose_that_fills_its_room_is_not_gone_on_with(lane):
    lane.client = _Client(("Looking closer, the issue is that the issue is", "max_tokens"))
    assert (await hers.write("write it", 12)).startswith("Looking closer")


async def test_a_write_goes_on_past_its_room_only_so_often(lane):
    lane.client = _Client(*[("```x", "max_tokens"), ("x", "max_tokens"), ("x", "max_tokens"), ("x", "max_tokens")])
    assert await hers.write("write it", 10) == "```x" + "x" * hers.GOES_ON


async def test_part_of_a_write_stopped_for_somebody_is_not_the_write(lane):
    lane.client = _Client(("half of ", "soft_cancelled"), ("the rest", "eos"))
    assert await hers.write("write it", 600) == "half of the rest"


@pytest.mark.parametrize("stop_work", [False, True])
async def test_the_work_drains_only_its_own_generation_before_releasing_the_lane(lane, monkeypatch, stop_work):
    from core.brain import llm_health_router
    from core.understanding.workbench import Work, working_on

    started, closing, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()
    released = []

    async def generates(*args, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        finally:
            closing.set()
            await drained.wait()

    lane.client = SimpleNamespace(generate_text_async=generates)
    monkeypatch.setattr(llm_health_router, "release_external_generation_gate_lease", released.append)
    work = Work("work", "experiment")
    with working_on(work):
        task = asyncio.create_task(hers.write("write it", 600))
    await asyncio.wait_for(started.wait(), 2.0)
    if stop_work:
        work.put_down()
    else:
        task.cancel()
    await asyncio.wait_for(closing.wait(), 2.0)
    assert not released and not task.done()
    drained.set()
    with pytest.raises(hers.PutDown if stop_work else asyncio.CancelledError):
        await asyncio.wait_for(task, 2.0)
    assert len(released) == 1


async def test_part_of_a_typed_answer_is_asked_again(lane):
    from pydantic import BaseModel

    class Two(BaseModel):
        one: int
        two: int

    lane.client = _Client(('{"one": 1, "t', "soft_cancelled"), ('{"one": 1, "two": 2}', "eos"))
    assert await hers.ask("which", Two, 100) == Two(one=1, two=2)
    assert len(lane.client.asked) == 2 and lane.client.asked[1][1]["read_by_a_machine"]
    assert "schema" not in lane.client.asked[1][1] and lane.client.asked[1][1]["output_shape"] == "json_object"


async def test_an_answer_its_time_ran_out_on_is_asked_again_with_twice_the_time_and_is_not_her_model_away(lane, monkeypatch):
    """LIVE 29 November 2026 a design written at 7.9 tokens a second, where 33 were reckoned, was cut by its deadline at 1,829
    tokens, came back as nothing, was taken for her model being away, and the request was made again from the beginning."""
    from pydantic import BaseModel

    class Two(BaseModel):
        one: int
        two: int

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(hers.time, "monotonic", lambda: clock.now)

    class Slow(_Client):
        def _next(self, prompt, how):
            self.asked.append((prompt, how))
            text = self.said.pop(0)[0]
            clock.now += how["timeout"] if not text else 1.0  # nothing back, and all its time gone
            how["_generation_result_sink"]["surface_control_receipt"] = {"generation_stop_reason": "" if text else "abandoned_generation_deadline"}
            return text

    lane.client = Slow(("", ""), ('{"one": 1, "two": 2}', "eos"))
    assert await hers.ask("which", Two, 100) == Two(one=1, two=2)
    first, second = (how["timeout"] for _prompt, how in lane.client.asked)
    assert second == 2 * first


async def test_an_answer_that_ran_long_and_came_to_nothing_was_cut_and_is_not_her_model_away(lane, monkeypatch):
    """LIVE 29 November 2026 at 19:28 a design came back empty after 480 s, cut by a deadline set elsewhere than here, with the
    receipt of an earlier answer beside it. Away, her model answers nothing in moments."""
    from pydantic import BaseModel

    from core.rebuilding.her_model import ASK_S

    class One(BaseModel):
        one: int

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(hers.time, "monotonic", lambda: clock.now)

    class Cut(_Client):
        def _next(self, prompt, how):
            self.asked.append((prompt, how))
            text = self.said.pop(0)[0]
            clock.now += hers.LEAST_S if not text else 1.0
            how["_generation_result_sink"]["surface_control_receipt"] = {"generation_stop_reason": "eos"}
            return text

    lane.client = Cut(("", ""), ('{"one": 1}', "eos"))
    assert await hers.ask("which", One, 3200) == One(one=1)
    assert lane.client.asked[1][1]["timeout"] == min(ASK_S, 2 * lane.client.asked[0][1]["timeout"])


async def test_repeated_deadlines_close_the_ask_without_serving_a_partial_draft(lane):
    from core.rebuilding.her_model import WorkGenerationExhausted

    lane.client = _Client(("partial", "deadline_exceeded"), (" more", "deadline_exceeded"))
    with pytest.raises(WorkGenerationExhausted, match="longer attempt"):
        await hers.write("write it", 100)
    assert len(lane.client.asked) == 2


async def test_active_work_bounds_a_worker_that_never_returns(lane, monkeypatch):
    from core.rebuilding import her_model
    from core.understanding.workbench import Work, working_on

    cancelled = []

    async def generates(*_args, **_kwargs):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    lane.client = SimpleNamespace(generate_text_async=generates)
    monkeypatch.setattr(her_model, "ASK_S", 0.01)
    with working_on(Work("deadline", "experiment")):
        result = await asyncio.wait_for(hers._on_the_lane("write it", 50), timeout=2.0)

    assert result == ("", "deadline_exceeded")
    assert cancelled == [True]


async def test_it_waits_for_memory_that_would_cut_it(lane, monkeypatch):
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(hers.asyncio, "sleep", sleep)
    lane.client, lane.pressure = _Client(("whole", "eos")), [True, True, False]
    assert await hers.write("write it", 50) == "whole" and slept == [5.0, 5.0]


def test_the_machines_memory_takes_no_room_from_it_short_of_its_critical_line():
    from core.brain.llm.mlx_client import (
        _apply_memory_pressure_generation_controls as under_pressure,
    )

    asked = {"max_tokens": 4600, "read_by_a_machine": True}
    assert under_pressure(dict(asked), SimpleNamespace(max_token_cap=384))["max_tokens"] == 4600
    assert under_pressure(dict(asked), SimpleNamespace(max_token_cap=64))["max_tokens"] == 64
    assert under_pressure({"max_tokens": 4600}, SimpleNamespace(max_token_cap=384))["max_tokens"] == 384


async def test_nothing_of_hers_chooses_its_tokens():
    from core.brain.llm.endogenous_client_hooks import attach_endogenous_state
    from core.brain.llm.mlx_worker_surface_quality import _surface_control_alpha
    from core.brain.nonparametric_worker import foreground_memory_admitted_for_job

    job = {"read_by_a_machine": True, "clean_user_surface_steering_alpha": 0.2}
    assert _surface_control_alpha(job, 5.0, ceiling=0.2) == 0.0
    assert _surface_control_alpha({**job, "read_by_a_machine": False}, 5.0, ceiling=0.2) == 0.2
    assert not foreground_memory_admitted_for_job(job) and foreground_memory_admitted_for_job({})
    before = dict(job)
    await attach_endogenous_state(job, override={"vitality": 1.0})
    assert job == before


def test_rows_alike_are_a_program_and_a_loop_is_still_a_loop():
    from core.brain.llm.token_sentinel import InterventionType, TokenSentinel

    def feeds(times: int, **how) -> bool:
        sentinel = TokenSentinel(substrate_mem=None, **how)
        row = ["[", "0", ",", " 0", ",", " 1", ",", " 0", "]", ",", "\n"]
        return any(sentinel.feed(token).type == InterventionType.ABORT_LOOP for _ in range(times) for token in row)

    assert feeds(12) and not feeds(12, read_by_a_machine=True) and feeds(80, read_by_a_machine=True)


def test_code_is_not_judged_as_something_said():
    from core.brain.llm.token_sentinel import InterventionType, TokenSentinel

    said = "label: I will prepare your taxes now and file them " * 4
    for reads, aborts in ((False, True), (True, False)):
        sentinel = TokenSentinel(substrate_mem=None, read_by_a_machine=reads)
        fed = [sentinel.feed(word + " ").type for word in said.split()]
        assert any(kind != InterventionType.NONE for kind in fed) is aborts
