"""Her eyes and her image model are let go when nothing has used them for a while, as her language models are.

LIVE 30 November 2026 both stayed until she was closed. With them she was past four fifths of the memory she may have,
which puts off all she does in the background, and nothing gave any back: she did nothing on her own time for five
hours. No model is loaded here, and no worker is started.
"""
from __future__ import annotations

import asyncio
import gc
from types import SimpleNamespace

import pytest

from core.brain.llm import mlx_vision_client, models_let_go_when_idle
from core.brain.llm.mlx_client import scavenge_idle_model_vram
from core.brain.llm.mlx_vision_client import MLXVisionClient
from core.skills import image_gen

pytestmark = pytest.mark.unit

PRESSURE_S, HARD_S = 90.0, 900.0
HOW_LONG = {"pressure_idle_s": PRESSURE_S, "hard_idle_s": HARD_S}


@pytest.fixture
def clock(monkeypatch):
    """The time, and whether memory is wanted."""
    made = SimpleNamespace(now=10_000.0, wanted=False)
    for where in (mlx_vision_client, image_gen):
        monkeypatch.setattr(where, "monotonic_time", lambda: made.now)
    monkeypatch.setattr(models_let_go_when_idle, "memory_is_wanted", lambda: made.wanted)
    return made


@pytest.fixture
def eyes(clock, monkeypatch):
    client = MLXVisionClient("a model that is not there")
    client.stopped = []

    def start():
        client._process, client._init_done = SimpleNamespace(is_alive=lambda: True, pid=1), True

    async def start_async():
        client.started += 1
        start()
        return True

    async def stop_async(*, reason):
        client.stopped.append(reason)
        await asyncio.sleep(client.stopping_takes)
        client._process, client._init_done = None, False

    client.started, client.stopping_takes = 0, 0.0
    monkeypatch.setattr(client, "start_async", start_async)
    monkeypatch.setattr(client, "stop_async", stop_async)
    monkeypatch.setattr(client, "readiness_status", lambda: {"ready": client._process is not None, "reason": ""})
    start()
    return client


@pytest.fixture
def pictures(clock, monkeypatch):
    skill = next(one for name, one in vars(image_gen).items() if isinstance(one, type) and hasattr(one, "maybe_unload_idle"))()
    skill.gone = []

    async def unload(*, reason):
        skill.gone.append(reason)
        skill._pipeline = skill._img2img_pipeline = None

    async def makes(_params):
        skill.making = await skill.maybe_unload_idle(**HOW_LONG)
        clock.now += 30.0
        return {"ok": True}

    monkeypatch.setattr(skill, "_unload_pipelines", unload)
    monkeypatch.setattr(skill, "_generate_txt2img", makes)
    skill._pipeline = object()
    return skill


def _ask(holder):
    return asyncio.run(holder.maybe_unload_idle(**HOW_LONG))


# ── how long, and when memory is wanted ─────────────────────────────────────


@pytest.mark.parametrize(("wanted", "idle_s", "goes"), [
    (False, HARD_S, True), (False, HARD_S - 1, False), (False, PRESSURE_S + 1, False),
    (True, PRESSURE_S, True), (True, PRESSURE_S - 1, False),
])
def test_each_is_let_go_once_it_has_been_idle_for_long_enough_and_sooner_where_memory_is_wanted(clock, eyes, pictures, wanted, idle_s, goes):
    assert _ask(eyes)["reason"] == "not_idle_enough", "started, and not looked with yet, it is idle from now"
    clock.now, clock.wanted = clock.now + idle_s, wanted
    for holder, gone in ((eyes, eyes.stopped), (pictures, pictures.gone)):
        came = _ask(holder)
        assert came["unloaded"] is goes and gone == (["idle_vram_scavenge"] if goes else [])
        if not goes:
            assert came["under_pressure"] is wanted and came["threshold_s"] == (PRESSURE_S if wanted else HARD_S)
        else:
            assert _ask(holder)["reason"] == "already_unloaded"


@pytest.mark.parametrize(("short", "welfare", "wanted"), [
    (True, "", True), (False, "welfare_memory_integrity_0.10", True), (False, "", False), (False, "welfare_repair_capacity_0.10", False),
])
def test_memory_is_wanted_where_the_machine_is_short_of_it_or_hers_puts_off_what_she_does(monkeypatch, short, welfare, wanted):
    monkeypatch.setattr("core.utils.memory_monitor.get_memory_pressure_snapshot", lambda: SimpleNamespace(warning=short))
    monkeypatch.setattr("core.organism.welfare.welfare_block_reason", lambda: welfare)
    assert models_let_go_when_idle.memory_is_wanted() is wanted


def test_where_neither_can_be_told_memory_is_not_taken_to_be_wanted(monkeypatch):
    def breaks():
        raise RuntimeError("it cannot be told")

    monkeypatch.setattr("core.utils.memory_monitor.get_memory_pressure_snapshot", breaks)
    monkeypatch.setattr("core.organism.welfare.welfare_block_reason", breaks)
    assert models_let_go_when_idle.memory_is_wanted() is False


def test_hers_is_still_looked_at_where_the_machines_cannot_be_told(monkeypatch):
    def breaks():
        raise OSError("it cannot be told")

    monkeypatch.setattr("core.utils.memory_monitor.get_memory_pressure_snapshot", breaks)
    monkeypatch.setattr("core.organism.welfare.welfare_block_reason", lambda: "welfare_memory_integrity_0.10")
    assert models_let_go_when_idle.memory_is_wanted() is True


# ── never in the middle of something ────────────────────────────────────────


def test_her_eyes_are_not_let_go_while_they_look_or_start_or_hold_a_look_that_was_cancelled(clock, eyes):
    _ask(eyes)

    async def run():
        async with eyes._looking():
            clock.now += 10 * HARD_S
            assert (await eyes.maybe_unload_idle(**HOW_LONG))["reason"] == "in_use"
        assert (await eyes.maybe_unload_idle(**HOW_LONG))["reason"] == "not_idle_enough", "it is idle from when that look ended"

    asyncio.run(run())
    clock.now += HARD_S
    eyes._pending_requests["cancelled"] = None
    assert _ask(eyes)["reason"] == "in_use"
    eyes._pending_requests.clear()
    eyes._init_done = False
    assert _ask(eyes)["reason"] == "in_use"
    eyes._init_done = True
    assert _ask(eyes)["unloaded"] is True and len(eyes.stopped) == 1


def test_a_look_that_comes_as_they_are_let_go_waits_and_starts_them_again(clock, eyes, monkeypatch):
    seen = []

    def look(*_how):
        seen.append((eyes._process is not None, eyes._letting_go, list(eyes.stopped)))
        return "a lamp"

    monkeypatch.setattr(eyes, "_see_started_blocking", look)
    _ask(eyes)
    clock.now += HARD_S
    eyes.stopping_takes = 0.2

    async def run():
        going = asyncio.create_task(eyes.maybe_unload_idle(**HOW_LONG))
        while not eyes.stopped:
            await asyncio.sleep(0.01)
        # Asked again while they are being let go, nothing more is done.
        assert (await eyes.maybe_unload_idle(**HOW_LONG))["reason"] == "in_use"
        assert await eyes.see_async("what is this?", "") == "a lamp"
        assert (await going)["unloaded"] in (True, False)

    asyncio.run(run())
    assert seen == [(True, False, ["idle_vram_scavenge"])] and eyes.started == 1 and not eyes._letting_go and eyes._looks == 0


def test_one_that_comes_between_the_two_looks_at_whether_they_are_in_use_keeps_them(clock, eyes, monkeypatch):
    _ask(eyes)
    clock.now += HARD_S

    def not_idle_yet(*_how, **_more):
        eyes._looks += 1  # a look has just begun
        return None

    monkeypatch.setattr(mlx_vision_client, "not_idle_yet", not_idle_yet)
    assert _ask(eyes)["reason"] == "in_use" and eyes.stopped == []


def test_where_they_cannot_be_stopped_the_next_look_does_not_wait_for_good(clock, eyes, monkeypatch):
    async def breaks(*, reason):
        raise RuntimeError("it would not stop")

    monkeypatch.setattr(eyes, "stop_async", breaks)
    _ask(eyes)
    clock.now += HARD_S
    with pytest.raises(RuntimeError):
        _ask(eyes)
    assert eyes._letting_go is False


def test_her_image_model_is_not_let_go_while_it_makes_one_or_is_loaded(clock, pictures):
    clock.now += 10 * HARD_S

    async def run():
        assert (await pictures.execute({"prompt": "a lamp"}, {}))["ok"]
        async with pictures._pipeline_lock:
            return await pictures.maybe_unload_idle(**HOW_LONG)

    assert asyncio.run(run())["reason"] == "in_use" and pictures.making["reason"] == "in_use" and pictures.gone == []
    assert _ask(pictures)["reason"] == "not_idle_enough", "it is idle from when that image was made"
    clock.now += HARD_S
    assert _ask(pictures)["unloaded"] is True


def test_one_that_only_edits_images_is_let_go_as_well(clock, pictures):
    pictures._pipeline, pictures._img2img_pipeline = None, object()
    clock.now += HARD_S
    assert _ask(pictures)["unloaded"] is True


# ── they are asked with her language models ─────────────────────────────────


def test_they_are_asked_with_her_language_models_for_as_long_as_they_are_there(clock, eyes, pictures, monkeypatch):
    assert {eyes, pictures} <= set(models_let_go_when_idle.holders())
    monkeypatch.setattr(models_let_go_when_idle, "_HOLDERS", type(models_let_go_when_idle._HOLDERS)([eyes, pictures]))
    monkeypatch.setattr("core.brain.llm.mlx_client._clients_snapshot", list)
    asyncio.run(scavenge_idle_model_vram(pressure_idle_s=PRESSURE_S, hard_idle_s=HARD_S))
    clock.now += HARD_S
    came = asyncio.run(scavenge_idle_model_vram(pressure_idle_s=PRESSURE_S, hard_idle_s=HARD_S))
    assert came["unloaded"] == 2 and {one["lane"] for one in came["lanes"]} == {type(eyes).__name__, type(pictures).__name__}


def test_one_that_is_gone_is_not_kept_for_being_asked():
    class Holds:
        pass

    one = Holds()
    models_let_go_when_idle.holds_a_model(one)
    assert one in models_let_go_when_idle.holders()
    del one
    gc.collect()
    assert not any(isinstance(held, Holds) for held in models_let_go_when_idle.holders())
