"""Where her code asked her model as she ran, and what came of it, is kept by place and by count, with no words
(core/runtime/who_asks_her_model.py).

Aura, 30 November 2026: "which subset ... were actually live versus silently falling back".
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import tools.what_her_model_is_asked_for as source_map
from core.runtime import what_she_learned
from core.runtime import who_asks_her_model as record
from core.runtime.who_asks_her_model import (
    ANSWERED,
    CUT_OFF,
    FAILED,
    NOTHING,
    an_ask_of_her_model,
    came_to,
    only_fell_back,
    so_far,
)

pytestmark = pytest.mark.unit

SAID = "words nobody else should see"


@pytest.fixture(autouse=True)
def kept(monkeypatch):
    """Her record as a test has it, and a place that asks, wherever in this file it is."""
    store: dict = {}
    monkeypatch.setattr(what_she_learned, "recall", lambda world, **_how: json.loads(json.dumps(store.get(world, {}))))

    def change(world, how, then=None):
        store[world] = json.loads(json.dumps(how(json.loads(json.dumps(store.get(world, {}))))))

    monkeypatch.setattr(what_she_learned, "change", change)
    real = record._file_of
    monkeypatch.setattr(record, "_file_of", lambda name: "core/made_up.py" if name == __file__ else real(name))
    record.forget_for_test()
    yield store
    record.forget_for_test()


def _came(gives):
    @an_ask_of_her_model
    async def way_in(_asked):
        if isinstance(gives, BaseException):
            raise gives
        return gives

    async def asks():
        return await way_in(SAID)

    return asks


PLACE = "core/made_up.py:_came.asks"


@pytest.mark.parametrize(("gives", "what"), [
    ("yes", ANSWERED), ("  ", NOTHING), (None, NOTHING), ({"ok": True, "text": "yes"}, ANSWERED),
    ({"ok": True, "text": ""}, NOTHING), ({"ok": False, "text": "", "error": "busy"}, FAILED),
    ({"ok": False, "text": "some of it"}, FAILED), (SimpleNamespace(content="yes"), ANSWERED),
    (SimpleNamespace(content=""), NOTHING), (SimpleNamespace(text=None), NOTHING)])
def test_what_came_back_is_counted_and_given_as_it_was(gives, what) -> None:
    assert came_to(gives) == what
    assert asyncio.run(_came(gives)()) is gives
    assert so_far() == {PLACE: {ANSWERED: 0, NOTHING: 0, FAILED: 0, CUT_OFF: 0} | {what: 1}}


@pytest.mark.parametrize("raised", [RuntimeError("away"), TimeoutError()])
def test_one_that_raises_failed_and_still_raises(raised) -> None:
    with pytest.raises(type(raised)):
        asyncio.run(_came(raised)())
    assert so_far()[PLACE][FAILED] == 1


def test_one_whose_asker_stopped_waiting_was_cut_off_and_is_not_one_that_fell_back() -> None:
    @an_ask_of_her_model
    async def way_in():
        await asyncio.sleep(30)

    async def asks():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(way_in(), 0.01)

    asyncio.run(asks())
    (counts,) = so_far().values()
    assert counts == {ANSWERED: 0, NOTHING: 0, FAILED: 0, CUT_OFF: 1} and not only_fell_back(counts)


def test_one_ask_through_several_ways_in_is_counted_once_and_to_whoever_asked() -> None:
    @an_ask_of_her_model
    async def inner():
        return "yes"

    @an_ask_of_her_model
    async def outer():
        return await inner()

    async def asks():
        # Between what asks and what it waits for, and not who asked.
        return await asyncio.wait_for(outer(), 5)

    asyncio.run(asks())
    place = "core/made_up.py:test_one_ask_through_several_ways_in_is_counted_once_and_to_whoever_asked.asks"
    assert so_far() == {place: {ANSWERED: 1, NOTHING: 0, FAILED: 0, CUT_OFF: 0}}


def test_one_after_another_each_count() -> None:
    asks = _came("yes")

    async def twice():
        await asks()
        await asks()

    asyncio.run(twice())
    assert so_far()[PLACE][ANSWERED] == 2


def test_what_started_her_is_not_taken_for_what_asked(monkeypatch) -> None:
    """A task has the function that runs her event loop under it, and that asked for nothing."""

    @an_ask_of_her_model
    async def way_in():
        return "yes"

    async def machinery():
        return await way_in()

    here = {machinery.__code__, way_in.__wrapped__.__code__}

    def not_who_asked(name):
        return "core/made_up.py" if name == __file__ else ""

    monkeypatch.setattr(record, "_file_of", not_who_asked)
    real = record.sys._getframe

    class Frames:
        @staticmethod
        def _getframe(depth):
            frame = real(depth + 1)
            while frame is not None and (frame.f_code in here or frame.f_code.co_filename != __file__):
                if frame.f_code.co_filename.replace("\\", "/").endswith(record._RUNS_HER_LOOP):
                    return frame
                frame = frame.f_back
            return frame

    monkeypatch.setattr(record, "sys", Frames)
    asyncio.run(machinery())
    assert so_far() == {}


def test_counts_go_on_from_what_was_kept_and_no_words_are_in_it(kept) -> None:
    for gives in ("yes", "", RuntimeError(SAID)):
        try:
            asyncio.run(_came(gives)())
        except RuntimeError:
            pass
    record.keep_now()
    asyncio.run(_came("no")())
    assert so_far()[PLACE] == {ANSWERED: 2, NOTHING: 1, FAILED: 1, CUT_OFF: 0}, "kept, and not yet kept"
    record.keep_now()
    record.keep_now()
    assert so_far()[PLACE] == {ANSWERED: 2, NOTHING: 1, FAILED: 1, CUT_OFF: 0}, "written once"
    written = json.dumps(kept)
    assert SAID not in written and set(kept) == {record.KEPT}
    held = kept[record.KEPT]["places"][PLACE]
    assert set(held) == {"since", "last", ANSWERED, NOTHING, FAILED} and held["since"] <= held["last"]


def test_it_is_written_now_and_then_and_not_at_each_ask(monkeypatch, kept) -> None:
    asyncio.run(_came("yes")())
    assert kept == {}
    monkeypatch.setattr(record, "_WROTE_AT", [record.time.monotonic() - record.KEEPS_EVERY_S - 1])
    asyncio.run(_came("yes")())
    assert kept[record.KEPT]["places"][PLACE][ANSWERED] == 2


def test_the_map_and_the_record_call_a_place_the_same(monkeypatch) -> None:
    """Or what decides could never be set beside what came of it."""
    (one,) = source_map.asks_in(
        "def _came(gives):\n    async def asks():\n        return await brain.think('x')\n    return asks\n", "core/made_up.py")
    asyncio.run(_came("yes")())
    assert list(so_far()) == [one.key]
    for own in (*source_map.ITS_OWN, *(f"{module.replace('.', '/')}.py" for module in source_map.ASKING)):
        assert own.startswith(record.NOT_WHO_ASKED), own


def test_what_decides_is_told_apart_by_what_came_of_it() -> None:
    def ask(function: str, *, reached: bool = True, uses=(source_map.CHOOSES,)):
        return source_map.Ask("core/made_up.py", function, 1, "brain.think", uses, reached=reached)

    asks = [ask("live"), ask("fell_back"), ask("cut_off"), ask("never"), ask("elsewhere", reached=False),
            ask("consulted", uses=(source_map.WORDS,))]
    counts = {"core/made_up.py:live": {ANSWERED: 1, NOTHING: 9}, "core/made_up.py:fell_back": {NOTHING: 2, CUT_OFF: 1},
              "core/made_up.py:cut_off": {CUT_OFF: 3}, "core/made_up.py:consulted": {ANSWERED: 5}}
    assert source_map.as_she_ran(asks, counts) == {
        "answered": ["core/made_up.py:live"], "only fell back": ["core/made_up.py:fell_back"],
        "only cut off": ["core/made_up.py:cut_off"], "not asked": ["core/made_up.py:never"]}


def test_each_of_her_models_ways_in_is_counted() -> None:
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.her_unprompted_turn import on_her_cortex
    from core.brain.inference_gate import InferenceGate
    from core.brain.llm_health_router import HealthAwareLLMRouter
    from core.understanding import her_model_between_turns

    ways_in = [CognitiveEngine.think, CognitiveEngine.generate, InferenceGate.think, InferenceGate.generate,
               HealthAwareLLMRouter.think, HealthAwareLLMRouter.generate, HealthAwareLLMRouter.generate_with_metadata,
               on_her_cortex, her_model_between_turns.ask, her_model_between_turns.write]
    for way_in in ways_in:
        assert way_in.__code__.co_qualname == "an_ask_of_her_model.<locals>.counted", way_in.__qualname__
        assert asyncio.iscoroutinefunction(way_in)
