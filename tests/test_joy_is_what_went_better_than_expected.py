"""Joy is what went better than she expected, felt, and it reaches her affect engine as an event she observed.

Until 7 December 2026 a hobby session's joy was drawn at random, its affinity was built from those draws, and the
number never reached her affect engine. Since 8 December her pastimes are her own time's acts, so what is felt is what an
act of her own time came to against what her chooser expected of it. See core/affect/joy.py for what joy is taken to
be and why.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.affect.joy import SOURCE, feel, surprise_of
from core.container import ServiceContainer


class _Affect:
    """Records what reached the affect engine."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def react(self, trigger: str, context: dict | None = None):
        self.calls.append((trigger, dict(context or {})))
        return {}


@pytest.fixture
def affect():
    ServiceContainer.clear()
    engine = _Affect()
    ServiceContainer.register_instance("affect_engine", engine)
    yield engine
    ServiceContainer.clear()


def test_the_surprise_is_what_came_less_what_was_expected_and_bounded():
    assert surprise_of(0.5, 0.25) == pytest.approx(0.25)
    assert surprise_of(-0.5, 0.25) == pytest.approx(-0.75)
    assert surprise_of(1.0, -1.0) == 1.0
    assert surprise_of(-1.0, 1.0) == -1.0
    with pytest.raises(ValueError):
        surprise_of(float("nan"), 0.0)


def test_what_is_felt_reaches_her_affect_as_an_observed_event_with_its_numbers(affect):
    surprise = asyncio.run(feel("act:1", "a walk", 0.6, 0.2))

    assert surprise == pytest.approx(0.4)
    ((trigger, context),) = affect.calls
    assert trigger == SOURCE and context["source"] == SOURCE
    assert context["evidence"] == {"of": "a walk", "came": 0.6, "expected": 0.2}
    assert context["appraisal"] == {"v": pytest.approx(0.4), "a": pytest.approx(0.4), "e": 0.0}


def test_her_affect_engine_trusts_it_and_her_joy_and_sadness_move_by_it():
    from core.affect.damasio_v2 import _TRUSTED_STIMULUS_SOURCES, AffectEngineV2

    assert SOURCE in _TRUSTED_STIMULUS_SOURCES
    ServiceContainer.clear()
    engine = AffectEngineV2()
    ServiceContainer.register_instance("affect_engine", engine)
    try:
        before = dict(engine.markers.emotions)
        asyncio.run(feel("act:better", "something that went well", 0.8, 0.1))
        better = dict(engine.markers.emotions)
        assert better["joy"] > before["joy"]
        asyncio.run(feel("act:worse", "something that went badly", -0.7, 0.2))
        assert engine.markers.emotions["sadness"] > better["sadness"]
        # The same event is felt once.
        held = dict(engine.markers.emotions)
        asyncio.run(feel("act:worse", "something that went badly", -0.7, 0.2))
        assert engine.markers.emotions == held
        asyncio.run(engine.shutdown())
    finally:
        ServiceContainer.clear()


def test_an_act_of_her_own_time_is_felt_against_what_she_expected_when_she_chose_it(affect):
    from core.agency.her_own_time import HerOwnTime

    chosen = SimpleNamespace(id="find_out:x", at=12.0, what="find out about x", expected=-0.25)
    asyncio.run(HerOwnTime._feel(chosen, 0.5))

    ((_, context),) = affect.calls
    assert context["event_id"] == "own_time:find_out:x:12.000"
    assert context["evidence"]["came"] == 0.5 and context["evidence"]["expected"] == -0.25
    assert context["appraisal"]["v"] == pytest.approx(0.75)


