"""Frustration is something good she expected that did not come; boredom is what resting gives up of what trying something
could come to. Both are read from what her chooser already holds (core/affect/joy.py).

Until 8 December 2026 her frustration moved only on errors of her runtime, and her boredom rose by the minute whenever
nobody had spoken to her for five minutes, whatever she was doing.
"""
from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from core.affect.joy import EXPLORING_GIVEN_UP, SOURCE, WITHHELD, feel, feel_resting, withheld_of, worth_trying
from core.container import ServiceContainer


class _Affect:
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


@pytest.fixture
def engine():
    from core.affect.damasio_v2 import AffectEngineV2

    ServiceContainer.clear()
    held = AffectEngineV2()
    ServiceContainer.register_instance("affect_engine", held)
    yield held
    asyncio.run(held.shutdown())
    ServiceContainer.clear()


def test_only_something_expected_to_be_good_can_be_withheld():
    assert withheld_of(0.1, 0.4) == pytest.approx(0.3)
    assert withheld_of(-0.9, 0.4) == pytest.approx(0.4), "what came below nothing is a loss besides"
    assert withheld_of(0.6, 0.4) == 0.0, "more than expected is not withheld"
    assert withheld_of(-0.8, -0.2) == 0.0, "where nothing good was expected nothing good was withheld"
    assert withheld_of(-0.5, 0.0) == 0.0


def test_what_trying_is_worth_is_the_expected_improvement_over_resting():
    assert worth_trying(0.3, 0.0) == pytest.approx(0.3)
    assert worth_trying(-0.3, 0.0) == 0.0
    assert worth_trying(0.0, 1.0) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi))
    # The more unsure an act is, the more trying it could come to, at the same expected worth.
    assert worth_trying(-0.2, 0.5) > worth_trying(-0.2, 0.2) > worth_trying(-0.2, 0.0) == 0.0
    # Against a Monte Carlo of max(0, X).
    draws = np.random.default_rng(1).normal(-0.1, 0.3, 400_000)
    assert worth_trying(-0.1, 0.3) == pytest.approx(float(np.maximum(draws, 0.0).mean()), abs=2e-3)
    with pytest.raises(ValueError):
        worth_trying(float("nan"), 0.1)


def test_a_shortfall_from_something_expected_good_is_its_own_kind_of_event(affect):
    asyncio.run(feel("a", "a good thing", 0.1, 0.5))
    asyncio.run(feel("b", "a bad thing that went worse", -0.6, -0.1))
    asyncio.run(feel("c", "a good thing that went better", 0.8, 0.5))
    assert [trigger for trigger, _ in affect.calls] == [WITHHELD, SOURCE, SOURCE]
    assert all(context["source"] == SOURCE for _, context in affect.calls), "all are trusted as observed outcomes"


def test_her_frustration_rises_when_something_good_she_expected_does_not_come(engine):
    before = dict(engine.markers.emotions)
    asyncio.run(feel("worse_than_feared", "a bad thing that went worse", -0.6, -0.1))
    after_worse = dict(engine.markers.emotions)
    assert after_worse["frustration"] == pytest.approx(before["frustration"]), "nothing good was expected"
    assert after_worse["sadness"] > before["sadness"]

    asyncio.run(feel("withheld", "a good thing that did not come", 0.0, 0.6))
    assert engine.markers.emotions["frustration"] > after_worse["frustration"]


def test_resting_is_felt_as_boredom_and_as_nothing_else(engine):
    before = dict(engine.markers.emotions)
    given_up = asyncio.run(feel_resting("rest:1", [(-0.2, 0.4), (-0.5, 0.1)]))
    assert given_up == pytest.approx(worth_trying(-0.2, 0.4))
    after = dict(engine.markers.emotions)
    assert after["boredom"] == pytest.approx(min(1.0, before["boredom"] + given_up))
    moved = {name for name in after if after[name] != pytest.approx(before[name])}
    assert moved == {"boredom"}


def test_resting_where_nothing_could_come_of_trying_is_not_boring(engine):
    before = engine.markers.emotions["boredom"]
    assert asyncio.run(feel_resting("rest:2", [(-0.4, 0.0)])) == 0.0
    assert engine.markers.emotions["boredom"] == pytest.approx(before)
    assert asyncio.run(feel_resting("rest:3", [])) is None


def test_silence_alone_no_longer_makes_her_bored(engine):
    import time

    engine.markers.last_interaction_time = time.time() - 3600.0
    pulse = engine.markers.temporal_pulse(120.0)
    assert "boredom" not in pulse


def test_when_she_rests_her_chooser_keeps_what_she_passed_over(tmp_path):
    from core.agency.what_she_does_next import CameOf, Option, WhatSheDoesNext

    async def nothing():
        return CameOf()

    chooser = WhatSheDoesNext(tmp_path / "c.json", seed=3)
    offered = [Option("tell:0", "tell", "tell 0", does=nothing), Option("goal:0", "goal", "goal 0", does=nothing)]
    for _ in range(60):
        picked = chooser.choose(offered)
        if picked is not None:
            option, chosen = picked
            chooser.learn(chosen, CameOf(got=0.0, seconds=option.cost_s), cost_s=option.cost_s)
    rests = 0
    for _ in range(30):
        picked = chooser.choose(offered)
        if picked is None:
            rests += 1
            assert len(chooser.rest_passed_over) == 2
            assert all(spread >= 0.0 for _mean, spread in chooser.rest_passed_over)
        else:
            assert chooser.rest_passed_over == []
            option, chosen = picked
            chooser.learn(chosen, CameOf(got=0.0, seconds=option.cost_s), cost_s=option.cost_s)
    assert rests, "acts that come to nothing come to be rested from"


def test_her_own_time_feels_a_rest_and_a_refusal(affect, monkeypatch):
    from core.agency.her_own_time import HerOwnTime

    asyncio.run(HerOwnTime._feel_resting([(-0.1, 0.3)]))
    ((trigger, context),) = affect.calls
    assert trigger == EXPLORING_GIVEN_UP
    assert context["appraisal"] == {"v": pytest.approx(-worth_trying(-0.1, 0.3)), "a": 0.0, "e": 0.0}

    affect.calls.clear()
    chosen = SimpleNamespace(id="make:x", at=5.0, what="make x", expected=0.3)
    asyncio.run(HerOwnTime._feel(chosen, 0.0))
    ((trigger, context),) = affect.calls
    assert trigger == WITHHELD and context["evidence"]["expected"] == 0.3
