"""Joy is what went better than she expected, felt; and what she felt decides which hobby she goes back to.

Until 7 December 2026 a hobby session's joy was drawn at random, its affinity was built from those draws, and the
number never reached her affect engine. See core/affect/joy.py for what joy is taken to be and why.
"""
from __future__ import annotations

import asyncio
import json
import random
from types import SimpleNamespace

import pytest

from core.affect.joy import SOURCE, feel, surprise_of
from core.agency.what_she_does_next import CameOf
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


@pytest.fixture
def hobbies(tmp_path, monkeypatch):
    from skills import hobbies as module

    monkeypatch.setattr(module.HobbyEngine, "PERSIST_PATH", tmp_path / "hobby_state.json")
    monkeypatch.setattr(module.HobbyEngine, "ENTERTAINMENT_LOG", tmp_path / "entertainment_log.json")
    return module


def _engine(module, found: dict[str, bool]):
    """A hobby engine whose readings and makings come to what ``found`` says of each hobby."""
    engine = module.HobbyEngine(orchestrator=None)
    doing = {"name": ""}

    async def read_about(of: str, about: str):
        if found[doing["name"]]:
            return CameOf(got=1.0, what=f"read about {about}"), [("https://example.org/a", "A page", "what was found " * 10)]
        return CameOf(got=0.0, what="nothing"), []

    async def generate(prompt: str) -> str:
        return "what was made " * 10 if found[doing["name"]] else ""

    engine._read_about, engine._do_generate = read_about, generate
    run = engine.run_session

    async def run_session(hobby_name=None):
        name = hobby_name or engine._select_hobby()
        doing["name"] = name
        return await run(hobby_name=name)

    engine.run_session = run_session
    return engine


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


def test_a_session_that_found_nothing_brings_no_joy_and_lowers_the_hobby(hobbies, affect):
    engine = _engine(hobbies, {name: False for name in hobbies.HOBBY_CATALOG})

    session = asyncio.run(engine.run_session("philosophy"))

    profile = engine._profiles["philosophy"]
    assert session.joy_signals == []
    assert profile.outcomes and profile.outcomes[0] < 0.0
    assert profile.affinity < 0.5
    ((_, context),) = affect.calls
    assert context["appraisal"]["v"] < 0.0


def test_joy_is_largest_when_least_expected_and_fades_as_it_comes_to_be_expected(hobbies, affect):
    engine = _engine(hobbies, {name: True for name in hobbies.HOBBY_CATALOG})

    joys = []
    for _ in range(6):
        session = asyncio.run(engine.run_session("philosophy"))
        joys.append(session.joy_signals[0].intensity if session.joy_signals else 0.0)

    assert joys[0] > 0.0
    assert all(later <= earlier for earlier, later in zip(joys, joys[1:]))
    assert joys[-1] < joys[0] / 2
    assert engine._profiles["philosophy"].affinity > 0.5


def test_the_hobbies_that_come_to_something_are_the_ones_she_goes_back_to(hobbies, affect):
    random.seed(7)
    works = {name: name in ("philosophy", "word_games") for name in hobbies.HOBBY_CATALOG}
    engine = _engine(hobbies, works)

    chosen = []
    for _ in range(120):
        chosen.append(asyncio.run(engine.run_session()).hobby_name)

    later = chosen[60:]
    assert sum(works[name] for name in later) / len(later) > 0.9
    ranked = sorted(engine._profiles.values(), key=lambda p: p.affinity, reverse=True)
    assert {ranked[0].name, ranked[1].name} == {"philosophy", "word_games"}


def test_nothing_about_a_session_is_drawn_at_random(hobbies, affect, monkeypatch):
    engine = _engine(hobbies, {name: True for name in hobbies.HOBBY_CATALOG})
    asyncio.run(engine.run_session("creative_writing"))
    first = engine._profiles["creative_writing"].outcomes[-1]

    engine = _engine(hobbies, {name: True for name in hobbies.HOBBY_CATALOG})
    engine._profiles["creative_writing"].outcomes.clear()
    monkeypatch.setattr(hobbies.random, "uniform", lambda *_: pytest.fail("a session's worth was drawn at random"))
    monkeypatch.setattr(hobbies.random, "choice", lambda *_: pytest.fail("what to make was drawn at random"))
    asyncio.run(engine.run_session("creative_writing"))

    assert engine._profiles["creative_writing"].outcomes[-1] == pytest.approx(first, abs=0.01)


def test_affinity_and_joy_kept_from_random_draws_are_not_brought_back(hobbies, tmp_path):
    hobbies.HobbyEngine.PERSIST_PATH.write_text(json.dumps({"profiles": {
        "philosophy": {"name": "philosophy", "affinity": 0.93, "sessions_completed": 81,
                       "total_joy_generated": 32.4, "last_engaged": 1.0},
    }}))

    profile = hobbies.HobbyEngine(orchestrator=None)._profiles["philosophy"]

    assert profile.affinity == 0.5 and profile.total_joy_generated == 0.0
    assert profile.sessions_completed == 81


def test_an_act_of_her_own_time_is_felt_against_what_she_expected_when_she_chose_it(affect):
    from core.agency.her_own_time import HerOwnTime

    chosen = SimpleNamespace(id="find_out:x", at=12.0, what="find out about x", expected=-0.25)
    asyncio.run(HerOwnTime._feel(chosen, 0.5))

    ((_, context),) = affect.calls
    assert context["event_id"] == "own_time:find_out:x:12.000"
    assert context["evidence"]["came"] == 0.5 and context["evidence"]["expected"] == -0.25
    assert context["appraisal"]["v"] == pytest.approx(0.75)


def test_a_piece_made_comes_to_nothing_either_way_and_nothing_made_is_put_down(hobbies, affect):
    """Whether her model wrote anything is all that is read of it (tools/what_her_model_is_asked_for.py, REVIEWED)."""
    engine = _engine(hobbies, {name: True for name in hobbies.HOBBY_CATALOG})
    prompts = hobbies._GENERATIVE_PROMPTS["storytelling"]
    asked = []

    async def generate(prompt: str) -> str:
        asked.append(prompt)
        return "what was made " * 10

    engine._do_generate = generate
    for _ in range(len(prompts) + 1):
        asyncio.run(engine.run_session("storytelling"))
    made = engine._profiles["storytelling"]
    assert all(-0.1 <= outcome <= 0.0 for outcome in made.outcomes), made.outcomes
    assert asked == prompts + prompts[:1], "each prompt in turn, the one made longest ago after all are made"

    async def nothing(prompt: str) -> str:
        return ""

    engine._do_generate = nothing
    before = list(made.outcomes)
    asyncio.run(engine.run_session("storytelling"))
    assert made.outcomes == before
