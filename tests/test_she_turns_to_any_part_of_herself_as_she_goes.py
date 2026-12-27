"""She can call on any part of herself in the middle of anything, and which part is a decision of her whole mind
(core/cognition/invoking_herself.py).

Bryan, 29 November 2026: "Aura needs to be able to invoke herself. strategically. intelligently. thoughtfully. in an
organized way. and obviously get better at doing so"; "please dont hardcode these exact scenarios".
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel

import core.cognition.a_decision_asked_of_her_mind as mind
import core.cognition.invoking_herself as herself
from core.cognition.invoking_herself import KIND, AWay, Concern, came_of, considered, her_ways, invoked

pytestmark = pytest.mark.unit

TASK = "doing something in a test"


def _way(name: str, what_for: str, found=None, takes_s: float = 0.0, in_tasks=None) -> AWay:
    async def invoke(concern):
        await asyncio.sleep(takes_s)
        return found if found is not None else f"{name} on {concern.kind}"
    return AWay(name, what_for, invoke, frozenset(in_tasks) if in_tasks else None)


#: Of so many directions no two drawn at random are near each other. Among 32, whether the nearest way cleared the bar hung on how many
#: ways she had that day.
DIRECTIONS = 256


@pytest.fixture
def no_skills(monkeypatch):
    from core.container import ServiceContainer

    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))


@pytest.fixture
def meaning(monkeypatch):
    """Her encoder, as directions: each way's purpose and the concern placed where the test says."""
    placed: dict[str, np.ndarray] = {}

    def vectors(texts):
        rng = np.random.default_rng(len(texts))
        return [placed.get(t, rng.standard_normal(DIRECTIONS)) for t in texts]

    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", vectors)
    return placed


@pytest.fixture
def her_model(monkeypatch):
    said: list[str] = []

    async def ask_her_model(prompt, schema, max_tokens, *, router=None):
        said.append(prompt)
        return schema(turn_to="", because="nothing here is for it")

    monkeypatch.setattr("core.rebuilding.her_model.ask_her_model", ask_her_model)
    return said


def _ways_for_meaning(placed, concern_text: str, near: str, n: int = 60) -> tuple[AWay, ...]:
    """As many ways as her map holds tens of: among a few, none can stand out by the bar her readings by meaning use."""
    rng = np.random.default_rng(3)
    ways = [_way(f"way {i}", f"what way {i} is for") for i in range(n)]
    for way in ways:
        placed[way.what_for] = rng.standard_normal(DIRECTIONS)
    placed[concern_text] = placed[next(w.what_for for w in ways if w.name == near)] + 0.01
    return tuple(ways)


def test_her_ways_are_what_the_task_offers_what_her_cognition_registered_and_every_skill_she_holds(monkeypatch) -> None:
    # Her ways of thinking register themselves when first imported: imported here first, they go into her own ways and
    # not into the ways this test puts in their place, whichever test ran before.
    import core.cognition.her_ways_of_thinking  # noqa: F401
    from core.container import ServiceContainer

    skills = {"a_skill": SimpleNamespace(description="Does a thing", enabled=True, input_model=None),
              "off": SimpleNamespace(description="Disabled", enabled=False, input_model=None)}
    monkeypatch.setattr(ServiceContainer, "get", classmethod(
        lambda cls, name, default=None: SimpleNamespace(skills=skills) if name == "capability_engine" else default))
    monkeypatch.setattr(herself, "_WAYS", {"elsewhere": _way("elsewhere", "only in another task", in_tasks=("other",)),
                                           "anywhere": _way("anywhere", "in any task")})
    names = [w.name for w in her_ways(Concern("x", "a stall", TASK), offered=(_way("offered", "bound to now"),))]
    assert names == ["offered", "anywhere", "a_skill"]


def test_the_way_whose_purpose_stands_out_as_nearest_is_turned_to(no_skills, meaning, her_model) -> None:
    concern = Concern("what she is thinking about", "a hard decision", TASK, has_s=5.0)
    offered = _ways_for_meaning(meaning, concern.what, near="way 4")
    way, heard = asyncio.run(considered(concern, offered))
    assert way is not None and way.name == "way 4"
    assert "what each way is for" in {a.faculty for a in heard.answers}
    # Her model was not asked: her sense of what each way is for decided it.
    assert her_model == []


def test_where_nothing_stands_out_she_goes_on_as_she_is_and_her_model_is_not_asked(no_skills, meaning, her_model) -> None:
    concern = Concern("something none of them is for", "a surprise", TASK, has_s=5.0)
    rng = np.random.default_rng(9)
    offered = tuple(_way(f"way {i}", f"for {i}") for i in range(60))
    for way in offered:
        meaning[way.what_for] = rng.standard_normal(DIRECTIONS)
    meaning[concern.what] = rng.standard_normal(DIRECTIONS)
    way, _heard = asyncio.run(considered(concern, offered))
    assert way is None and her_model == []


def test_an_earlier_subtask_changes_the_next_capability_decision_in_the_same_undertaking(
        no_skills, meaning, her_model, monkeypatch) -> None:
    from core.agency.in_the_middle_of_something import keep_the_undertaking, return_to_the_undertaking

    monkeypatch.setattr(herself, "_UNDERTAKING_OUTCOMES", {})
    monkeypatch.setattr(herself, "_note_came", lambda *_: None)
    first = Concern("check which record is current", "check source", TASK, instance="one")
    for _ in range(4):
        came_of(herself.Invoked(first, "read the source", {"verified": True}, 0.1, None), True)
        came_of(herself.Invoked(first, "read the cache", {}, 0.1, None), False)
    saved = keep_the_undertaking(TASK, "one")
    herself.close_undertaking_outcomes(TASK, "one")
    return_to_the_undertaking(TASK, "one", saved)

    alternatives = (_way("read the source", "read the current record"), _way("read the cache", "read a retained copy"))
    related = Concern("check whether the change took effect", "verify outcome", TASK, instance="one")
    unrelated = Concern(related.what, related.kind, TASK, instance="two")
    way, heard = asyncio.run(considered(related, alternatives))
    assert way is not None and way.name == "read the source"
    assert any(answer.faculty == "what has helped in this undertaking" for answer in heard.answers)
    _, other = asyncio.run(considered(unrelated, alternatives))
    assert all(answer.faculty != "what has helped in this undertaking" for answer in other.answers)
    assert her_model == []


def test_how_long_a_way_took_before_counts_against_it_by_how_often_and_never_rules_it_out(
        no_skills, meaning, her_model, monkeypatch) -> None:
    import core.runtime.what_she_learned as learned

    concern = Concern("what she is thinking about", "a hard decision", TASK, has_s=2.0)
    offered = _ways_for_meaning(meaning, concern.what, near="way 4")
    took: dict[str, list[float]] = {}
    recall = learned.recall
    monkeypatch.setattr(learned, "recall", lambda name: dict(took) if name == herself.KEPT else recall(name))

    def against(*times: float) -> float | None:
        took.clear()
        took.update({"way 4": list(times), "way 5": [0.5] * 9})
        _way_, heard = asyncio.run(considered(concern, offered))
        assert not any(a.rules_out for a in heard.answers), "what it took before is expected, and is not known"
        said = next((a.favours for a in heard.answers if a.faculty == "the time she has"), {})
        assert "way 5" not in said, "being quick is no reason to turn to one"
        return said.get("way 4")

    assert against() is None and against(1.0, 1.0, 30.0) is None
    once, often = against(30.0), against(*[30.0] * 18)
    assert once == pytest.approx(2 * (1 / 3) - 1) and often == pytest.approx(2 * (1 / 20) - 1)
    assert against(1.0, 30.0, 30.0, 30.0) == pytest.approx(2 * (2 / 6) - 1)


def test_the_way_turned_to_is_used_within_her_time_and_what_it_came_to_is_learned(
        no_skills, meaning, her_model, monkeypatch) -> None:
    monkeypatch.setattr(herself, "_note_took", lambda way, seconds, **how: None)
    concern = Concern("what she is thinking about", "a hard decision", TASK, has_s=0.3)
    offered = list(_ways_for_meaning(meaning, concern.what, near="way 4"))
    offered[4] = _way("way 4", offered[4].what_for, takes_s=5.0)
    said: list[str] = []
    turned = asyncio.run(invoked(concern, offered=tuple(offered), say=said.append))
    # It did not come back in the time she had: she goes on without it, and it is told so.
    assert turned is not None and turned.way == "way 4" and turned.found is None and turned.took_s < 1.0
    assert said == ["A hard decision, so I'm turning to way 4."]
    came_of(turned, False)
    assert mind.worth_of(KIND, "what each way is for") < 0.5


@pytest.mark.asyncio
async def test_one_off_loop_timing_snapshot_drives_routing_and_the_attempt_forecast(
        no_skills, meaning, monkeypatch):
    main_thread = threading.get_ident()
    reads = []
    expected = []

    def timing():
        reads.append(threading.get_ident())
        return {"way 4": [(0.1, True)]}

    monkeypatch.setattr(herself, "times_taken", timing)
    monkeypatch.setattr(herself, "_note_foretold", lambda chance, done: expected.append((chance, done)))
    monkeypatch.setattr(herself, "_note_took", lambda *args, **kwargs: None)
    concern = Concern("what she is thinking about", "a hard decision", TASK, has_s=5.0)
    offered = _ways_for_meaning(meaning, concern.what, near="way 4")

    used = await invoked(concern, offered=offered)

    assert used is not None and used.way == "way 4"
    assert len(reads) == 1 and reads[0] != main_thread
    assert expected == [(pytest.approx(2 / 3), True)]


def test_a_skill_is_used_through_her_capability_engine_with_the_callers_typed_arguments(monkeypatch) -> None:
    from core.container import ServiceContainer

    class Form(BaseModel):
        query: str

    executed: list[tuple[str, dict, dict]] = []

    class Engine:
        skills = {"looking_up": SimpleNamespace(description="Looks something up", enabled=True, input_model=Form,
                                                 effect_scope="read_only")}

        async def execute(self, name, params, context):
            executed.append((name, params, context))
            return {"ok": True, "result": "what was found"}

    engine = Engine()
    monkeypatch.setattr(ServiceContainer, "get", classmethod(
        lambda cls, name, default=None: engine if name == "capability_engine" else default))

    async def forbidden(*args, **kwargs):
        pytest.fail("skill arguments cannot come from generation")

    monkeypatch.setattr("core.rebuilding.her_model.ask_her_model", forbidden)
    concern = Concern("what is this thing?", "something new", TASK)
    way = next(w for w in her_ways(concern) if w.name == "looking_up")
    assert asyncio.run(way.invoke(concern)) is None
    assert not executed
    concern = Concern("what is this thing?", "something new", TASK, skill_arguments={"looking_up": {"query": "what the concern needs"}})
    found = asyncio.run(way.invoke(concern))
    assert found == {"ok": True, "result": "what was found"}
    name, params, context = executed[0]
    assert name == "looking_up" and params == {"query": "what the concern needs"}
    assert context["origin"] == "her_with_his_yes"


def test_local_inquiry_projection_uses_the_declared_field_and_keeps_other_scopes_unbound():
    from core.skills.local_reference import LocalReferenceInput

    concern = Concern("Unrelated words in the work log", "an inquiry", inquiry="How does an eclipse happen?")
    local = SimpleNamespace(input_model=LocalReferenceInput, effect_scope="read_only")
    remote = SimpleNamespace(input_model=LocalReferenceInput, effect_scope="external_io")
    assert herself._bound_skill("any_local_reference", local, concern) == {
        "query": concern.inquiry, "limit": 5, "collection": "",
    }
    assert herself._bound_skill("any_remote_reference", remote, concern) is None
