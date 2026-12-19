"""A step that reads is done once its ability has answered, and where one came to nothing the same words are worked out again
without it (AutonomousTaskEngine._by_another_way)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from core.agency import autonomous_task_engine as engine_module
from core.agency.autonomous_task_engine import IT_ANSWERED, AutonomousTaskEngine, StepStatus, TaskPlan, TaskStep
from core.cognition import working_out_how as planner
from core.language.english_grammar import parse
from core.skills.what_every_skill_gives_back import found_nothing

pytestmark = [pytest.mark.skipif(parse("Read this.") is None, reason="there is no English grammar here"),
              pytest.mark.usefixtures("grammars_loaded")]


class Nothing(BaseModel):
    pass


class Where(BaseModel):
    path: str = Field(description="Where the page is kept")


class Looks:
    input_model = Nothing

    async def execute(self, params, context):
        return {"ok": True, "path": "a/page.txt"}


class Reads:
    input_model = Where

    async def execute(self, params, context):
        return {"ok": True}


def skill(name, what_for, of=Looks, scope="read_only"):
    return SimpleNamespace(name=name, description=what_for, enabled=True, effect_scope=scope, input_model=of.input_model,
                           skill_class=of, module_path=of.__module__, class_name=of.__name__, instance=None)


CATALOG = {"atlas": skill("atlas", "Find a page in the atlas."), "index": skill("index", "Find a page of the atlas in its index."),
           "tides": skill("tides", "Say how high the tide is."), "reader": skill("reader", "Read a page that was found.", Reads),
           "painter": skill("painter", "Find a page in the atlas and paint it.", scope="read_write_artifacts")}
RAN = {"retries": 0, "skill": "one of hers", "duration_ms": 1.0}
FAILED, ANSWERED = {"ok": False, "error": "the atlas is shut", **RAN}, {"ok": True, "path": "a/page.txt", "summary": "page 9", **RAN}


@pytest.fixture
def hers(monkeypatch):
    """Her engine over these abilities: what each gives back is set, and each use of one is written down."""
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda **_: CATALOG)
    monkeypatch.setattr("core.cognition.invoking_herself.skills_ready_to_be_asked_for", lambda: CATALOG)
    monkeypatch.setattr(AutonomousTaskEngine, "_catalogued_tool_is_read_only", staticmethod(lambda name: name != "painter"))
    engine = AutonomousTaskEngine(None)
    engine.gives, engine.used = {}, []

    async def use(tool, args, *_rest, **_more):
        engine.used.append((tool, dict(args)))
        given = engine.gives.get(tool, ANSWERED)
        if isinstance(given, Exception):
            raise given
        return dict(given)

    async def kept(*_args, **_more):
        return True

    monkeypatch.setattr(engine, "_invoke_tool", use)
    monkeypatch.setattr(engine, "_persist_plan_state", kept)
    return engine


def plans(monkeypatch, *ways):
    """Her planner, reading each of these words as calling for these abilities, likeliest first."""
    def worked_out(said, purposes, called_for=0.0, down_to=None):
        return [planner.Planned(way, words, (), 1.0, said.index(words), place == 0)
                for words, abilities in ways for place, way in enumerate(one for one in abilities if one in purposes)]

    monkeypatch.setattr(planner, "worked_out", worked_out)


ATLAS = ("Find a page in the atlas", ["atlas", "index", "painter"])


@pytest.mark.asyncio
async def test_another_ability_is_used_where_the_first_came_to_nothing(hers, monkeypatch):
    plans(monkeypatch, ATLAS)
    hers.gives["atlas"] = FAILED
    came = await hers.execute_goal("Find a page in the atlas.")
    assert came.succeeded and [tool for tool, _args in hers.used] == ["atlas", "index"]
    # What was tried first is told with it.
    assert "atlas" in came.summary and "the atlas is shut" in came.summary


@pytest.mark.asyncio
async def test_nothing_is_changed_for_want_of_a_way_to_read(hers, monkeypatch):
    plans(monkeypatch, ATLAS)
    hers.gives |= {"atlas": FAILED, "index": {"ok": False, "error": "the index is torn", **RAN}}
    came = await hers.execute_goal("Find a page in the atlas.")
    assert not came.succeeded and [tool for tool, _args in hers.used] == ["atlas", "index"]
    assert "the atlas is shut" in came.summary and "the index is torn" in came.summary


@pytest.mark.parametrize("refused", [
    {"ok": False, "error": "Will refused: not now"},
    {"ok": False, "status": "blocked_by_conscience", "error": "held"},
    {"ok": False, "status": "consent_denied", "error": "they said no", **RAN},
    PermissionError("not authorized for this session"),
    RuntimeError("not found in registry"),
])
@pytest.mark.asyncio
async def test_a_refusal_is_not_got_round(hers, monkeypatch, refused):
    plans(monkeypatch, ATLAS)
    hers.gives["atlas"] = refused
    came = await hers.execute_goal("Find a page in the atlas.")
    assert not came.succeeded and [tool for tool, _args in hers.used] == ["atlas"]


@pytest.mark.asyncio
async def test_what_was_finished_is_kept_and_what_waited_is_done(hers, monkeypatch):
    plans(monkeypatch, ATLAS, ("read the page", ["reader"]), ("How high is the tide", ["tides"]))
    hers.gives["atlas"] = FAILED
    came = await hers.execute_goal("Find a page in the atlas and read the page. How high is the tide?")
    used = [tool for tool, _args in hers.used]
    assert came.succeeded, came.summary
    assert used.count("tides") == 1 and used.count("atlas") == 1
    # The reader waited for a page, and takes the one the other ability gave.
    assert used.index("index") < used.index("reader") and hers.used[-1] == ("reader", {"path": "a/page.txt"})


@pytest.mark.asyncio
async def test_finding_nothing_is_an_answer_where_no_other_way_finds_it(hers, monkeypatch):
    none = {"ok": True, "found": 0, "summary": "no such page", **RAN}
    plans(monkeypatch, ATLAS)
    hers.gives |= {"atlas": none, "index": FAILED}
    came = await hers.execute_goal("Find a page in the atlas.")
    assert came.succeeded and "no such page" in came.summary and [tool for tool, _args in hers.used] == ["atlas", "index"]
    hers.used.clear()
    hers.gives = {"atlas": none}
    came = await hers.execute_goal("Find a page in the atlas.")
    assert came.succeeded and "page 9" in came.summary


@pytest.mark.asyncio
async def test_what_was_read_is_told_and_not_only_how_much_of_it(hers, monkeypatch):
    plans(monkeypatch, ATLAS)
    hers.gives["atlas"] = {"ok": True, "found": 2, "summary": "2 page(s)", "text": "Page 9: the fen country", **RAN}
    came = await hers.execute_goal("Find a page in the atlas.")
    assert came.succeeded and "2 page(s)" in came.summary and "the fen country" in came.summary


def test_what_an_ability_finds_is_read_where_it_says_so():
    assert found_nothing({"ok": True, "found": 0}) and found_nothing({"ok": True, "found": False})
    assert not any(map(found_nothing, ({"ok": True}, {"ok": True, "found": 2}, {"ok": False, "found": 0}, "nothing")))


@pytest.mark.parametrize("scope, result, done", [
    (True, {"ok": True, "time": "noon"}, True), (True, {"ok": True}, False), (True, {"time": "noon"}, False),
    # An act is shown by its effect, whatever it says of itself.
    (False, {"ok": True, "time": "noon"}, False),
])
@pytest.mark.asyncio
async def test_a_reading_is_shown_by_its_answer_and_an_act_by_its_effect(monkeypatch, scope, result, done):
    declares = SimpleNamespace(declares_its_result=True, result_schema_def={
        "type": "object", "properties": {"ok": {"type": "boolean"}, "time": {"type": "string"}}, "required": ["ok", "time"],
        "additionalProperties": False})
    engine = SimpleNamespace(skills={"clock": declares}, resolve_skill_name=lambda name: name)
    monkeypatch.setattr("core.container.ServiceContainer.peek", staticmethod(lambda name, default=None: engine))
    step = TaskStep("s0", "What time is it", "clock", {}, IT_ANSWERED, read_only_at_dispatch=scope)
    assert await AutonomousTaskEngine(None)._verify_step(step, {**result, **RAN}) is done


@pytest.mark.asyncio
async def test_her_own_clock_is_used_and_its_answer_counts():
    """The abilities and the engine as they are: what a use of one writes beside its answer is what is expected of it."""
    from core.capability_engine import CapabilityEngine
    from core.skills.what_each_gives import not_as_declared

    engine = CapabilityEngine()
    result = await engine.execute("clock", {}, {"origin": "user"})
    meta = engine.skills["clock"]
    assert result["ok"] is True and "retries" in result and meta.declares_its_result
    assert not_as_declared("clock", meta, result) == []
    assert not engine_module._came_to_nothing(result)


def test_what_a_step_came_to_is_kept_with_its_plan():
    step = TaskStep("s0", "Find a page", "atlas", {}, IT_ANSWERED, asked="Find a page", came_to_nothing=True, status=StepStatus.FAILED)
    again = TaskPlan.from_runtime_dict(TaskPlan("p", "Find a page.", [step], "").to_runtime_dict()).steps[0]
    assert again.asked == "Find a page" and again.came_to_nothing
