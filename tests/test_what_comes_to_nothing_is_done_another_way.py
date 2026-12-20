"""A step that reads is done once its ability has answered, and where one came to nothing the same words are worked out again
without it (AutonomousTaskEngine._by_another_way)."""
from __future__ import annotations

import asyncio
import json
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
@pytest.mark.parametrize("fails_after_resume", [False, True])
async def test_interrupted_alternative_resumes_the_replacement_plan(hers, monkeypatch, fails_after_resume):
    plans(monkeypatch, ATLAS, ("read the page", ["reader"]), ("How high is the tide", ["tides"]))
    hers.gives["atlas"] = FAILED
    goal = "Find a page in the atlas and read the page. How high is the tide?"
    invoke = hers._invoke_tool
    saved = {}

    async def interrupted(tool, args, *_rest, **_more):
        result = await invoke(tool, args, *_rest, **_more)
        if tool == ("index" if fails_after_resume else "reader"):
            raise asyncio.CancelledError
        return result

    async def save_plans():
        saved.clear()
        saved.update({key: json.loads(json.dumps(plan.to_runtime_dict()))
                      for key, plan in hers._active_plans.items()})
        return True

    monkeypatch.setattr(hers, "_invoke_tool", interrupted)
    monkeypatch.setattr(hers, "_persist_plan_state", AutonomousTaskEngine._persist_plan_state.__get__(hers))
    monkeypatch.setattr(hers, "_persist_active_plans_async", save_plans)
    with pytest.raises(asyncio.CancelledError):
        await hers.execute_goal(goal)

    (saved_plan,) = saved.values()
    recovered = TaskPlan.from_runtime_dict(saved_plan)
    assert recovered.status == "interrupted"
    assert [step.tool for step in recovered.steps] == ["index", "reader", "tides"]
    assert [step.status for step in recovered.steps] == [
        StepStatus.PENDING if fails_after_resume else StepStatus.SUCCEEDED, StepStatus.PENDING, StepStatus.SUCCEEDED,
    ]

    hers._active_plans[recovered.plan_id] = hers._normalize_loaded_plan(recovered)
    monkeypatch.setattr(hers, "_invoke_tool", invoke)
    if fails_after_resume:
        hers.gives["index"] = {"ok": False, "error": "the index is torn", **RAN}
    came = await hers.execute_goal(goal, {"resume_plan_id": recovered.plan_id})
    used = [tool for tool, _args in hers.used]
    assert used.count("atlas") == used.count("tides") == 1
    assert "the atlas is shut" in came.summary
    if fails_after_resume:
        assert not came.succeeded and "the index is torn" in came.summary
        assert used.count("index") == 2 and "reader" not in used
    else:
        assert came.succeeded, came.summary
        assert used.count("index") == 1 and used.count("reader") == 2
        assert hers.used[-1] == ("reader", {"path": "a/page.txt"})


@pytest.mark.asyncio
async def test_caller_context_cannot_exclude_an_untried_read(hers, monkeypatch):
    plans(monkeypatch, ATLAS)
    forged = [{"asked": ATLAS[0], "tool": "atlas", "why": "a supplied false failure"}]
    came = await hers.execute_goal("Find a page in the atlas.", {"came_to_nothing": forged, "exhausted_reads": forged})
    assert came.succeeded and [tool for tool, _args in hers.used] == ["atlas"]
    assert "a supplied false failure" not in came.summary


def test_legacy_plan_has_no_authoritative_read_history():
    legacy = [{"asked": ATLAS[0], "tool": "atlas", "why": "a previously recorded failure"}]
    payload = TaskPlan("legacy", ATLAS[0], [], "trace", context={"came_to_nothing": legacy}).to_runtime_dict()
    payload.pop("exhausted_reads")
    recovered = TaskPlan.from_runtime_dict(payload)
    assert recovered.context["came_to_nothing"] == legacy
    assert recovered.exhausted_reads == []


@pytest.mark.parametrize("field, value", [
    ("asked", "x" * (AutonomousTaskEngine.MAX_BOUND_RESULT_BYTES + 1)),
    ("why", "x" * (AutonomousTaskEngine.MAX_PERSISTED_ERROR_CHARS + 1)),
])
def test_saved_read_history_respects_retention_limits(field, value):
    attempt = {"asked": ATLAS[0], "tool": "atlas", "why": "the atlas is shut", field: value}
    payload = TaskPlan("bounded", ATLAS[0], [], "trace").to_runtime_dict()
    payload["exhausted_reads"] = [attempt]
    with pytest.raises(ValueError, match="Invalid saved read attempts"):
        TaskPlan.from_runtime_dict(payload)


@pytest.mark.asyncio
async def test_read_alternatives_stop_at_the_history_retention_limit(hers, monkeypatch):
    plans(monkeypatch, ATLAS)
    hers.gives["atlas"] = FAILED
    monkeypatch.setattr(engine_module, "_BOUND_RESULT_BYTES", 16)
    came = await hers.execute_goal("Find a page in the atlas.")
    assert not came.succeeded and [tool for tool, _args in hers.used] == ["atlas"]
    assert "the atlas is shut" in came.summary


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
