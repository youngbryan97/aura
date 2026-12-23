"""An objective in any words becomes steps of her own abilities, with no model asked (core/cognition/working_out_how.py and
core/agency/steps_worked_out.py): which are called for, what each is given, and what is said where something is open."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel, Field

from core.agency import steps_worked_out as joined
from core.agency.autonomous_task_engine import AutonomousTaskEngine, StepStatus, TaskPlan, TaskStep
from core.agency.task_result_bindings import NamedText, ResultBinding, TheOneCalled, named_port
from core.cognition import working_out_how as planner
from core.language.english_grammar import parse
from core.skills.what_each_gives import named_in_its_code

pytestmark = pytest.mark.skipif(parse("Read this.") is None, reason="there is no English grammar here")


class Where(BaseModel):
    path: str = Field(description="Where the page is kept")


class Nothing(BaseModel):
    pass


class Finder:
    input_model = Nothing

    async def execute(self, params, context):
        return {"ok": True, "path": "a/page.txt", "pages": [{"path": "a/page.txt", "line": 3}]}


class Reader:
    input_model = Where

    async def execute(self, params, context):
        return {"ok": True, "words": "what it says"}


def skill(name, what_for, of, scope="read_only"):
    return SimpleNamespace(name=name, description=what_for, enabled=True, effect_scope=scope, input_model=of.input_model,
                           skill_class=of, module_path=of.__module__, class_name=of.__name__, instance=None)


CATALOG = {"finder": skill("finder", "Find a page in the atlas.", Finder), "reader": skill("reader", "Read a page that was found.", Reader),
           "painter": skill("painter", "Paint a page.", Finder, "read_write_artifacts")}


def planned(monkeypatch, *steps, less_sure=()):
    monkeypatch.setattr(planner, "worked_out", lambda said, purposes, called_for=0.0, down_to=None: [
        planner.Planned(way, words, (), 1.0, said.index(words), sure) for some, sure in ((steps, True), (less_sure, False))
        for way, words in some])


def test_the_best_steps_are_found_exactly_and_no_ability_is_taken_twice():
    rng = np.random.default_rng(19)
    for _ in range(60):
        odds = rng.normal(-1.0, 2.0, size=(3, 4))
        steps = planner._best_steps(odds)
        assert len({ability for ability, _part in steps}) == len(steps)
        assert [part for _ability, part in steps] == sorted(part for _ability, part in steps)

        def worth(chosen):
            return (sum(odds[part, ability] - planner.EACH_STEP for ability, part in chosen)
                    - planner.SAME_PART * (len(chosen) - len({part for _ability, part in chosen})))

        # Every way there is of giving each ability one part or none.
        every = [[(a, p) for a, p in enumerate((index // 4 ** a) % 4 for a in range(4)) if p < 3] for index in range(4 ** 4)]
        assert worth(steps) == pytest.approx(max(worth(one) for one in every))


def test_each_act_asked_keeps_its_own_words_and_what_hangs_off_them():
    said = "Look up who designed the Forth Bridge and print the answer."
    asked = planner.what_is_asked(said)
    assert [said[at:at + len(words)] for words, at in asked] == [words for words, _at in asked]
    assert [words for words, _at in asked] == ["Look up who designed the Forth Bridge", "print the answer"]
    # One act, whose clause has two verbs of its own.
    assert [words for words, _at in planner.what_is_asked("Find a man who sings and dances.")] == ["Find a man who sings and dances"]


@pytest.mark.parametrize("said, asks", [
    ("What time is it, and how are you running right now?", ["What time is it", "how are you running right now"]),
    ("Look up the Forth Bridge, and what time is it?", ["Look up the Forth Bridge", "what time is it"]),
    ("How long is the Forth Bridge, and who built it?", ["How long is the Forth Bridge", "who built it"]),
    # What is only told is not asked.
    ("The bridge is old. Find out when it was built.", ["Find out when it was built"]),
    ("Find where leases are handled in the source and read that file.", ["Find where leases are handled in the source", "read that file"]),
    ("Tell me what you are working on and how it is going.", ["Tell me what you are working on and how it is going"]),
])
def test_everything_asked_is_found_whatever_verb_it_rests_on(said, asks):
    assert [words for words, _at in planner.what_is_asked(said)] == asks


def test_nothing_is_planned_where_her_readers_are_not_there(monkeypatch):
    monkeypatch.setattr(planner, "_vectors", lambda texts: None)
    assert planner.worked_out("Find a page.", {"finder": "Find a page in the atlas."}) is None


def test_a_step_takes_what_it_lacks_from_the_step_before_that_gives_it(monkeypatch):
    planned(monkeypatch, ("finder", "Find a page in the atlas"), ("reader", "read the page"))
    found = joined.steps_worked_out("Find a page in the atlas and read the page.", CATALOG)
    assert [step.tool for step in found.steps] == ["finder", "reader"]
    assert found.steps[1].takes == {"path": (0, "path")} and found.steps[1].after == (0,)


@pytest.mark.parametrize(("scope", "joiner", "expected"), [
    ("read_only", "and", 1),
    ("read_only", "then", 2),
    ("read_write_artifacts", "and", 2),
])
def test_only_unordered_read_calls_can_share_an_observation(monkeypatch, scope, joiner, expected):
    from core.cognition import operation_requests

    part = "Find a page in the atlas"
    catalog = {"finder": skill("finder", part, Finder, scope)}
    monkeypatch.setattr(operation_requests, "read_operations", lambda *_: (
        SimpleNamespace(name="finder", arguments={}),
    ))
    found = joined.steps_worked_out(f"{part}, {joiner} {part.lower()}.", catalog)
    assert found is not None and not found.still_open
    assert [step.tool for step in found.steps] == ["finder"] * expected
    if joiner == "then":
        assert found.steps[1].after == (0,)


def test_two_prior_results_leave_an_unnamed_input_open(monkeypatch):
    first = "Find a page in the atlas"
    second = "Find a page in the guide"
    reader = "read the page"
    planned(monkeypatch, ("finder", first), ("guide", second), ("reader", reader))
    found = joined.steps_worked_out(
        f"{first}, {second}, and {reader}.",
        {**CATALOG, "guide": skill("guide", "Find a page in the guide.", Finder)},
    )
    assert found.steps == ()
    assert "Which path" in found.still_open
    assert first in found.still_open and second in found.still_open


def test_what_is_left_open_is_said_and_nothing_is_run(monkeypatch):
    planned(monkeypatch, ("reader", "Read the page"))
    missing = joined.steps_worked_out("Read the page.", CATALOG)
    assert missing.steps == () and "path" in missing.still_open
    # A word of the request the step would pass over.
    planned(monkeypatch, ("finder", "Find a page about otters"))
    over = joined.steps_worked_out("Find a page about otters.", CATALOG)
    assert over.steps == () and "otters" in over.still_open
    # A part that nothing does.
    planned(monkeypatch, ("finder", "Find a page in the atlas"))
    part = joined.steps_worked_out("Find a page in the atlas and wash the car.", CATALOG)
    assert part.steps == () and "wash the car" in part.still_open


def test_the_planner_alone_never_starts_anything_that_changes_something(monkeypatch):
    planned(monkeypatch, ("painter", "Paint a page"))
    found = joined.steps_worked_out("Paint a page.", CATALOG)
    assert found.steps == () and found.still_open


def test_a_less_sure_choice_stands_only_where_it_fits_all_that_is_said(monkeypatch):
    said = "Find a page in the atlas."
    # One that changes something and one with an input missing are passed by, however likely.
    planned(monkeypatch, less_sure=[("painter", said[:-1]), ("reader", said[:-1]), ("finder", said[:-1])])
    assert [step.tool for step in joined.steps_worked_out(said, CATALOG).steps] == ["finder"]
    # With a word it would leave out, it does not fit, and what was said is nobody's to plan.
    over = "Find a page about otters."
    planned(monkeypatch, less_sure=[("finder", over[:-1])])
    assert joined.steps_worked_out(over, CATALOG) is None
    # Beside a step that is settled, what nothing fits is still said.
    both = "Find a page in the atlas and wash the car."
    planned(monkeypatch, ("finder", "Find a page in the atlas"), less_sure=[("reader", "wash the car")])
    assert "wash the car" in joined.steps_worked_out(both, CATALOG).still_open


def test_those_it_is_less_sure_of_come_after_and_only_for_parts_with_no_step(monkeypatch):
    parts = planner._parts_of("Find the page and wash the car.")
    assert len(parts) == 2
    monkeypatch.setattr(planner, "_odds", lambda said, parts, purposes: (["a", "b", "c"], np.array([[2.0, -2.0, -9.0], [-9.0, -3.0, -2.5]])))
    found = planner.worked_out("Find the page and wash the car.", {"a": "a", "b": "b", "c": "c"}, called_for=-1.0, down_to=-3.5)
    assert [(one.way, one.sure) for one in found] == [("a", True), ("c", False), ("b", False)]
    assert [one.way for one in planner.worked_out("Find the page and wash the car.", {"a": "a", "b": "b", "c": "c"}, called_for=-1.0)] == ["a"]


def test_nothing_called_for_is_no_plan(monkeypatch):
    planned(monkeypatch)
    assert joined.steps_worked_out("I love the sea.", CATALOG) is None


def test_what_a_skill_gives_is_read_from_its_code():
    from core.skills.her_draft import ReadSourceSkill

    assert "path" in named_in_its_code(ReadSourceSkill) and "ok" not in named_in_its_code(ReadSourceSkill)


def test_one_thing_by_a_name_is_taken_and_two_are_not():
    path = TheOneCalled("path")
    assert path({"ok": True, "path": "a"}) == "a"
    assert path({"ok": True, "rows": [{"path": "a"}, {"path": "a"}]}) == "a"
    for other in ({"ok": True, "rows": [{"path": "a"}, {"path": "b"}]}, {"ok": True}, {"ok": False, "path": "a"}, "a", {"ok": True, "path": 3}):
        with pytest.raises(ValueError):
            path(other)
    assert named_port("path").identity() != named_port("url").identity() and named_port("path").annotation is NamedText


def engine_with(monkeypatch, catalog):
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda **_: catalog)
    return AutonomousTaskEngine(None)


def admitted(engine, tool, arguments, goal):
    from core.cognition.operation_requests import registered_operation_contract

    return registered_operation_contract(tool, CATALOG[tool], arguments, goal).digest


def test_an_earlier_result_reaches_a_step_that_reads_and_never_one_that_acts(monkeypatch):
    engine, goal = engine_with(monkeypatch, CATALOG), "Find a page in the atlas and read the page."
    for tool, allowed in (("reader", True), ("painter", False)):
        first = TaskStep("s0", "find", "finder", {}, "done", bound_operation_digest=admitted(engine, "finder", {}, goal))
        second = TaskStep("s1", "use", tool, {}, "done", depends_on=["s0"], result_bindings={"path": ResultBinding("s0", "path")},
                          bound_operation_digest=admitted(engine, tool, {}, goal))
        plan = TaskPlan("p", goal, [first, second], "")
        engine._capture_bound_outputs(first, plan, {"ok": True, "path": "a/page.txt"})
        first.status, first.verified = StepStatus.SUCCEEDED, True
        given = engine._resolve_step_args(second.args, plan, second, input_digests={})
        assert given == {"path": "a/page.txt"}
        if allowed:
            assert engine._verify_bound_operation(plan, second, given) == "read_only"
        else:
            with pytest.raises(ValueError, match="cannot be acted on"):
                engine._verify_bound_operation(plan, second, given)
        # One that was not admitted under its contract takes nothing.
        second.bound_operation_digest = ""
        with pytest.raises(ValueError, match="compatible declared output"):
            engine._resolve_step_args(second.args, plan, second, input_digests={})


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", [
    "Read the page after finding a page in the atlas.",
    "After finding a page in the atlas, read the page.",
    "Read the page once you have found a page in the atlas.",
])
async def test_the_general_planner_routes_a_normalized_prerequisite_and_its_result(monkeypatch, goal):
    engine = engine_with(monkeypatch, CATALOG)

    def rate_clauses(said, purposes, **_):
        assert said.casefold() == "find a page in the atlas. read the page."
        return [planner.Planned("finder", "find a page in the atlas", (), 1.0, 0),
                planner.Planned("reader", "read the page", (), 1.0, said.casefold().index("read"))]

    monkeypatch.setattr(planner, "worked_out", rate_clauses)
    plan = await engine._decompose_goal(goal, "reordered", {})
    first, second = plan.steps
    assert (first.tool, second.tool) == ("finder", "reader")
    assert second.depends_on == [first.step_id]
    assert second.result_bindings == {"path": ResultBinding(first.step_id, "path")}
    assert plan.goal == goal


@pytest.mark.asyncio
async def test_the_engine_plans_it_only_where_nothing_else_of_hers_did(monkeypatch):
    engine = engine_with(monkeypatch, CATALOG)
    planned(monkeypatch, ("finder", "Find a page in the atlas"), ("reader", "read the page"))
    goal = "Find a page in the atlas and read the page."
    plan = await engine._decompose_goal(goal, "p", {})
    assert [(step.tool, step.depends_on) for step in plan.steps] == [("finder", []), ("reader", ["p_s0"])]
    assert all(step.bound_operation_digest for step in plan.steps)
    # What only reports does no more than reading does, and what does more is not one of several steps.
    for scope, steps in (("status", 2), ("external_io", 0)):
        telling = {**CATALOG, "finder": skill("finder", "Find a page in the atlas.", Finder, scope)}
        with monkeypatch.context() as other:
            told = engine_with(other, telling)
            planned(other, ("finder", "Find a page in the atlas"), ("reader", "read the page"))
            assert len((await told._decompose_goal(goal, "p", {})).steps) == steps, scope
    # A goal of her own is worked at by her, as before.
    hers = await engine._decompose_goal(goal, "p", {"requested_by": "aura", "initiative": {"id": "one"}})
    assert hers.steps == [] and hers.context.get("not_planned")
    # What another builder of hers plans is kept.
    kept = TaskPlan("p", goal, [TaskStep("p_s0", "x", "finder", {}, "done")], "")
    monkeypatch.setattr(engine, "_build_bound_operation_plan", lambda *_: kept)
    assert await engine._decompose_goal(goal, "p", {}) is kept


def test_an_ordinary_plan_carries_the_single_compatible_observed_number(monkeypatch):
    class VisitorCount(BaseModel):
        count: int

    class Counter:
        input_model = Nothing
        result_model = VisitorCount

    class TextCount(BaseModel):
        count: str

    class Recorder:
        input_model = Nothing
        result_model = TextCount

    class Interpreter:
        input_model = VisitorCount

    catalog = {
        "recorder": skill("recorder", "Read a visitor count in the notes.", Recorder),
        "counter": skill("counter", "Count the visitors.", Counter),
        "interpreter": skill("interpreter", "Explain the count.", Interpreter),
    }
    engine = engine_with(monkeypatch, catalog)
    goal = "Read a visitor count in the notes, count the visitors, and explain the count."
    planned(monkeypatch, ("recorder", "Read a visitor count in the notes"),
            ("counter", "count the visitors"), ("interpreter", "explain the count"))
    monkeypatch.setattr("core.cognition.invoking_herself.skills_ready_to_be_asked_for", lambda: catalog)
    plan = engine._build_worked_out_plan(goal, "measured", {})
    assert plan is not None
    _, measured, interpreter = plan.steps
    assert interpreter.result_bindings == {"count": ResultBinding(measured.step_id, "count")}
    with pytest.raises(ValueError, match="wrong type"):
        engine._capture_bound_outputs(measured, plan, {"ok": True, "count": False})
    with pytest.raises(ValueError, match="wrong type"):
        engine._capture_bound_outputs(measured, plan, {"ok": True, "count": "0"})
    engine._capture_bound_outputs(measured, plan, {"ok": True, "count": 0})
    measured.status, measured.verified = StepStatus.SUCCEEDED, True
    arguments = engine._resolve_step_args(interpreter.args, plan, interpreter)
    assert type(arguments["count"]) is int and arguments["count"] == 0
    assert engine._verify_bound_operation(plan, interpreter, arguments) == "read_only"
    with monkeypatch.context() as changed:
        changed.setattr(Counter, "result_model", TextCount)
        with pytest.raises(ValueError, match="compatible declared output"):
            engine._resolve_step_args(interpreter.args, plan, interpreter)
    measured.observed_outputs["count"] = 1
    with pytest.raises(ValueError, match="different result"):
        engine._resolve_step_args(interpreter.args, plan, interpreter)


def test_a_second_clause_can_bind_the_same_ability_to_its_own_operand(monkeypatch):
    from typing import Annotated

    from core.runtime.argument_types import InquiryContent

    class ReferenceQuery(BaseModel):
        query: Annotated[str, InquiryContent(topic_particles=frozenset({("look", "up")}))]

    class Reference:
        input_model = ReferenceQuery

    catalog = {"reference": skill("reference", "Look up facts in a reference.", Reference)}
    first, second = "Look up the depth of the lake", "look up the height of the ridge"
    monkeypatch.setattr(joined, "_declared_topic_reader", lambda *_: None)
    planned(monkeypatch, ("reference", first), less_sure=[("reference", second)])
    result = joined.steps_worked_out(f"{first} and {second}.", catalog)
    assert result is not None and not result.still_open
    assert [step.arguments for step in result.steps] == [
        {"query": "the depth of the lake"}, {"query": "the height of the ridge"},
    ]


def test_new_readers_can_claim_an_affirmative_operation_from_their_schema(monkeypatch):
    from typing import Annotated

    from core.runtime.argument_types import InquiryContent

    class ReferenceQuery(BaseModel):
        topic: Annotated[str, InquiryContent(topic_particles=frozenset({("dig", "up")}))]

    class Reference:
        input_model = ReferenceQuery

    catalog = {"index": skill("index", "Find an entry in the reference index.", Reference)}
    catalog["index"].schema_def = ReferenceQuery.model_json_schema()
    first, second = "Dig up the archive date", "dig up the collection title"
    monkeypatch.setattr(planner, "worked_out", lambda *_args, **_kwargs: pytest.fail("no ranking is needed"))
    found = joined.steps_worked_out(f"{first} and {second}.", catalog)
    assert found is not None and not found.still_open
    assert [step.arguments for step in found.steps] == [
        {"topic": "the archive date"}, {"topic": "the collection title"},
    ]
    assert joined._declared_topic_reader("Do not dig up the archive date.", catalog) is None
    assert joined._declared_topic_reader("Dig up its archive date.", catalog) is None
    other = skill("other", "Find an entry in a different index.", Reference)
    other.schema_def = ReferenceQuery.model_json_schema()
    assert joined._declared_topic_reader(first, {**catalog, "other": other}) is None
