"""A goal of hers ends by what was done and by who still holds it, and an ended one does not come back
(core/goals/what_ends_a_goal.py).

Bryan, 30 November 2026: "anything else she can do or clear should be cleared instead of hanging around or coming back.
it's ok for her to be done with a goal. generally." Every goal here is made up.
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from types import SimpleNamespace

import pytest

from core.goals.goal_engine import GoalEngine
from core.goals.what_ends_a_goal import COPY, DONE, DONE_ALREADY, PUT_DOWN, WORK_GONE, worded
from core.state.aura_state import AuraState

pytestmark = pytest.mark.unit

DAY = 86400.0


@pytest.fixture
def her(monkeypatch, tmp_path):
    """Her goals in a store of their own, and what holds them: changed by a test, and asked afresh each time."""
    state = AuraState()
    holds = SimpleNamespace(plans=[], promises=[], state=state, engine_there=True)

    def service(name, default=None):
        if name == "task_engine" and holds.engine_there:
            return SimpleNamespace(get_active_plans=lambda: [{"plan_id": one} for one in holds.plans])
        if name == "state_repo" and holds.state is not None:
            return SimpleNamespace(_current=holds.state)
        return default

    import core.agency.commitment_engine as commitments

    monkeypatch.setattr("core.goals.goal_engine.ServiceContainer.get", staticmethod(service))
    monkeypatch.setattr(commitments, "get_commitment_engine", lambda: SimpleNamespace(_commitments={
        one: SimpleNamespace(id=one, status=commitments.CommitmentStatus.ACTIVE) for one in holds.promises}))
    path = str(tmp_path / "goals.db")
    engines: list[GoalEngine] = []

    def begins() -> GoalEngine:
        """Her goals as a run of hers opens them: what is in the store was left there by the run before."""
        while engines:
            engines.pop().close()
        engines.append(GoalEngine(db_path=path))
        engines[0]._began = time.time() + 1.0
        return engines[0]

    yield SimpleNamespace(begins=begins, holds=holds, state=state)
    while engines:
        engines.pop().close()


def _made(engine: GoalEngine, objective: str, *, days_ago: float = 1.0, status: str = "in_progress", **fields) -> str:
    """A goal as it stands in the store, whatever the rule that merges a new one with an open one would do with it."""
    record = engine._upsert_goal(name=objective, objective=f"{objective} {time.monotonic_ns()}", status=status, **fields)
    at = time.time() - days_ago * DAY
    engine._conn.execute("UPDATE goals SET objective = ?, created_at = ?, updated_at = ?, completed_at = CASE WHEN "
                         "completed_at IS NULL THEN NULL ELSE ? END WHERE id = ?",
                         (objective, at, at, at, record.id))
    engine._conn.commit()
    return record.id


def _how(engine: GoalEngine, goal_id: str) -> tuple[str, str]:
    goal = engine.get_goal(goal_id)
    return goal["status"], (goal["metadata"].get("brought_out") or {}).get("because", "")


# ── copies ──────────────────────────────────────────────────────────────────


def test_copies_of_one_goal_end_and_the_one_kept_is_the_same_every_time(her) -> None:
    """LIVE 30 November 2026, five copies of one goal had traded places as the one kept since August. Marking the
    others changed them, and the one kept was the one changed last."""
    engine = her.begins()
    copies = [_made(engine, "Sort the seed packets by month", days_ago=9 - n, source="garden", status="queued")
              for n in range(5)]
    before = engine.get_goal(copies[0])["updated_at"]
    ended = engine.end_what_was_left_open()
    assert {(one.goal_id, one.because, one.by) for one in ended} == {(one, COPY, copies[0]) for one in copies[1:]}
    assert engine.get_goal(copies[0])["status"] == "queued" and engine.get_goal(copies[0])["updated_at"] == before
    for _ in range(3):
        engine = her.begins()
        assert engine.end_what_was_left_open() == []
        assert [_how(engine, one)[0] for one in copies] == ["queued"] + ["abandoned"] * 4


def test_the_copy_kept_is_the_one_that_is_held_and_then_the_furthest_on(her) -> None:
    engine = her.begins()
    first = _made(engine, "Repaint the garden gate", days_ago=5, status="queued")
    further = _made(engine, "repaint  the garden gate.", days_ago=3, status="queued", steps_done=2, steps_total=4)
    on_it = _made(engine, "Repaint the garden gate", days_ago=1, plan_id="plan-of-the-gate")
    her.holds.plans = ["plan-of-the-gate"]
    assert {one.by for one in engine.end_what_was_left_open()} == {on_it}
    assert _how(engine, on_it) == ("in_progress", "")
    assert _how(engine, first) == _how(engine, further) == ("abandoned", COPY)


@pytest.mark.asyncio
async def test_no_word_is_left_out_when_two_goals_are_told_apart(her) -> None:
    """The words it once left out were "a", "on", "to", "and" and the like, and they change what is asked."""
    engine = her.begins()
    assert worded("Turn on the lamp") != worded("Turn the lamp")
    both = [(await engine.add_goal(words))["id"] for words in ("Turn on the lamp", "Turn the lamp")]
    assert len(set(both)) == 2
    assert engine.end_what_was_left_open() == []
    assert [_how(engine, one)[0] for one in both] == ["queued", "queued"]


def test_unreconciled_plan_survives_recovery_and_unrelated_completion(her) -> None:
    engine = her.begins()
    blocked = _made(engine, "Update the procedure", plan_id="first", status="blocked",
                    metadata={"manual_reconciliation_required": True})
    _made(engine, "Update the procedure", plan_id="second", status="completed", steps_done=1, steps_total=1)
    _made(engine, "Update the procedure", project_id="studio", status="queued")
    assert engine.end_what_was_left_open() == []
    assert _how(engine, blocked) == ("blocked", "")


# ── done ────────────────────────────────────────────────────────────────────


def test_a_goal_done_under_another_record_after_it_was_taken_up_ends(her) -> None:
    engine = her.begins()
    left = _made(engine, "Label the spare keys", days_ago=6, status="queued")
    done = _made(engine, "Label the spare keys", days_ago=2, status="completed", steps_done=3, steps_total=3)
    (ended,) = engine.end_what_was_left_open()
    assert (ended.goal_id, ended.because, ended.by) == (left, DONE_ALREADY, done)


def test_one_taken_up_again_since_is_not_done(her) -> None:
    """What was done is looked for as far back as the goal she took up first. Without one from before either was done,
    neither would be found, and nothing here would ask when each was taken up."""
    engine = her.begins()
    _made(engine, "Oil the gate", days_ago=9, status="queued")
    _made(engine, "Water the fern", days_ago=2, status="completed", steps_done=1, steps_total=1)
    made_since = _made(engine, "Water the fern", days_ago=1, status="queued")
    _made(engine, "Feed the cat", days_ago=3, status="completed", steps_done=1, steps_total=1)
    taken_up_since = _made(engine, "Feed the cat", days_ago=6, status="queued",
                           metadata={"taken_up_at": time.time() - DAY})
    assert engine.end_what_was_left_open() == []
    assert _how(engine, made_since)[0] == _how(engine, taken_up_since)[0] == "queued"


def test_what_was_called_done_and_shows_nothing_ends_no_other(her) -> None:
    """A goal was called done where its tick ended, and 154 of one kind were, whatever had been done."""
    engine = her.begins()
    left = _made(engine, "Learn the new bus times", days_ago=6, status="queued")
    _made(engine, "Learn the new bus times", days_ago=2, status="completed")
    assert engine.end_what_was_left_open() == [] and _how(engine, left)[0] == "queued"


def test_one_left_open_with_every_step_done_is_done(her) -> None:
    engine = her.begins()
    every = _made(engine, "Back up the photographs", plan_id="lost", steps_done=4, steps_total=4)
    engine.end_what_was_left_open()
    assert _how(engine, every) == ("completed", DONE) and engine.get_goal(every)["completed_at"]


# ── its work is gone ────────────────────────────────────────────────────────


@pytest.mark.parametrize("source", ["task_engine", "commitment_verifier_inline", "something of hers made later"])
@pytest.mark.parametrize("status", ["in_progress", "paused", "blocked", "queued"])
def test_work_left_by_the_run_before_ends_whoever_gave_it(her, source, status) -> None:
    """The sweep that did this looked at one source alone, and only ever left a goal blocked, which is open."""
    engine = her.begins()
    gone = _made(engine, "Find a quieter fan", days_ago=90, source=source, status=status, task_id="a task")
    kept = _made(engine, "Draw up the rota", days_ago=90, source=source, status=status, plan_id="a plan")
    her.holds.plans = ["a plan"]
    engine.end_what_was_left_open()
    assert _how(engine, gone) == ("abandoned", WORK_GONE) and _how(engine, kept) == (status, "")


def test_a_goal_that_rests_on_a_promise_is_kept_while_the_promise_is(her) -> None:
    engine = her.begins()
    promised = _made(engine, "Send the minutes round", task_id="gone", commitment_id="promise")
    her.holds.promises = ["promise"]
    assert engine.end_what_was_left_open() == []
    her.holds.promises = []
    assert [one.goal_id for one in her.begins().end_what_was_left_open()] == [promised]


def test_where_what_may_hold_a_goal_cannot_be_asked_it_is_left_and_asked_again(her) -> None:
    engine = her.begins()
    unknown = _made(engine, "Mend the bicycle light", task_id="a task")
    sure = _made(engine, "Tidy the tool drawer", source="executive_authority")
    her.holds.engine_there = False
    her.holds.state = None
    assert engine.end_what_was_left_open() == []
    her.holds.state = her.state
    assert [one.goal_id for one in engine.end_what_was_left_open()] == [sure]
    assert _how(engine, unknown) == ("in_progress", "")
    her.holds.engine_there = True
    assert [one.goal_id for one in engine.end_what_was_left_open()] == [unknown]
    # Every part could be asked, so what is there now is this run's own.
    _made(engine, "Wind the clock", task_id="another task")
    assert engine.end_what_was_left_open() == []


def test_work_of_this_run_is_its_own_to_end(her) -> None:
    engine = her.begins()
    engine._began = time.time() - 60.0
    now = engine._upsert_goal(name="Sharpen the pencils", objective="Sharpen the pencils", status="in_progress",
                              task_id="begun a moment ago")
    assert engine.end_what_was_left_open() == [] and _how(engine, now.id) == ("in_progress", "")


def test_how_old_a_goal_is_ends_nothing(her) -> None:
    engine = her.begins()
    old = _made(engine, "Grow a lemon tree", days_ago=4000, status="queued")
    assert engine.end_what_was_left_open() == [] and _how(engine, old)[0] == "queued"


def test_one_she_always_has_and_one_that_is_part_of_another_are_not_ended_here(her) -> None:
    engine = her.begins()
    kept = [_made(engine, f"Keep the workshop going, part {n}", source="executive_authority", **tie)
            for n, tie in enumerate(({"metadata": {"default_goal": True}}, {"project_id": "workshop"},
                                     {"parent_goal_id": "whole"}, {"intention_id": "meant"}))]
    assert engine.end_what_was_left_open() == [] and engine.turned_to("") == []
    assert {_how(engine, one) for one in kept} == {("in_progress", "")}


# ── her objective ───────────────────────────────────────────────────────────


def test_what_she_turned_from_before_this_run_is_let_go_or_set_aside(her) -> None:
    """LIVE 30 November 2026: 21 goals taken up as her objective were all in progress, 20 with nothing done toward
    them, the oldest for 146 days."""
    engine = her.begins()
    made = {"source": "executive_authority"}
    nothing = _made(engine, "Wonder about tides", days_ago=146, progress=0.8, **made)
    some = _made(engine, "Map the footpaths", days_ago=100, evidence=["receipt-of-a-walk"], **made)
    on_now = _made(engine, "Learn a knot", days_ago=50, **made)
    her.state.cognition.modifiers["current_goal_id"] = on_now
    engine.end_what_was_left_open()
    assert _how(engine, nothing) == ("abandoned", PUT_DOWN)
    assert _how(engine, some) == ("paused", PUT_DOWN) and engine.get_goal(some)["completed_at"] is None
    assert _how(engine, on_now) == ("in_progress", "")


def test_turning_to_another_puts_down_every_one_she_had_and_nothing_else(her) -> None:
    engine = her.begins()
    had = [_made(engine, words, source="executive_authority") for words in ("Count the swifts", "Name the clouds")]
    asked = _made(engine, "Book the dentist", source="garden")
    queued = _made(engine, "Read about moss", source="executive_authority", status="queued")
    to = _made(engine, "Sketch the harbour", source="executive_authority")
    assert {one.goal_id for one in engine.turned_to(to)} == set(had)
    assert [_how(engine, one)[0] for one in (to, asked, queued)] == ["in_progress", "in_progress", "queued"]
    assert [one.goal_id for one in engine.turned_to("")] == [to]


def test_a_goal_changed_while_it_was_being_looked_at_is_left(her) -> None:
    engine = her.begins()
    moved = _made(engine, "Press the flowers", source="executive_authority")
    read = engine._find_existing_record(goal_id=moved)
    engine._upsert_goal(goal_id=moved, name=read.name, objective=read.objective, status="in_progress",
                        source=read.source, evidence=["pressed the first"])
    from core.goals.what_ends_a_goal import put_down

    assert engine._bring_out([put_down(read)], {moved: read}) == [] and _how(engine, moved) == ("in_progress", "")


class _Goals:
    def __init__(self) -> None:
        self.settled: list[tuple[str, str]] = []
        self.turned: list[str] = []

    async def add_goal(self, name, **_how):
        return {"id": f"goal of {name}", "status": "in_progress"}

    def get_goal(self, goal_id):
        return {"id": goal_id, "status": "in_progress"}

    async def update_goal_status(self, goal_id, *, status, **_how):
        self.settled.append((goal_id, status))

    def turned_to(self, goal_id):
        self.turned.append(goal_id)


def _authority(monkeypatch, goals):
    from core.consciousness import executive_authority as module

    monkeypatch.setattr(module.ServiceContainer, "get",
                        staticmethod(lambda name, default=None: goals if name == "goal_engine" else default))
    return module.ExecutiveAuthority(None)


def _on(goal: str) -> AuraState:
    state = AuraState()
    state.cognition.current_objective = goal
    state.cognition.modifiers["current_objective_binding"] = {"goal_id": f"goal of {goal}",
                                                               "attention_policy": "interruptible"}
    return state


@pytest.mark.parametrize("reason", ["tick_cycle_complete", "no failure was found", "the error log was read"])
def test_a_tick_that_ends_is_not_a_goal_done_whatever_words_are_in_its_reason(monkeypatch, reason) -> None:
    from core.consciousness import agency_comparator

    goals = _Goals()
    authority = _authority(monkeypatch, goals)
    comparator = agency_comparator.AgencyComparator()
    comparator.emit_efference("executive_authority", {"goal_completed": 1.0}, action_goal="Hum a tune")
    monkeypatch.setattr(agency_comparator, "get_agency_comparator", lambda: comparator)
    after, decision = asyncio.run(authority.complete_current_objective(_on("Hum a tune"), reason))
    assert goals.settled == [] and goals.turned == [""]
    assert decision["action"] == "put_down" and after.cognition.current_objective is None
    assert comparator.get_recent_traces() == []
    assert comparator.get_pending_count() == 0


@pytest.mark.parametrize(("done", "status"), [(True, "completed"), (False, "failed")])
def test_one_shown_done_or_failed_is_settled_as_that(monkeypatch, done, status) -> None:
    from core.consciousness import agency_comparator

    goals = _Goals()
    authority = _authority(monkeypatch, goals)
    comparator = agency_comparator.AgencyComparator()
    comparator.emit_efference("executive_authority", {"goal_completed": 1.0}, action_goal="Hum a tune")
    monkeypatch.setattr(agency_comparator, "get_agency_comparator", lambda: comparator)
    _state, decision = asyncio.run(authority.complete_current_objective(_on("Hum a tune"), "a reason", done=done))
    assert goals.settled == [("goal of Hum a tune", status)] and goals.turned == []
    assert decision["action"] == status
    (trace,) = comparator.get_recent_traces()
    assert trace.actual_state["goal_completed"] == float(done)


def test_putting_down_an_objective_keeps_a_separate_intentions_prediction(monkeypatch) -> None:
    from core.consciousness import agency_comparator

    authority = _authority(monkeypatch, _Goals())
    comparator = agency_comparator.AgencyComparator()
    comparator.emit_efference("intention_loop", {"goal_completed": 1.0}, action_goal="Hum a tune")
    monkeypatch.setattr(agency_comparator, "get_agency_comparator", lambda: comparator)
    asyncio.run(authority.complete_current_objective(_on("Hum a tune"), "someone interrupted"))
    assert comparator.get_recent_traces() == []
    assert comparator.get_pending_count() == 1


def test_taking_one_up_turns_her_to_it_and_says_when(monkeypatch) -> None:
    goals = _Goals()
    kept: dict = {}

    async def add_goal(name, **how):
        kept.update(how)
        return {"id": "the new one", "status": "in_progress"}

    goals.add_goal = add_goal
    authority = _authority(monkeypatch, goals)
    began = time.time()
    asyncio.run(authority._bind_objective_to_goal_engine({"goal": "Plant the bulbs", "source": "a want"}))
    assert goals.turned == ["the new one"] and kept["metadata"]["taken_up_at"] >= began


# ── what is said of a goal ──────────────────────────────────────────────────


def test_what_she_says_of_a_goal_moves_it_no_further(her) -> None:
    """A fifth of a goal was counted done each time her last messages had its words in them, and all of it at five."""
    engine = her.begins()
    engine._began = 0.0
    spoken_of = engine._upsert_goal(name="Build a kite", objective="Build a kite", status="paused", source="garden")
    her.state.cognition.working_memory = [{"role": "assistant", "content": "I do want to build a kite."}] * 12
    for _ in range(6):
        asyncio.run(engine.evaluate_goals())
    after = engine.get_goal(spoken_of.id)
    assert (after["status"], after["progress"], after["updated_at"]) == ("paused", 0.0, spoken_of.updated_at)


def test_her_tick_ends_what_was_left_open_and_reading_her_goals_does_not(her) -> None:
    """Her goals are read as she starts, before her state is back to say what she is on."""
    engine = her.begins()
    left = _made(engine, "Mend the gate latch", task_id="gone")
    engine.build_snapshot(include_external=False)
    assert _how(engine, left) == ("in_progress", "")
    asyncio.run(engine.evaluate_goals())
    assert _how(engine, left) == ("abandoned", WORK_GONE)


def test_a_goal_goes_forward_when_something_is_done_toward_it(her) -> None:
    engine = her.begins()
    made = engine._upsert_goal(name="Knit a scarf", objective="Knit a scarf", status="queued")
    assert made.last_progress_at is None

    def again(**fields):
        return engine._upsert_goal(goal_id=made.id, name="Knit a scarf", objective="Knit a scarf",
                                   status="in_progress", **fields).last_progress_at

    assert again() is None and again(progress=0.4) is None
    stepped = again(steps_done=1, steps_total=20)
    assert stepped is not None and again(steps_done=1, steps_total=20) == stepped
    shown = again(evidence=[f"row {n}" for n in range(8)])
    assert shown > stepped
    # As much is kept as before, and one thing of it is new.
    assert again(evidence=[f"row {n}" for n in range(1, 9)]) > shown


def test_her_goals_are_given_as_they_are_with_nothing_telling_her_what_to_do_about_them(her) -> None:
    from core.brain.what_instructs import instructing_sentences

    engine = her.begins()
    _made(engine, "Build a kite", source="garden")
    block = engine.get_context_block()
    assert "Build a kite" in block and "Follow through" not in block
    # A goal may be worded as an order. Nothing else there is one.
    assert all("Build a kite" in said for said in instructing_sentences(block))


def test_a_goal_left_open_is_not_made_what_she_is_on_by_a_change_to_her_goals(her) -> None:
    """Every change to her goals made the first of them her objective, over a resting cycle too."""
    from core.brain.resting_rhythm import RESTING_OBJECTIVE, RESTING_ORIGIN

    engine = her.begins()
    _made(engine, "Find out when the lighthouse was built", days_ago=88.0)
    her.state.cognition.current_objective, her.state.cognition.current_origin = RESTING_OBJECTIVE, RESTING_ORIGIN
    asyncio.run(engine.add_goal("Sort the seed packets", priority=0.6))
    assert {goal["goal"] for goal in her.state.cognition.active_goals} >= {"Find out when the lighthouse was built"}
    assert her.state.cognition.current_objective == RESTING_OBJECTIVE

    her.state.cognition.current_objective = None
    engine._sync_state_view()
    assert her.state.cognition.current_objective is None


@pytest.mark.parametrize("status, taken_up", [("starting", True), ("running", True), ("deferred", False),
                                              ("interrupted", False), ("waiting_for_approval", False),
                                              ("succeeded", False), ("failed", False)])
def test_a_plan_begun_or_running_is_what_she_is_on_and_no_other_plan_is(her, status, taken_up) -> None:
    engine = her.begins()
    her.state.cognition.current_objective, her.state.cognition.current_origin = None, ""
    plan = SimpleNamespace(plan_id="p1", goal="Repot the fern", status=status, steps=[], succeeded_steps=[],
                           final_result="", context={"source": "task_engine"})
    engine.sync_task_plan(plan)
    assert her.state.cognition.current_objective == ("Repot the fern" if taken_up else None)


def test_an_aim_she_always_has_is_not_left_as_what_she_is_on_and_no_goal_is_put_in_its_place(her) -> None:
    engine = her.begins()
    _made(engine, "Wash the windows")
    her.state.cognition.current_objective, her.state.cognition.current_origin = "Maintain system stability", ""
    engine._sync_state_view()
    assert her.state.cognition.current_objective is None


def test_what_a_person_asked_is_kept_when_a_plan_of_her_own_begins(her) -> None:
    engine = her.begins()
    her.state.cognition.current_objective, her.state.cognition.current_origin = "Plan the picnic for Sunday", "user"
    plan = SimpleNamespace(plan_id="p2", goal="Repot the fern", status="running", steps=[], succeeded_steps=[],
                           final_result="", context={"source": "task_engine"})
    engine.sync_task_plan(plan)
    assert her.state.cognition.current_objective == "Plan the picnic for Sunday"


# ── work that is put off ────────────────────────────────────────────────────


class _PutsOff:
    """A task engine that cannot plan: it says what it waits for, as the real one does."""

    def __init__(self, reason: str = "another turn", after_s: float = 0.0) -> None:
        self.asked: list[str] = []
        self.reason, self.after_s = reason, after_s

    async def execute(self, goal, context=None):
        from core.agency.autonomous_task_engine import TaskResult
        from core.runtime.skill_contract import SkillStatus

        self.asked.append(context["task_id"])
        await asyncio.sleep(self.after_s)
        if self.reason:
            return SimpleNamespace(succeeded=False, summary="put off", deferred_reason=self.reason, goal=goal)
        return TaskResult("test-plan", goal, True, "The action completed.", "test-trace", 1, 1,
                          evidence=["measured test action"], completion_status=SkillStatus.SUCCESS_VERIFIED)


@pytest.fixture
def work(monkeypatch, tmp_path):
    from core.agency import commitment_engine as commitments
    from core.agency import task_commitment_verifier as module

    goals: dict[str, str] = {}
    settled: list[tuple[str, str]] = []
    made: list[str] = []

    class Goals:
        async def track_dispatch(self, objective, *, task_id, **_how):
            goals[task_id] = "in_progress"

        async def update_task_lifecycle(self, *, task_id, status, **_how):
            goals[task_id] = status

    engine = _PutsOff()
    monkeypatch.setattr("core.container.ServiceContainer.get", staticmethod(
        lambda name, default=None: {"task_engine": engine, "goal_engine": Goals()}.get(name, default)))
    monkeypatch.setattr(commitments, "get_commitment_engine", lambda: SimpleNamespace(
        withdraw=lambda one, note="": settled.append((one, "withdrawn")),
        fulfill=lambda one, note="": settled.append((one, "kept")),
        break_commitment=lambda one, note="", **_how: settled.append((one, "broken"))))
    cls = module.TaskCommitmentVerifier
    monkeypatch.setattr(cls, "_assess_capability", lambda self, objective: module.CapabilityAssessment(
        can_fulfil=True, matched_tools=["think"], confidence=1.0))
    monkeypatch.setattr(cls, "_register_commitment", lambda self, objective: made.append(objective) or f"promise {len(made)}")
    monkeypatch.setattr(cls, "DEFERRED_RETRY_DELAY_S", 0.01)
    monkeypatch.setattr(cls, "PLANNING_GRACE_S", 0.05)
    origin = {"is": "user"}
    monkeypatch.setattr(cls, "_resolve_execution_origin", lambda self, state: origin["is"])
    verifier = cls(kernel=None, persist_path=tmp_path / "tasks.json")

    async def settles(after) -> None:
        """Waited for, and then for as long again as any more of it would take to begin."""
        until = time.monotonic() + 20.0
        while not after() and time.monotonic() < until:
            await asyncio.sleep(0.02)
        assert after(), (goals, settled, engine.asked)
        so_far = len(engine.asked)
        await asyncio.sleep(0.5)
        assert len(engine.asked) == so_far

    return SimpleNamespace(verifier=verifier, engine=engine, goals=goals, settled=settled, made=made, origin=origin,
                           settles=settles, outcome=module.DispatchOutcome, cls=cls)


def test_work_that_is_always_put_off_is_let_go_after_the_tries_it_is_given(work) -> None:
    """Each try is a task of its own, and the tries were counted on the task: the count never passed one, and a goal
    that could not be planned was asked again every 45 s for good. Of 86 tasks in a record she had put away, 79 were
    put off."""
    work.engine.after_s = 0.1  # longer than is waited before she says that she has begun

    async def run():
        begun = await work.verifier.verify_and_dispatch("Press the flowers", {"a": "state"}, force_async=True)
        assert begun.outcome is work.outcome.STARTED
        await work.settles(lambda: bool(work.settled))

    asyncio.run(run())
    assert len(work.engine.asked) == work.cls.DEFERRED_RETRY_LIMIT + 1 == len(set(work.engine.asked))
    # It was one promise all through, and it was broken once.
    assert work.made == ["Press the flowers"] and work.settled == [("promise 1", "broken")]
    assert set(work.goals.values()) == {"abandoned"}
    ledger = {one["task_id"]: one["status"] for one in work.verifier._active_tasks.values()}
    assert set(ledger.values()) <= {"cancelled", "failed"} and ledger[work.engine.asked[-1]] == "failed"


def test_what_the_turn_answers_itself_is_not_done_again_after_it(work) -> None:
    async def run():
        came = await work.verifier.verify_and_dispatch("Press the flowers", {"a": "state"}, force_async=True)
        assert came.outcome is work.outcome.DEFERRED
        await work.settles(lambda: bool(work.settled))

    asyncio.run(run())
    assert len(work.engine.asked) == 1 and set(work.goals.values()) == {"abandoned"}
    # Nothing was said to have begun, so no promise was broken.
    assert set(work.settled) == {("promise 1", "withdrawn")}


def test_her_own_work_that_is_put_off_is_asked_again_up_to_its_tries(work) -> None:
    work.origin["is"] = "autonomous"

    async def run():
        await work.verifier.verify_and_dispatch("Press the flowers", {"a": "state"}, force_async=True)
        await work.settles(lambda: bool(work.settled))

    asyncio.run(run())
    assert len(work.engine.asked) == work.cls.DEFERRED_RETRY_LIMIT + 1
    assert work.settled == [("promise 1", "broken")]


def test_work_put_off_once_and_then_begun_keeps_its_promise(work) -> None:
    work.engine.after_s = 0.1

    async def run():
        await work.verifier.verify_and_dispatch("Press the flowers", {"a": "state"}, force_async=True)
        while not work.engine.asked:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        work.engine.reason = ""
        await work.settles(lambda: bool(work.settled))

    asyncio.run(run())
    assert work.settled == [("promise 1", "kept")]
    assert work.goals[work.engine.asked[-1]] == "completed"


def test_one_put_off_inline_is_over_with_its_turn(work) -> None:
    async def run():
        work.verifier.INLINE_STEP_THRESHOLD = 99
        came = await work.verifier.verify_and_dispatch("Press the flowers", {"a": "state"})
        assert came.outcome is work.outcome.DEFERRED
        await asyncio.sleep(0.3)

    asyncio.run(run())
    assert len(work.engine.asked) == 1 and set(work.goals.values()) == {"abandoned"}


@pytest.mark.parametrize(("reason", "comes_to"), [("", "completed"), ("another turn", "abandoned")])
def test_a_turn_cut_off_leaves_what_comes_of_its_work_written_down(work, reason, comes_to) -> None:
    """Its work is shielded and went on, and nothing was told what came of it: the goal stayed in progress. Where it
    had not begun it is not begun after the turn was stopped."""
    work.engine.reason, work.engine.after_s = reason, 0.2

    async def run():
        work.verifier.INLINE_STEP_THRESHOLD = 99
        turn = asyncio.create_task(work.verifier.verify_and_dispatch("Press the flowers", {"a": "state"}))
        while not work.engine.asked:
            await asyncio.sleep(0.01)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert work.goals[work.engine.asked[0]] == "in_progress"
        await work.settles(lambda: work.goals[work.engine.asked[0]] != "in_progress")

    asyncio.run(run())
    assert work.goals == {work.engine.asked[0]: comes_to} and work.verifier._not_asked_again == {}


def test_a_promise_taken_back_is_neither_kept_nor_broken_and_stays_so(monkeypatch, tmp_path) -> None:
    from core.agency import commitment_engine as commitments

    engine = commitments.CommitmentEngine.__new__(commitments.CommitmentEngine)
    engine._commitments = {one: commitments.Commitment(
        id=one, commitment_type=commitments.CommitmentType.AUTONOMOUS, description=f"Do {one}", outcome="It is done.",
        deadline=time.time() + DAY) for one in ("kept", "taken back")}
    engine._fulfilled_count = engine._broken_count = 0
    monkeypatch.setattr(engine, "_save", lambda: None)
    monkeypatch.setattr(engine, "_on_fulfilled", lambda one: None)
    engine.fulfill("kept")
    assert engine.withdraw("taken back", "nobody was told").status.value == "withdrawn"
    assert engine.withdraw("kept").status is commitments.CommitmentStatus.FULFILLED
    assert engine.withdraw("no such promise") is None
    assert engine.reliability_score == 1.0 and engine._broken_count == 0 and engine.active_count == 0
    assert commitments.CommitmentStatus("withdrawn") is commitments.CommitmentStatus.WITHDRAWN
    assert GoalEngine._coerce_status("withdrawn") == "abandoned"


# ── what a restart puts back ────────────────────────────────────────────────


def test_the_store_says_which_words_have_ended_and_are_open_nowhere(her) -> None:
    engine = her.begins()
    _made(engine, "Label the jam jars", status="abandoned")
    _made(engine, "Oil the hinges", status="completed")
    _made(engine, "Oil the hinges", status="queued")
    long_words = "Write down every bird seen at the feeder " + "and the hour it came " * 12
    kept_id = _made(engine, long_words, status="failed")
    said = ["label the jam jars.", "Oil the hinges", "Water the fern", long_words[:200]]
    ended = engine.ended_and_open_nowhere(said)
    # Ended and open nowhere; open somewhere; never a goal; cut where it was restored and matched as far as it goes.
    assert set(ended) == {"label the jam jars.", long_words[:200]}
    assert ended[long_words[:200]] == kept_id


def test_an_initiative_a_restart_put_back_is_not_taken_up_where_its_goal_has_ended(her, monkeypatch) -> None:
    """LIVE 25 November 2026 a restart put back what she had pending, and it was taken up again by its words."""
    from core.consciousness.executive_authority import ExecutiveAuthority

    engine = her.begins()
    _made(engine, "Label the jam jars", status="abandoned")
    _made(engine, "Oil the hinges", status="in_progress")
    restored = [{"goal": words, "source": "continuity", "continuity_restored": True,
                 "metadata": {"continuity_restored": True}} for words in ("Label the jam jars", "Oil the hinges")]
    formed_now = {"goal": "Label the jam jars", "source": "motivation_update", "metadata": {}}
    state = AuraState()
    state.cognition.pending_initiatives = [*restored, formed_now]
    monkeypatch.setattr("core.consciousness.executive_authority.ServiceContainer.get",
                        staticmethod(lambda name, default=None: engine if name == "goal_engine" else default))

    left = asyncio.run(ExecutiveAuthority(None)._without_what_has_ended(state))

    # The one a restart put back for an ended goal is gone; the one still open, and the one formed now, are taken up.
    assert left.cognition.pending_initiatives == [restored[1], formed_now]
    assert left.state_id != state.state_id, "it is a new state, so whoever asked saves it"


def test_an_initiative_is_over_when_the_goal_it_made_is_and_leaves_the_state_that_is_saved(her, monkeypatch) -> None:
    """LIVE 17 December 2026 one initiative asked for once made a new goal each time the last was put down: the state a
    kernel tick saves still listed it."""
    import copy

    from core.consciousness.executive_authority import ExecutiveAuthority

    engine = her.begins()
    now = time.time()

    def asked(words: str, days_ago: float) -> dict:
        return {"goal": words, "source": "executive_closure", "type": "executive_closure", "timestamp": now - days_ago * DAY,
                "urgency": 0.9, "metadata": {}}

    over, still_open, again = asked("Sweep the porch", 2.0), asked("Oil the hinges", 2.0), asked("Label the jam jars", 0.5)
    _made(engine, "Sweep the porch", status="abandoned", days_ago=1.0)
    _made(engine, "Oil the hinges", status="in_progress", days_ago=1.0)
    _made(engine, "Label the jam jars", status="abandoned", days_ago=1.0)
    state = AuraState()
    state.cognition.pending_initiatives = [over, still_open, again]
    # Each saved state has a copy of its own, and what presses in one may have changed since.
    kernel, stored = SimpleNamespace(state=copy.deepcopy(state)), copy.deepcopy(state)
    kernel.state.cognition.pending_initiatives[0]["urgency"] = 0.4
    services = {"goal_engine": engine, "aura_kernel": kernel}
    monkeypatch.setattr("core.consciousness.executive_authority.ServiceContainer.get",
                        staticmethod(lambda name, default=None: services.get(name, default)))
    authority = ExecutiveAuthority(None)
    monkeypatch.setattr(authority, "_get_state_repository", lambda: SimpleNamespace(_current=stored))

    left = asyncio.run(authority._without_what_has_ended(state))

    # What is open is gone on with, and what was asked for again after its goal ended is a new one.
    assert left.cognition.pending_initiatives == [still_open, again]
    for holder in (left, kernel.state, stored):
        assert [item["goal"] for item in holder.cognition.pending_initiatives] == ["Oil the hinges", "Label the jam jars"]


def test_an_initiative_that_is_over_is_dropped_once_where_another_process_holds_her_state(her, monkeypatch) -> None:
    """LIVE 18 and 19 December 2026: each reading of her state is a new copy of what her vault has, so what was dropped
    from the last copy was back ten seconds later, 1,213 times. Her own idle loop runs here, for three ticks."""
    import copy

    from core.consciousness import executive_authority
    from core.mind_tick import MindTick

    engine = her.begins()
    _made(engine, "Sweep the porch", status="abandoned", days_ago=1.0)
    vault = AuraState()
    vault.cognition.pending_initiatives = [{"goal": "Sweep the porch", "source": "executive_closure", "metadata": {},
                                            "type": "executive_closure", "timestamp": time.time() - 2 * DAY}]
    saved: list[str] = []

    class HerVault:
        _current = None

        async def get_current(self) -> AuraState:
            self._current = copy.deepcopy(vault)
            return self._current

        async def commit(self, state: AuraState, cause: str) -> AuraState:
            nonlocal vault
            saved.append(cause)
            vault = copy.deepcopy(state)
            return state

    asked: list[list[str]] = []
    ended = engine.ended_and_open_nowhere
    monkeypatch.setattr(engine, "ended_and_open_nowhere", lambda words, **how: asked.append(words) or ended(words, **how))
    services = {"goal_engine": engine}
    monkeypatch.setattr("core.consciousness.executive_authority.ServiceContainer.get",
                        staticmethod(lambda name, default=None: services.get(name, default)))
    monkeypatch.setattr("core.runtime.background_policy.background_activity_reason", lambda *_, **__: "")
    monkeypatch.setattr("infrastructure.watchdog.get_watchdog",
                        lambda: SimpleNamespace(register_component=lambda *_, **__: None, heartbeat=lambda *_, **__: None))
    repo = HerVault()
    tick = MindTick(SimpleNamespace(state_repo=repo, status=SimpleNamespace(cycle_count=0)))
    authority = executive_authority.ExecutiveAuthority(tick.orchestrator)
    monkeypatch.setattr(authority, "_get_state_repository", lambda: repo)
    monkeypatch.setattr(executive_authority, "get_executive_authority", lambda _orchestrator=None: authority)
    ticks: list[float] = []

    async def no_wait(delay: float = 0.0, *_: object) -> None:
        if delay:
            ticks.append(delay)
            tick._running = len(ticks) < 3

    monkeypatch.setattr("core.mind_tick.asyncio.sleep", no_wait)
    tick._running = True

    asyncio.run(asyncio.wait_for(tick._run_loop(), timeout=60.0))

    assert vault.cognition.pending_initiatives == []
    assert asked == [["Sweep the porch"]], "it was listed again on a later tick"
    assert saved, "what the first tick dropped was never saved"


def test_a_goal_whose_setter_no_longer_holds_it_is_brought_out_and_no_other(her) -> None:
    """What set a goal says when it no longer holds (core/agency/what_keeps_failing_her.py). Only open goals in those
    words from that setter end, and why is kept on each."""
    engine = her.begins()
    words = "Mend what in my own code keeps failing this way: her outside-check gate refused a draft of hers"
    set_by_it = _made(engine, words, status="queued", source="what_keeps_failing_her")
    another_setter = _made(engine, words, status="queued", source="executive_authority")
    other_words = _made(engine, words + " again", status="queued", source="what_keeps_failing_her")

    (ending,) = engine.what_set_it_holds_no_more(words.upper() + ".", source="what_keeps_failing_her")
    assert ending.goal_id == set_by_it
    assert _how(engine, set_by_it) == ("abandoned", WORK_GONE)
    assert _how(engine, another_setter)[0] == _how(engine, other_words)[0] == "queued"
    assert engine.what_set_it_holds_no_more(words, source="what_keeps_failing_her") == []


# ── what her hierarchy offers next ──────────────────────────────────────────


def test_a_goal_her_store_has_ended_is_not_offered_again_by_her_hierarchy(her, monkeypatch, tmp_path) -> None:
    """LIVE 20 September to 16 December 2026 one set of words was taken up 146 times, 96 of them put down with nothing
    done, each a median of 24.5 minutes before it was taken up again. Executive closure wrote its pick into her goal
    hierarchy and nothing settled it there, so what she had just put down was the next goal it was offered."""
    from core.consciousness.executive_closure import ExecutiveClosureEngine
    from core.motivation.goal_hierarchy import GoalHierarchy

    monkeypatch.setattr(GoalHierarchy, "_save", lambda self: None)
    engine = her.begins()
    _made(engine, "Label the jam jars", status="abandoned")
    _made(engine, "Oil the hinges", status="completed")
    _made(engine, "Oil the hinges", status="queued")
    hierarchy = GoalHierarchy(persist_path=str(tmp_path / "hierarchy.json"))
    put_down = hierarchy.add_goal("Label the jam jars", priority=0.9)
    still_open = hierarchy.add_goal("Oil the hinges", priority=0.6)
    never_taken_up = hierarchy.add_goal("Water the fern", priority=0.3)
    for goal in hierarchy.goals.values():
        goal.created_at = time.time() - 2 * DAY
    monkeypatch.setattr("core.consciousness.executive_closure.ServiceContainer.get", staticmethod(
        lambda name, default=None: {"goal_hierarchy": hierarchy, "goal_engine": engine}.get(name, default)))
    closure = ExecutiveClosureEngine()

    closure._settle_what_her_store_ended()

    # Put down and open nowhere: put down here too. Open somewhere, and never a goal there: still offered.
    assert hierarchy.goals[put_down].status == "abandoned"
    assert hierarchy.goals[still_open].status == hierarchy.goals[never_taken_up].status == "pending"
    # Set again after it ended, it is offered: that ending was before she set it.
    hierarchy.goals[put_down].status, hierarchy.goals[put_down].created_at = "pending", time.time()
    closure._settle_what_her_store_ended()
    assert hierarchy.get_next_goal().id == put_down
    hierarchy.goals[put_down].status = "abandoned"
    assert hierarchy.get_next_goal().id == still_open
    # Asked again with her store as it was, the goal found open is not looked up again.
    asked: list[list[str]] = []
    looked_up = engine.ended_and_open_nowhere
    monkeypatch.setattr(engine, "ended_and_open_nowhere", lambda said, since: asked.append(said) or {})
    closure._settle_what_her_store_ended()
    assert asked == []
    # Once her store changes, it is.
    _made(engine, "Oil the hinges", status="completed", days_ago=0.0)
    closure._settle_what_her_store_ended()
    assert asked == [["Oil the hinges"]]
    # Done in her store and open nowhere, it comes out done here.
    monkeypatch.setattr(engine, "ended_and_open_nowhere", looked_up)
    engine._conn.execute("UPDATE goals SET status = 'completed', updated_at = ? WHERE objective = 'Oil the hinges'",
                         (time.time(),))
    engine._conn.commit()
    closure._settle_what_her_store_ended()
    assert hierarchy.goals[still_open].status == "completed"
    assert hierarchy.get_next_goal().id == never_taken_up

def test_where_her_store_cannot_be_read_the_hierarchy_is_left_as_it_was(her, monkeypatch, tmp_path) -> None:
    from core.consciousness.executive_closure import ExecutiveClosureEngine
    from core.motivation.goal_hierarchy import GoalHierarchy

    monkeypatch.setattr(GoalHierarchy, "_save", lambda self: None)
    hierarchy = GoalHierarchy(persist_path=str(tmp_path / "hierarchy.json"))
    kept = hierarchy.add_goal("Label the jam jars", priority=0.9)

    class Unreadable:
        def changed_at(self):
            raise sqlite3.OperationalError("database is locked")

        def ended_and_open_nowhere(self, said, since):
            raise AssertionError("not asked")

        def get_goal(self, goal_id):
            raise AssertionError("not asked")

    recorded: list[str] = []
    monkeypatch.setattr("core.consciousness.executive_closure.record_degradation",
                        lambda subsystem, exc, **_kw: recorded.append(subsystem))
    monkeypatch.setattr("core.consciousness.executive_closure.ServiceContainer.get", staticmethod(
        lambda name, default=None: {"goal_hierarchy": hierarchy, "goal_engine": Unreadable()}.get(name, default)))

    ExecutiveClosureEngine()._settle_what_her_store_ended()

    assert hierarchy.goals[kept].status == "pending" and recorded == ["executive_closure"]


def test_a_record_retired_as_never_a_goal_of_hers_is_read_as_that_and_not_as_damaged(tmp_path, monkeypatch) -> None:
    """LIVE 21 December 2026, at every start: "670 malformed goal records"."""
    import json

    import core.motivation.goal_hierarchy as hierarchy

    said: list[str] = []
    monkeypatch.setattr(hierarchy, "record_degradation", lambda _where, exc, **_kw: said.append(str(exc)))

    def row(key: str, status: str) -> dict:
        return {"id": key, "description": f"what {key} is", "parent_id": None, "status": status, "priority": 0.5,
                "created_at": 1.0, "subgoals": []}

    path = tmp_path / "goals.json"
    path.write_text(json.dumps({"a": row("a", "retired"), "b": row("b", "completed")}), encoding="utf-8")
    kept = hierarchy.GoalHierarchy(str(path))
    assert not said and set(kept.goals) == {"a", "b"}
    path.write_text(json.dumps({"a": row("a", "no such ending")}), encoding="utf-8")
    assert not hierarchy.GoalHierarchy(str(path)).goals and said == ["1 malformed goal records"]
