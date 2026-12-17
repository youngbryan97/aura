"""A goal of hers that needs no change to her source ends, saying what came of it (F16).

LIVE 27 November 2026 "Running a self-integrity scan" had been worked for 352 passes and 1,054 calls. Her model said
there was nothing left to verify. A goal ended only by offering a draft, so a goal that asked for a check went on being
worked each time her source moved: 266 of its steps that day were left unwritten and 289 calls refused as off its step.
"""
from __future__ import annotations

import asyncio

import pytest

from core.agency import her_goal_at_work as work
from core.brain.llm.her_steps import HerSteps
from core.skills import her_draft
from tests.test_her_goal_is_worked_by_her import _AWorker, her_source  # noqa: F401

pytestmark = pytest.mark.unit

SCAN = "Running a self-integrity scan"


def _pass(her_source, calls):
    return asyncio.run(work.work_a_while(SCAN, works=_AWorker([calls])))


def test_a_goal_that_needed_no_change_is_done_with_what_came_of_it(her_source):
    record = _pass(her_source, [("read_source", {"path": "core/notes.py"}),
                                ("nothing_to_change", {"what_came_of_it": "note_count reads as it should."})])
    assert record.status == work.DONE
    assert record.came_of_it["words"] == "note_count reads as it should."
    again = asyncio.run(work.work_a_while(SCAN, works=_AWorker([[("read_source", {"path": "core/notes.py"})]])))
    assert again.status == work.DONE and len(again.steps) == len(record.steps), "a done goal is not worked again"


def test_a_goal_whose_workspace_holds_a_change_cannot_end_without_it(her_source):
    record = _pass(her_source, [("edit_draft", {"path": "core/notes.py", "old_text": "return 0", "new_text": "return 1"}),
                                ("nothing_to_change", {"what_came_of_it": "Nothing to do."})])
    assert record.status == work.WORKING
    refused = [step for step in record.steps if step["tool"] == "nothing_to_change"]
    assert refused and "holds a change" in refused[0]["result"]


def test_the_task_reports_the_ended_investigation_without_claiming_the_goal(her_source, monkeypatch):
    monkeypatch.setattr(work, "_done_otherwise", lambda goal: asyncio.sleep(0, result=None))
    _pass(her_source, [("read_source", {"path": "core/notes.py"})])

    async def ended(goal, *, works=None):
        record = work.load(work.slug_of(goal))
        record.status, record.came_of_it = work.DONE, {"words": "Clean.", "at": 1.0}
        await work.save(record)
        return record

    monkeypatch.setattr(work, "work_a_while", ended)
    result = asyncio.run(work.work_as_task(SCAN, "plan", "trace"))
    assert not result.succeeded and "What came of it: Clean." in result.summary


@pytest.mark.parametrize(("withdrawn", "proved"), [
    ({}, True),
    ({"on_probation": True}, False),
    ({"on_probation": True, "probation_over": 1.0}, True),
    ({"gates_commit": "b" * 40}, False),
    ({"on_disk": False}, False),
    ({"undone": {"at": 1.0}}, False),
    ({"gates": {"test": {"passed": False}}}, False),
])
def test_source_milestones_need_a_settled_checked_landing(withdrawn, proved):
    commit = "a" * 40
    offer = {"commit": commit, "gates_commit": commit, "on_disk": True, "gates": {"test": {"passed": True}}, **withdrawn}
    record = work.GoalRecord(goal=SCAN, slug=work.slug_of(SCAN), status=work.MERGED, offer=offer)
    assert record.checked_source_landing() == (commit if proved else "")


@pytest.mark.parametrize(("complete", "put_down", "evidence", "succeeded"), [
    (None, False, ("checked source",), False),
    (False, False, ("checked source",), False),
    (True, False, (), False),
    (True, False, ("checked source",), True),
    (True, True, ("checked source",), False),
])
def test_a_positive_gain_does_not_determine_goal_completion(monkeypatch, complete, put_down, evidence, succeeded):
    from core.agency.what_she_does_next import CameOf
    from core.runtime.skill_contract import SkillStatus

    async def observed(_goal):
        return CameOf(got=0.7, what="The observation was checked.", checked_complete=complete, put_down=put_down, evidence=evidence)

    monkeypatch.setattr(work, "_done_otherwise", observed)
    result = asyncio.run(work.work_as_task(SCAN, "plan", "trace"))
    assert result.succeeded is succeeded
    assert result.completion_status == (SkillStatus.SUCCESS_VERIFIED if succeeded else SkillStatus.PARTIAL_SUCCESS)


def test_once_a_step_that_ends_her_way_came_back_done_no_step_is_left():
    way, needs, ends = ("read", "finish", "edit", "check", "offer"), {"check": "edit", "offer": "check"}, ("finish", "offer")
    tools = {name: {} for name in way}
    steps = HerSteps.for_loop(tools, SCAN, order=way, needs=needs, ends=ends,
                              already=[("read", True), ("finish", True)])
    assert steps.next() is None
    going = HerSteps.for_loop(tools, SCAN, order=way, needs=needs, ends=ends,
                              already=[("read", True), ("finish", False)])
    assert going.next() == "finish"


def test_a_stalled_goal_is_woken_only_by_what_could_change_how_it_goes(her_source):
    """LIVE 27 November 2026 "Running a self-integrity scan", stalled, was woken by every commit to her source and
    each time spent two passes thinking 2,221 tokens and writing nothing."""
    from tests.test_her_goal_is_worked_by_her import _git

    def commit(path, text):
        (her_source / path).parent.mkdir(parents=True, exist_ok=True)
        (her_source / path).write_text(text)
        _git("-c", "user.name=t", "-c", "user.email=t@t", "add", path, cwd=her_source)
        _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", path, cwd=her_source)
        return _git("rev-parse", "HEAD", cwd=her_source).strip()

    record = work.GoalRecord(goal=SCAN, slug=work.slug_of(SCAN), status=work.STALLED,
                             stalled_on=_git("rev-parse", "HEAD", cwd=her_source).strip(),
                             steps=[{"tool": "edit_draft", "args": {"path": "core/notes.py"}}])
    assert not work.what_it_stalled_on_has_moved(record, commit("core/elsewhere.py", "x = 1\n"))
    assert work.what_it_stalled_on_has_moved(record, commit("core/notes.py", "def note_count():\n    return 1\n"))
    record.stalled_on = _git("rev-parse", "HEAD", cwd=her_source).strip()
    assert work.what_it_stalled_on_has_moved(record, commit("core/agency/working_a_goal_by_evidence.py", "# what works it\n"))


def test_a_goal_her_own_time_finds_nothing_of_hers_to_do_is_not_worked_in_her_source(her_source, monkeypatch):
    """LIVE 27 November 2026 somebody's words kept as a goal of hers, read as asking her to resume, were worked in her
    source three times, each pass saying sorry to nobody."""
    from types import SimpleNamespace

    from core.container import ServiceContainer

    async def nothing_does_it(goal):
        return None

    own = SimpleNamespace(act_of=nothing_does_it)
    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get",
                        classmethod(lambda cls, name, default=None: own if name == "her_own_time" else real_get(name, default)))

    async def never(goal, *, works=None):
        raise AssertionError("not worked in her source")

    monkeypatch.setattr(work, "work_a_while", never)
    result = asyncio.run(work.work_as_task("The kettle is on, come and sit down.", "plan", "trace"))
    assert not result.succeeded and "not worked there" in result.summary


@pytest.mark.parametrize("failure", ["missing_service", "planning_error", "execution_error", "missing_outcome"])
def test_an_unavailable_goal_route_cannot_turn_into_source_work(her_source, monkeypatch, failure):
    from types import SimpleNamespace

    from core.container import ServiceContainer

    async def unavailable(*_):
        raise TimeoutError("goal route temporarily unavailable")

    async def plan(_):
        if failure == "planning_error":
            return await unavailable()
        return SimpleNamespace(kind="look_up", does=(lambda: asyncio.sleep(0)) if failure == "missing_outcome" else unavailable)

    service = None if failure == "missing_service" else SimpleNamespace(act_of=plan)
    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", classmethod(
        lambda cls, name, default=None: service if name == "her_own_time" else real_get(name, default)
    ))

    async def never(*_, **__):
        pytest.fail("A broken goal route cannot launch source work")

    monkeypatch.setattr(work, "work_a_while", never)
    result = asyncio.run(work.work_as_task("Investigate local tide records", "plan", "trace"))
    assert result.deferred_reason == "goal_route_unavailable"
    assert not result.succeeded and result.steps_completed == 0


def test_a_draft_doubted_behind_a_change_on_probation_waits_without_asking_its_gates_again(her_source, monkeypatch):
    """LIVE 27 November 2026 one draft was asked of every gate four times, half an hour each, behind a change on
    probation for 34 hours, and waited each time."""
    standing = work.GoalRecord(goal="A change on probation", slug="on-probation")
    standing.status, standing.offer = work.MERGED, {"on_probation": True, "commit": "c" * 40}
    asyncio.run(work.save(standing))
    # The draft is a real commit on her source, so its revision reads: since 6 December 2026 (4c1ad7586) a draft whose
    # revision cannot be read is asked of no gate.
    head = work.source_head()
    (her_source / "core" / "notes.py").write_text("def note_count():\n    return 1\n")
    work._git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "draft", cwd=her_source)
    drafted = work.source_head()
    work._git("reset", "-q", "--hard", head, cwd=her_source)
    draft = work.GoalRecord(goal="A doubted draft", slug="doubted-draft")
    draft.status, draft.offer = work.OFFERED, {"commit": drafted, "files": ["core/notes.py"], "waited_behind": "on-probation"}
    asyncio.run(work.save(draft))
    asked: list[str] = []
    monkeypatch.setattr(work, "the_gates_her_yes_asks", lambda record: asked.append(record.slug) or {})
    monkeypatch.setattr(work, "what_the_outside_bar_says", lambda: "")
    monkeypatch.setattr(work, "approve", lambda slug, **_: {"ok": True, "slug": slug})
    waited = work.take_it_herself("doubted-draft")
    assert not waited["ok"] and "on probation" in waited["why"] and not asked
    standing.offer = {**standing.offer, "probation_over": 1.0}
    asyncio.run(work.save(standing))
    work.take_it_herself("doubted-draft")
    assert asked == ["doubted-draft"], "asked again once that probation is over"
