"""A goal in her own source is worked by what her code and her records show, and her model directs none of it (F15, F22).

Bryan, 30 November 2026: "Why is the model directing this when it should be the system? The model will hallucinate. The
point is for the system to be the authority and direction." Her source here is a small one of its own, made up, and so is
everything said.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
from types import SimpleNamespace

import pytest

from core.agency import her_goal_at_work as goals
from core.agency import mending_a_fault_of_hers as mending
from core.agency import what_keeps_failing_her as ways
from core.agency import working_a_goal_by_evidence as evidence
from core.agency.projects import Milestone, ProjectLedger
from core.container import ServiceContainer
from core.runtime.a_call_that_failed import FailedCall
from core.self_modification import faults_she_can_reproduce as heard
from tests.test_her_goal_is_worked_by_her import _git, her_source  # noqa: F401

pytestmark = pytest.mark.unit

SHED = '''from core import yard


def counted(tools):
    return len(tools)


def far_away(x):
    return x


class Shed:
    def opened(self, key):
        if not yard.has_key(key):
            return "the shed could not be opened with that key"
        return counted([key])
'''
YARD = '''from core.gate import swing


def has_key(key):
    return swing(key) and known_only_here(key)


def known_only_here(key):
    return bool(key)
'''
GATE = "def swing(key):\n    return key.upper()\n\n\ndef unrelated(x):\n    return x\n"
SAID = "the shed could not be opened with that key"


@pytest.fixture
def her(her_source, monkeypatch, tmp_path):  # noqa: F811
    for name, text in (("shed", SHED), ("yard", YARD), ("gate", GATE)):
        (her_source / "core" / f"{name}.py").write_text(text)
    (her_source / "elsewhere.py").write_text("def off_limits():\n    return 1\n")
    _git("-c", "user.name=t", "-c", "user.email=t@t", "add", "core", "elsewhere.py", cwd=her_source)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a shed", cwd=her_source)
    made = SimpleNamespace(source=her_source, faults=[], mended=[], came={}, ledger=ProjectLedger(path=tmp_path / "ledger.jsonl"), choices=[])

    async def mend(fault, **_how):
        made.mended.append(fault.call.qualname)
        return made.came[fault.call.qualname](fault)

    monkeypatch.setattr(mending, "mend", mend)
    monkeypatch.setattr(heard, "faults_heard", lambda: list(made.faults))
    monkeypatch.setattr("core.agency.projects.get_ledger", lambda: made.ledger)
    own = SimpleNamespace(chooser=SimpleNamespace(choices=lambda last: made.choices))
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: own if name == "her_own_time" else default))
    return made


def _fault(file="core/gate.py", qualname="swing", error="builtins.AttributeError", below=()):
    return heard.HeardFault(FailedCall(module=file[:-3].replace("/", "."), qualname=qualname, file=file, line=2, error_type=error,
                                       error_message="no", below=below), "a shed", 0.0, 0.0)


def _record(fault, status, **more):
    goal = mending.goal_for(fault)
    record = goals.GoalRecord(goal=goal, slug=goals.slug_of(goal), status=status, **more)
    goals._write_now(record)
    return {"slug": record.slug, "status": status}


def _merged(fault, at=9e12):
    return _record(fault, goals.MERGED, offer={"commit": "abcdef1234567", "merged_at": at})


def _stalled(fault):
    return _record(fault, goals.STALLED, stalled_on=goals.source_head())


def _places(goal):
    return [(place.file, place.qualname, place.line) for place in evidence.places_of(goal)]


# ── where it begins ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(("goal", "places"), [
    ("Make core/gate.py:2 quicker.", [("core/gate.py", "swing", 2)]),
    ("Look at (core/shed.py:13), please.", [("core/shed.py", "Shed.opened", 13)]),
    ("Make core.shed.Shed.opened quicker", [("core/shed.py", "Shed.opened", 0)]),
    ("Make core.gate.swing and core/gate.py:2 agree", [("core/gate.py", "swing", 2)]),
    ("Why does known_only_here say so?", [("core/yard.py", "known_only_here", 0)]),
    # A word that could be any word, one she does not have, a line in no function, and what is not her source.
    ("Let it swing.", []), ("Make not_there_at_all quicker", []), ("Read core/gate.py:3", []), ("Read core/gate.py", []),
    ("Read elsewhere.py:1 and off_limits", []), ("Read core/../elsewhere.py:1", []), ("Read /etc/hosts.py:1", []),
    ("Find out how kites fly.", []), ("", []),
])
def test_it_begins_where_the_goal_names_something_of_hers(her, goal, places):
    assert _places(goal) == places


def test_a_name_that_two_of_hers_have_is_neither(her):
    (her.source / "core" / "gate.py").write_text(GATE + "\n\ndef known_only_here(x):\n    return x\n")
    assert _places("Why does known_only_here say so?") == []


def test_a_way_her_goals_keep_stopping_begins_at_the_line_that_says_it(her):
    goal = ways._THE_GOAL + SAID
    assert ways.what_it_stops_on(goal) == SAID and ways.what_it_stops_on("Mend it.") == ""
    assert _places(goal) == [("core/shed.py", "Shed.opened", 15)]
    assert _places(ways._THE_GOAL + "nothing of hers says this at all") == []


def _choice(what, kind="carry_on", got=0.0, **came):
    return SimpleNamespace(kind=kind, came={"what": what, "got": got, **came})


def test_an_objective_begins_where_her_code_said_why_those_acts_came_to_nothing_the_commonest_first(her):
    (her.source / "core" / "gate.py").write_text(GATE + "\n\ndef told(n):\n    return f'it took {n} tries at the gate'\n")
    her.ledger.propose(origin_drive="competence", thesis="t", acceptance_criteria=["c"], milestones=[Milestone(id="MS-0", description="d")],
                       measured={"of": "carry_on", "measure": "act", "causes": ["Find why, and mend it."]})
    her.choices = [_choice(SAID), _choice("it took 3 tries at the gate"), _choice("it took 12 tries at the gate"),
                   # Another sort of act, one that got somewhere, one put down, one she chose not to do, and one that says nothing.
                   _choice(SAID, kind="tell"), _choice(SAID, got=0.5), _choice(SAID, put_down=True), _choice(SAID, declined=True),
                   SimpleNamespace(kind="carry_on", came={})]
    first, second = evidence.places_of("Find why, and mend it.")
    assert (first.qualname, second.qualname) == ("told", "Shed.opened")
    assert (first.known_by, second.known_by) == ("it says why 2 of 3 of my acts to carry_on came to nothing",
                                                 "it says why 1 of 3 of my acts to carry_on came to nothing")
    assert evidence.places_of("Another goal.") == []


# ── where it leads, and what is done ────────────────────────────────────────

GOAL = ways._THE_GOAL + SAID


def _pass():
    return asyncio.run(goals.work_a_while(GOAL))


def test_it_is_followed_through_what_it_rests_on_to_a_fault_which_is_mended(her):
    her.faults, her.came = [_fault(), _fault(qualname="unrelated")], {"swing": _merged}
    record = _pass()
    assert her.mended == ["swing"], "nothing it does not rest on is touched"
    assert record.status == goals.DONE and "core.gate.swing" in record.came_of_it["words"] and "abcdef123" in record.came_of_it["words"]
    assert "Whether it was what this goal is about is for what comes next to show" in record.came_of_it["words"]
    assert [step["tool"] for step in record.steps] == ["followed_her_code", "mended_a_fault"]
    assert json.loads(record.steps[1]["result"])["commit"] == "abcdef1234567"
    restored = goals.load(record.slug, require_readable=True)
    assert restored.observed_progress_since(0) == 2
    assert restored.observed_progress_since(1) == 1
    assert restored.observed_progress_since(2) == 0
    assert not record.workspace.exists(), "a pass that drafts nothing makes no workspace"
    assert _pass().passes == 1, "and it is not worked again"


def test_a_fault_that_went_through_what_it_rests_on_is_met_there(her):
    her.faults, her.came = [_fault("core/other.py", "deep", below=("core/yard.py:5 has_key",))], {"deep": _merged}
    assert _pass().status == goals.DONE and her.mended == ["deep"]


def test_where_nothing_it_rests_on_has_failed_it_says_how_far_it_got_and_what_would_show_more(her):
    record = _pass()
    assert record.status == goals.STALLED and her.mended == []
    assert record.last_check["by_design"], "what it needs is no way her work fails"
    said = record.last_check["why"]
    assert "I began from Shed.opened in core/shed.py (it says why my goals stop)" in said and "Of the 4 functions of mine" in said
    assert "A call that fails in one of them would show me" in said and said == record.said[-1]["words"]
    assert set(record.case["looked"]) == {"core/shed.py::Shed.opened", "core/yard.py::has_key", "core/gate.py::swing", "core/yard.py::known_only_here"}
    assert _pass().passes == 1, "it would come to the same, so it is not worked again"


def test_where_nothing_shows_where_it_is_it_says_so_and_nothing_is_guessed(her):
    record = asyncio.run(goals.work_a_while("Find something productive to do."))
    assert record.status == goals.STALLED and record.last_check["why"].startswith("Nothing I have shows where in my code this is.")
    assert record.steps == [] and record.case["looked"] == []


def test_it_is_worked_again_when_what_it_goes_by_moves_with_her_source_as_it_was_or_not(her):
    assert _pass().status == goals.STALLED
    her.faults, her.came = [_fault()], {"swing": _stalled}
    assert _pass().passes == 2 and her.mended == ["swing"], "a fault was heard"
    record = _pass()
    assert record.passes == 3 and record.status == goals.STALLED, "it could not be mended, and the rest was followed"
    assert _pass().passes == 3 and her.mended == ["swing"]
    (her.source / "core" / "shed.py").write_text(SHED.replace("if not yard", "if yard"))
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "where it begins is not what it was", cwd=her.source)
    assert _pass().passes == 4


def test_one_mended_before_the_goal_was_set_is_not_what_it_is_about(her):
    her.faults = [_fault()]
    _merged(her.faults[0], at=1.0)
    record = _pass()
    assert her.mended == [] and record.status == goals.STALLED, "it is gone past in the same pass, as nothing was tried"
    assert [step["tool"] for step in record.steps] == ["followed_her_code", "went_past_a_fault", "followed_her_code"]


@pytest.mark.parametrize("offered", [True, False])
def test_while_a_mend_waits_the_goal_does_and_is_gone_on_with_after(her, monkeypatch, offered):
    fault = _fault()
    her.faults = [fault]
    if offered:
        her.came = {"swing": lambda fault: _record(fault, goals.OFFERED, offer={"commit": "abcdef1234567"})}
    else:
        monkeypatch.setattr(mending, "_BEING_MENDED", ["another"])
    record = _pass()
    assert record.status == goals.WORKING and json.loads(record.steps[-1]["result"])["became"] == "waits"
    assert her.mended == (["swing"] if offered else []) and "core/gate.py::swing" not in record.case["looked"]
    _merged(fault)
    assert _pass().status == goals.DONE and len(her.mended) == int(offered), "it was not mended twice"


def test_one_that_could_not_be_mended_is_gone_past_to_the_next(her):
    her.faults = [_fault("core/yard.py", "has_key"), _fault()]
    her.came = {"has_key": _stalled, "swing": _merged}
    first = _pass()
    assert first.status == goals.WORKING and her.mended == ["has_key"], "the nearest first, and one place in a pass"
    assert _pass().status == goals.DONE and her.mended == ["has_key", "swing"]


def test_one_that_breaks_off_is_come_back_to(her):
    def breaks(_fault_held):
        raise OSError("no room")

    her.faults, her.came = [_fault()], {"swing": breaks}
    assert _pass().status == goals.WORKING
    her.came = {"swing": _merged}
    assert _pass().status == goals.DONE


def test_a_pass_is_over_when_its_time_is_and_the_next_goes_on_from_there(her, monkeypatch):
    now = [0.0]

    def later():
        now[0] += 1.0
        return now[0]

    monkeypatch.setattr(evidence, "monotonic_time", later)
    monkeypatch.setattr(evidence, "FOLLOWS_FOR_S", 2.5)
    seen = []
    for _ in range(6):
        record = _pass()
        seen.append(len(record.case["looked"]))
        if record.status != goals.WORKING:
            break
    assert seen[0] < 4 and seen == sorted(seen) and seen[-1] == 4 and record.status == goals.STALLED


def test_two_faults_are_never_mended_at_once(her):
    order = []

    async def both():
        started, go = asyncio.Event(), asyncio.Event()

        async def slow(fault, **_how):
            order.append(fault.call.qualname)
            started.set()
            await go.wait()
            return {"status": "merged"}

        mending.mend, real = slow, mending.mend
        try:
            first = asyncio.create_task(mending.mend_one(_fault(), proposals=1, seconds=1.0))
            await started.wait()
            second = await mending.mend_one(_fault(qualname="unrelated"), proposals=1, seconds=1.0)
            go.set()
            return await first, second
        finally:
            mending.mend = real

    first, second = asyncio.run(both())
    assert first == {"status": "merged"} and second["waits"] and order == ["swing"] and mending._BEING_MENDED == []


# ── nothing of it is her model's ────────────────────────────────────────────


def test_nothing_that_works_a_goal_could_ask_her_model_where_to_go():
    for module, allowed in ((evidence, {"her_model_as_a_last_resort", "model"}), (goals, set())):
        tree = ast.parse(inspect.getsource(module))
        used = {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert not [name for name in used if name.startswith(("core.brain", "core.rebuilding.her_model", "core.understanding.her_model"))
                    and name != "core.brain.llm.tool_result_room"], module.__name__
        named = {node.attr if isinstance(node, ast.Attribute) else node.id for node in ast.walk(tree) if isinstance(node, (ast.Attribute, ast.Name))}
        assert {name for name in named if "model" in name.lower() and not name.startswith("model_")} <= allowed, module.__name__
        assert "think_and_act" not in named



@pytest.mark.asyncio
async def test_change_milestones_distinguish_observation_draft_and_landing(monkeypatch):
    from core.agency import her_objectives as objectives
    from core.agency import what_she_could_do as could
    from core.agency.her_own_time import HerOwnTime

    record = goals.GoalRecord(goal=GOAL, slug=goals.slug_of(GOAL))
    monkeypatch.setattr(goals, "load", lambda key: record if key == record.slug else None)
    doers = could.doers_of_her_objectives(HerOwnTime(), None, None)
    step = objectives.ObjectiveStep("objective", "mend", GOAL, GOAL, record.slug)
    observations = [
        {"tool": "check", "result": "everything succeeded", "observed": {"ok": False}},
        {"tool": "inspect", "result": "measured the error", "observed": {"ok": True}},
    ]

    async def measured(_goal):
        record.steps.extend(observations)
        return record

    monkeypatch.setattr(goals, "work_a_while", measured)
    key, pass_result = await doers.does["change"](step)
    assert key == record.slug and pass_result.advanced and pass_result.got == 0.0
    assert "1 observed" in pass_result.what

    async def drafts(_goal):
        record.status = goals.OFFERED
        record.offer = {"commit": "draft-revision"}
        return record

    monkeypatch.setattr(goals, "work_a_while", drafts)
    # The before and after records are separate disk snapshots in production.
    from copy import deepcopy
    monkeypatch.setattr(goals, "load", lambda key: deepcopy(record) if key == record.slug else None)
    _, draft = await doers.does["change"](step)
    assert draft.advanced and draft.put_down and draft.got == 0.0
    assert doers.stands("change", record.slug) == (objectives.WAITS, "")
    _, repeat = await doers.does["change"](step)
    assert not repeat.advanced and repeat.put_down

    record.status = goals.MERGED
    assert doers.stands("change", record.slug) == (objectives.WAITS, ""), "nothing shows yet that it landed"
    landed = "a" * 40
    record.offer = {"commit": landed, "gates_commit": landed, "on_disk": True, "gates": {"test": {"passed": True}}}
    assert doers.stands("change", record.slug) == (objectives.DONE, f"commit {landed}")
    record.offer["undone"] = True
    assert doers.stands("change", record.slug) == (objectives.WAITS, "")
