"""What she keeps of her own is kept where she runs, where a write outside a governed scope is refused.

In a test it is let through, and that is how the ledger of what she sets out to do was written for three days. LIVE 30
November 2026 the first time she went to set out on something she had measured, it broke off. Everything here is made up
and written to a folder of its own.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from core.agency.projects import CriterionCheck, Lifecycle, Milestone, ProjectLedger

pytestmark = pytest.mark.unit


@pytest.fixture
def where_she_runs(monkeypatch):
    """The rule as it is where she runs, and not as it is in a test."""
    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "strict")


def _set_out(ledger):
    project = ledger.propose(origin_drive="competence", thesis="a map", acceptance_criteria=["it is drawn"], milestones=[Milestone(id="MS-0", description="draw it")])
    return ledger.transition(project.project_id, Lifecycle.ACTIVE, reason="set out on")


def test_the_rule_is_kept_to_here(where_she_runs, tmp_path):
    """Without this, every test below could pass where nothing is refused at all."""
    from core.runtime.file_write_gateway import get_file_write_gateway

    with pytest.raises(Exception, match="outside governed context"):
        get_file_write_gateway().append_text(tmp_path / "x.jsonl", "x\n", source="a test of the rule")


def _projects(tmp_path, _monkeypatch):
    path = tmp_path / "ledger.jsonl"
    ledger = ProjectLedger(path=path)
    project = _set_out(ledger)
    ledger.milestone_changed(project.project_id, "MS-0", tries=1)
    ledger.complete_milestone(project.project_id, "MS-0", artifacts=["the map"])
    check = CriterionCheck(project.acceptance_criteria[0], "map_reader", (("map", "the map"),))
    ledger.mark_completed(project.project_id, scope=project.acceptance_scope(), checks=(check,), reflection="it is drawn")
    return ProjectLedger(path=path).get(project.project_id).lifecycle is Lifecycle.COMPLETED


def _places(tmp_path, monkeypatch):
    from core.skills import where_it_goes as goes

    monkeypatch.setattr(goes, "_where", lambda: tmp_path / "skills" / "places.json")
    monkeypatch.setattr(goes, "_KEPT", {})
    place = goes.Place("the lamp", "device:a")
    asyncio.run(goes.let_into([place]))
    monkeypatch.setattr(goes, "_KEPT", {})
    return asyncio.run(goes.new_to_her([place])) == ()


def _acts(tmp_path, _monkeypatch):
    from core.understanding.acts_held import ActsHeld

    path = tmp_path / "understanding" / "acts.json"
    act = asyncio.run(ActsHeld(path).hold("joins", {"to": "the lamp"}, request_id="r"))
    return [one.id for one in ActsHeld(path).waiting()] == [act.id]


def _requests(tmp_path, _monkeypatch):
    from core.understanding.requests_of_her import HERSELF, RequestsOfHer

    path = tmp_path / "understanding" / "requests.json"
    ledger = RequestsOfHer(path)
    request = ledger.asked("draw a map", effect="hers", conversation=HERSELF)
    asyncio.run(ledger.keep())
    return RequestsOfHer(path).get(request.id) is not None


def _bench(tmp_path, _monkeypatch):
    from core.understanding.workbench import Workbench

    path = tmp_path / "bench.json"
    bench = Workbench(path)
    bench.begin("w", "a map").says("drawing it")
    return bench.keep() is not False and path.is_file()


def _ideas(tmp_path, monkeypatch):
    from core.agency import what_she_imagines as imagining

    monkeypatch.setattr(imagining, "_record_path", lambda: tmp_path / "ideas.json")
    return imagining.keep(imagining.Imagined(times=3)) and imagining.load().times == 3


def test_concurrent_workbench_keeps_leave_the_newer_outcome_on_disk(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event

    from core.rebuilding import her_build_writes
    from core.understanding.workbench import Workbench

    path = tmp_path / "bench.json"
    bench = Workbench(path)
    work = bench.begin("r", "Chart checks")
    write_started, release_write, second_started = Event(), Event(), Event()
    write = her_build_writes.governed

    def controlled_write(operation, *args, **kwargs):
        if operation == "write_text" and not write_started.is_set():
            write_started.set()
            assert release_write.wait(5)
        return write(operation, *args, **kwargs)

    def save_again():
        second_started.set()
        return bench.keep()

    monkeypatch.setattr(her_build_writes, "governed", controlled_write)
    with ThreadPoolExecutor(max_workers=2) as workers:
        try:
            first = workers.submit(bench.keep)
            assert write_started.wait(5)
            work.finished("done")
            second = workers.submit(save_again)
            assert second_started.wait(5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.05)
        finally:
            release_write.set()
        assert first.result(timeout=5) and second.result(timeout=5)

    restored = Workbench(path)
    restored.load()
    recovered = restored.get("r")
    assert recovered is not None and recovered.state == "done"
    assert not bench.keep()


@pytest.mark.parametrize("keeps", [_projects, _places, _acts, _requests, _bench, _ideas], ids=lambda one: one.__name__.strip("_"))
def test_it_is_kept_where_she_runs_and_read_back(where_she_runs, monkeypatch, tmp_path, keeps):
    assert keeps(tmp_path, monkeypatch)


@pytest.mark.parametrize("body,passes", [("return a + b", True), ("return a - b", False)])
def test_a_patch_of_hers_is_judged_where_she_runs(where_she_runs, tmp_path, body, passes):
    """The gate's copy of her code was refused where she runs, so no patch that reached it was judged either way."""
    from core.self_modification.behavioral_gate import run_behavioral_gate

    (tmp_path / "tests").mkdir()
    (tmp_path / "sums.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "tests" / "test_sums.py").write_text(
        "from sums import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
    (tmp_path / "conftest.py").write_text("", encoding="utf-8")
    verdict = asyncio.run(run_behavioral_gate("sums.py", f"def add(a, b):\n    {body}\n", repo_root=tmp_path))
    assert verdict.covered and verdict.passed is passes, verdict.detail


def test_she_can_set_out_on_what_she_measured_where_she_runs(where_she_runs, monkeypatch, tmp_path):
    """What broke off live, from the choice of it to its first step."""
    from fractions import Fraction

    from core.agency import bettering_herself as better
    from core.agency import her_objectives as objectives

    ledger = ProjectLedger(path=tmp_path / "ledger.jsonl")
    found = better.Shortfall("act:carry_on", "act", "carry_on", 0.8, 25, 5.0, 60.0)

    async def which(_found, _ledger):
        return found, None

    monkeypatch.setattr(better, "what_she_could_better", lambda _hers: [found])
    monkeypatch.setattr(better, "_which", which)
    monkeypatch.setattr(better, "_heard_as_kept", lambda _heard: {})
    monkeypatch.setattr(better, "_her_outcomes", lambda _hers: [])
    monkeypatch.setattr(better, "causes_of", lambda *_how: [better.Cause("Mend it.", 9)])
    monkeypatch.setattr(better, "enough_to_go_by", lambda *_how, wrong=Fraction(1, 20), **_more: 20)
    monkeypatch.setattr(better, "least_that_is_so", lambda *_how: 11)
    came = asyncio.run(objectives.set_out(None, ledger=ledger))
    assert came.got == 1.0
    (project,) = objectives.all_standing(ProjectLedger(path=tmp_path / "ledger.jsonl"))
    assert project.measured["key"] == "act:carry_on" and project.milestones


# ── what could not be kept did not happen ───────────────────────────────────


@pytest.fixture
def no_room(monkeypatch):
    from core.runtime import her_writes

    real, made = her_writes.governed, {"full": False}

    def governed(*how, **more):
        if made["full"]:
            raise OSError("no room")
        return real(*how, **more)

    monkeypatch.setattr(her_writes, "governed", governed)
    return made


def test_one_that_could_not_be_kept_was_not_set_out_on(tmp_path, no_room):
    ledger = ProjectLedger(path=tmp_path / "ledger.jsonl")
    no_room["full"] = True
    with pytest.raises(OSError):
        _set_out(ledger)
    assert ledger.all() == []


@pytest.mark.parametrize("restarted", [False, True])
def test_a_change_that_could_not_be_kept_leaves_it_as_it_was(tmp_path, no_room, restarted):
    path = tmp_path / "ledger.jsonl"
    ledger = ProjectLedger(path=path)
    known = _set_out(ledger).project_id
    if restarted:
        ledger = ProjectLedger(path=path)
    before = ledger.get(known).to_dict()
    no_room["full"] = True
    for change in (lambda: ledger.complete_milestone(known, "MS-0", artifacts=["the map"]), lambda: ledger.abandon(known, reason="x"),
                   lambda: ledger.milestone_changed(known, "MS-0", tries=3), lambda: ledger.revise(known, reason="x", diff={"why": "y"})):
        with pytest.raises(OSError):
            change()
        assert ledger.get(known).to_dict() == before
    no_room["full"] = False
    ledger.milestone_changed(known, "MS-0", tries=2)
    assert ledger.get(known).milestones[0].tries == ProjectLedger(path=path).get(known).milestones[0].tries == 2
