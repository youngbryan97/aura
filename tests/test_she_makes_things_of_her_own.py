"""Bryan, 27 November 2026: "aura should be able to autonomously use that workspace to build apps on her own if she wants
without prompting", and "not that she has to... if she wanted to or saw use for one in some way, she's free to. even if just
experimental and she wants to delete it later or practice something or whatever. dealer's choice"."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agency import what_she_could_do
from core.agency.her_own_time import HerOwnTime
from core.agency.what_she_does_next import WhatSheDoesNext


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    from core.understanding import project_lifecycle, requests_of_her
    from core.understanding.requests_of_her import RequestsOfHer

    held = RequestsOfHer(tmp_path / "r.json")
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: held)
    monkeypatch.setattr(project_lifecycle, "experiment_root", lambda: tmp_path / "experiments")
    return held


@pytest.fixture
def measured_interest(monkeypatch):
    from core.conation import what_she_wants

    wants = [SimpleNamespace(thing="tides", label="tides", priority=0.6,
                             why="To practise drawing with the frame's dialogs.")]
    monkeypatch.setattr(what_she_wants, "get_what_she_wants", lambda: SimpleNamespace(wants=lambda: wants))
    return wants


def _hers(tmp_path) -> HerOwnTime:
    return HerOwnTime(WhatSheDoesNext(tmp_path / "c.json", seed=3), tmp_path / "t.json")


def _built(tmp_path, request, holds: int, of: int) -> Path:
    folder = tmp_path / "live_apps" / request.id
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<!doctype html>", encoding="utf-8")
    (folder / "program.json").write_text(json.dumps({"tried": [{"ok": i < holds} for i in range(of)]}), encoding="utf-8")
    request.made["page"] = str(folder / "index.html")
    return folder


def test_no_open_interest_creates_no_build(ledger, measured_interest):
    measured_interest.clear()

    async def make(request):
        raise AssertionError("there is no interest to explore")

    assert what_she_could_do.things_to_make(make) == []
    assert ledger.all() == []

def test_what_she_wants_made_is_asked_of_herself_and_made_as_anybody_s_is(tmp_path, ledger, measured_interest):
    from core.understanding.requests_of_her import MET, Part

    async def make(request):
        assert request.conversation == "herself" and request.effect == "program"
        assert request.experiment and "practise drawing with the frame's dialogs" in request.purpose
        _built(tmp_path, request, 9, 10)
        request.parts, request.stands = [Part("it shows the tides", "met"), Part("it rings at high water", "met")], MET

    (option,) = what_she_could_do.things_to_make(make)
    came = asyncio.run(option.does())
    assert came.got == 0.9 and "2 of 2 things asked of it are so" in came.what and "90%" in came.what
    (request,) = ledger.all()
    assert request.said == "Build a self-contained offline browser experiment to explore tides."
    assert what_she_could_do.her_own_makes() == [request]
    assert request.experiment_basis == "tides"
    assert what_she_could_do.things_to_make(make) == []

def test_what_she_set_out_to_make_and_did_not_finish_is_hers_to_go_on_with_and_somebody_s_is_not_among_it(tmp_path, ledger, measured_interest):
    from core.understanding.requests_of_her import PARTLY, Part

    own = ledger.asked("A pond of ripples to practise motion.", effect="program", conversation="herself")
    own.experiment = True
    own.parts, own.stands, own.changed_at = [Part("it ripples", "met"), Part("it stills", "unmet")], PARTLY, time.time()
    _built(tmp_path, own, 1, 2)
    theirs = ledger.asked("A dinner planner.", effect="program", conversation="c")
    theirs.stands, theirs.changed_at = PARTLY, time.time()

    async def make(request):
        request.parts[1].stands = "met"
        (Path(request.made["page"]).parent / "program.json").write_text(json.dumps({"tried": [{"ok": True}, {"ok": True}]}), encoding="utf-8")

    go_on, new = what_she_could_do.things_to_make(make)
    assert go_on.id == f"make:{own.id}" and "pond of ripples" in go_on.what
    assert new.id == "make:new:tides" and new.known["held"] == 0.5
    assert asyncio.run(go_on.does()).got == 1.0
    assert [o.id for o in what_she_could_do.left_unmet(make)] == [f"carry_on:{theirs.id}"], "what she makes for herself is not somebody's"


def test_new_work_preserves_legacy_projects(tmp_path, ledger, measured_interest):
    from core.understanding.requests_of_her import MET

    own = ledger.asked("A sketch of falling sand.", effect="program", conversation="herself")
    own.stands = MET
    folder = _built(tmp_path, own, 3, 3)

    async def make(request):
        assert request.id != own.id

    (option,) = what_she_could_do.things_to_make(make)
    asyncio.run(option.does())
    assert folder.is_dir() and not own.removed_at


def test_new_experiments_compete_as_distinct_acts_before_any_is_built(ledger, measured_interest):
    measured_interest.append(SimpleNamespace(thing="folds", label="paper folds", priority=0.4, why="An open question."))
    built = []

    async def make(request):
        built.append(request.experiment_basis)

    tides, folds = what_she_could_do.things_to_make(make)
    assert tides.id == "make:new:tides" and folds.id == "make:new:folds"
    assert folds.why == "An open question."
    assert "held" not in folds.known and not ledger.all()
    asyncio.run(folds.does())
    assert built == ["folds"]

def test_while_a_thing_of_hers_is_being_made_she_does_not_begin_another(tmp_path, ledger, measured_interest, monkeypatch):
    from core.understanding import carrying_out

    own = ledger.asked("A clock face.", effect="program", conversation="herself")
    monkeypatch.setattr(carrying_out, "is_under_way", lambda request: request.id == own.id)

    async def nothing(*_a):
        return None

    assert what_she_could_do.things_to_make(nothing) == []


def test_she_makes_nothing_of_her_own_where_nothing_would_make_it(tmp_path):
    async def nothing(*_a):
        return None

    hers = what_she_could_do.begin_her_own_time(_hers(tmp_path), carry_on=nothing, looks=nothing, tell=nothing, here=lambda: 0.0)
    assert "makes" not in hers._offers
    hers = what_she_could_do.begin_her_own_time(_hers(tmp_path), carry_on=nothing, looks=nothing, tell=nothing, here=lambda: 0.0, make=nothing)
    assert "makes" in hers._offers and what_she_could_do.way_of("make") != ""


@pytest.mark.asyncio
async def test_optional_work_records_observed_progress_before_affect(ledger, monkeypatch):
    from core.cognition import a_decision_asked_of_her_mind
    from core.runtime.matched_progress import (
        CHECK_PROGRESS_SCHEMA,
        CHECK_PROGRESS_SOURCE,
        CheckRun,
        MatchedProgress,
    )
    from core.understanding import carrying_out
    from core.understanding.requests_of_her import Part, RequestsOfHer

    project = ledger.asked("Explore a relationship", effect="program", conversation="herself")
    project.experiment = True
    progress = MatchedProgress(
        CheckRun("bench", "before", (("check", False),)),
        CheckRun("bench", "after", (("check", True),)),
    )
    emitted = []
    bids = []

    def offer(source, payload, reason):
        restored = RequestsOfHer(ledger._where()).get(project.id)
        assert restored.made["sandbox_progress_receipt"] == progress.receipt
        bids.append((source, payload))

    async def appraise(project_id, comparison):
        restored = RequestsOfHer(ledger._where()).get(project_id)
        assert restored.made["sandbox_progress_receipt"] == comparison.receipt
        emitted.append(comparison)

    async def observed(_request, _tell):
        return carrying_out.CameTo(
            "trial", parts=[Part("check held", "met")], sandbox_progress=progress,
        )

    monkeypatch.setattr(carrying_out, "_appraise_sandbox_progress", appraise)
    monkeypatch.setattr(a_decision_asked_of_her_mind, "_publish", offer)
    await carrying_out.carry_out(project, observed, tell=lambda _: None, ledger=ledger)
    await carrying_out.carry_out(project, observed, tell=lambda _: None, ledger=ledger)
    assert emitted == [progress]
    assert bids == [(CHECK_PROGRESS_SOURCE, {"schema": CHECK_PROGRESS_SCHEMA, "gained": 1, "passed": 1, "checked": 1})]


@pytest.mark.asyncio
async def test_sandbox_progress_requires_new_checks_to_pass_after_a_restart(ledger):
    from core.runtime.matched_progress import CheckRun, MatchedProgress
    from core.understanding.requests_of_her import RequestsOfHer

    project = ledger.asked("Explore different designs", effect="program", conversation="herself")
    project.experiment = True
    original = CheckRun("bench", "first", (("renders", False), ("responds", False)))
    initial_progress = CheckRun("bench", "second", (("renders", True), ("responds", False)))
    relabeling = CheckRun("bench", "third", initial_progress.outcomes)
    regression = CheckRun("bench", "fourth", (("renders", False), ("responds", True)))
    next_progress = CheckRun("bench", "fifth", (("renders", True), ("responds", True)))

    first = await ledger.keep_sandbox_result(project, MatchedProgress(original, initial_progress), stands="partly")
    assert first.gained == ("renders",)
    restarted = RequestsOfHer(ledger._where())
    restored = restarted.get(project.id)
    assert await restarted.keep_sandbox_result(restored, MatchedProgress(original, relabeling), stands="partly") is None
    assert await restarted.keep_sandbox_result(restored, MatchedProgress(original, regression), stands="partly") is None
    later = await restarted.keep_sandbox_result(restored, MatchedProgress(original, next_progress), stands="met")
    assert later.before == initial_progress
    assert later.gained == ("responds",)
    assert later.gain == 0.5


@pytest.mark.asyncio
async def test_an_unwritten_result_does_not_advance_sandbox_progress(ledger, monkeypatch):
    from core.runtime.matched_progress import CheckRun, MatchedProgress

    project = ledger.asked("Explore an implementation", effect="program", conversation="herself")
    project.experiment = True
    before = project.stands, project.now, project.changed_at
    progress = MatchedProgress(CheckRun("bench", "first", (("renders", False),)),
                               CheckRun("bench", "second", (("renders", True),)))

    async def failed_write(_snapshot):
        raise OSError("disk unavailable")

    with monkeypatch.context() as failing:
        failing.setattr(ledger, "_write_snapshot", failed_write)
        with pytest.raises(OSError):
            await ledger.keep_sandbox_result(project, progress, stands="met")

    assert not project.sandbox_progress_frontier
    assert "sandbox_progress_receipt" not in project.made
    assert (project.stands, project.now, project.changed_at) == before
    assert await ledger.keep_sandbox_result(project, progress, stands="met") == progress


def _on_a_kit(folder: Path, *, imagined: list[bool] | None = None) -> None:
    from core.making.kits import GAME

    design = {"name": "Crossing", "kind": "game", "pieces": [GAME],
              "course": {"columns": 6, "rows": 6, "kinds": [{"name": "pawn", "moves": [{"how": "step", "dirs": "forward"}]}],
                         "start": [{"kind": "pawn", "side": "both", "rows": 1}], "ends": [{"when": "reach", "then": "wins"}]}}
    (folder / "program.json").write_text(json.dumps({"design": design, "tried": [{"ok": True}]}), encoding="utf-8")
    if imagined is not None:
        (folder / "what_else.json").write_text(json.dumps({"tried": [{"held": h} for h in imagined]}), encoding="utf-8")


def test_what_else_a_thing_she_made_on_a_kit_could_be_is_offered_beside_what_else_she_could_do(tmp_path, ledger, monkeypatch):
    """F26: what else a thing she made could be is offered among everything she could do, and nothing makes it an act; what she
    knows of it is what came of imagining it before."""
    from core.understanding.carriers import building

    on_a_kit = ledger.asked("A race of pawns to practise turns.", effect="program", conversation="herself")
    on_a_kit.experiment = True
    _on_a_kit(_built(tmp_path, on_a_kit, 1, 1), imagined=[True, False, False])
    by_hand = ledger.asked("A pond of ripples to practise motion.", effect="program", conversation="herself")
    by_hand.experiment = True
    _built(tmp_path, by_hand, 1, 1)

    (option,) = what_she_could_do.things_to_imagine()
    assert option.id == f"imagine:{on_a_kit.id}" and option.kind == "imagine" and "race of pawns" in option.what
    assert option.known == {"tried": 3 / 5, "held": 2 / 5}

    asked = {}

    async def what_else_it_could_be(request, *, within_s, stop=None):
        asked.update(request=request, within_s=within_s, stops=stop())
        return 4, 1

    monkeypatch.setattr(building, "what_else_it_could_be", what_else_it_could_be)
    monkeypatch.setattr("core.runtime.foreground_guard.foreground_activity_reason", lambda **_k: "")
    monkeypatch.setattr("core.runtime.work_somebody_asked_for.under_way", lambda: False)
    came = asyncio.run(option.does())
    assert asked["request"] is on_a_kit and asked["within_s"] == what_she_could_do.GOING_ON_S and asked["stops"] is False
    assert came.got == 0.25 and "1 of 4 changes tried held" in came.what


def test_imagining_waits_for_somebody_s_work(tmp_path, ledger, monkeypatch):
    on_a_kit = ledger.asked("A race of pawns to practise turns.", effect="program", conversation="herself")
    on_a_kit.experiment = True
    _on_a_kit(_built(tmp_path, on_a_kit, 1, 1))
    (option,) = what_she_could_do.things_to_imagine()
    assert option.known == {"tried": 0.0, "held": 0.5}
    monkeypatch.setattr("core.runtime.foreground_guard.foreground_activity_reason", lambda **_k: "a person is typing")
    came = asyncio.run(option.does())
    assert came.put_down and came.got == 0.0


def test_a_change_that_held_when_she_imagined_it_may_become_what_she_makes(tmp_path, ledger, monkeypatch):
    """F26: some of what her imagination makes becomes what she does. A change that held is offered as going on making the
    thing so; one taken up, or one that did not hold, is not."""
    from core.understanding.carriers import building

    on_a_kit = ledger.asked("A race of pawns to practise turns.", effect="program", conversation="herself")
    on_a_kit.experiment = True
    folder = _built(tmp_path, on_a_kit, 1, 1)
    _on_a_kit(folder)
    course = {"columns": 6, "rows": 7, "kinds": [{"name": "pawn", "moves": [{"how": "step", "dirs": "forward"}]}],
              "start": [{"kind": "pawn", "side": "both", "rows": 1}], "ends": [{"when": "reach", "then": "wins"}]}
    rows = [{"said": "a number moved at rows: 6 to 7", "held": True, "course": course, "far_from_any": 1},
            {"said": "one left out at ends", "held": False, "course": {**course, "ends": []}},
            {"said": "a choice turned at checkered: False to True", "held": True, "course": {**course, "checkered": True}, "taken_up": 1.0}]
    (folder / "what_else.json").write_text(json.dumps({"tried": rows}), encoding="utf-8")

    take_up, imagine = what_she_could_do.things_to_imagine()
    assert take_up.kind == "make" and take_up.what.endswith("as a number moved at rows: 6 to 7") and imagine.kind == "imagine"
    assert take_up.id == what_she_could_do.things_to_imagine()[0].id, "the same change is offered as the same act"

    async def taken_up(request, given):
        assert request is on_a_kit and given == course
        return True

    monkeypatch.setattr(building, "taken_up", taken_up)
    monkeypatch.setattr("core.runtime.foreground_guard.foreground_activity_reason", lambda **_k: "")
    monkeypatch.setattr("core.runtime.work_somebody_asked_for.under_way", lambda: False)
    came = asyncio.run(take_up.does())
    assert came.got == 1.0 and "it held, and is kept so" in came.what
