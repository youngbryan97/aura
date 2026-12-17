"""She sets out on an objective of her own, takes its steps by the parts of her that take each sort of act, and ends it on
what they came to (F22).

LIVE 27 November 2026 her own goals were what her drives named, and "Acting on relief: stabilize" was worked seventeen
times for less than nothing each time. Bryan: "We need better strategic intelligence as well. In terms of being able to
independently construct and sustain a complex strategic objective".
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.agency import her_objectives as objectives
from core.agency.her_objectives import Doers
from core.agency.projects import CriterionCheck, Lifecycle, Milestone, ProjectLedger
from core.agency.what_she_does_next import CameOf

pytestmark = pytest.mark.unit

WHAT = "I want to keep what I learn across my restarts."
FIND, MAKE = "I will find out how other systems keep what they learn across restarts.", "I will make a tool that checks my records survive a restart."
DONE_WHEN, NOT_WORTH_IT_IF = "A tool shows that my records survive a restart.", "My records already survive every restart."


def _hers():
    return SimpleNamespace(chooser=SimpleNamespace(how_she_chooses=lambda: {"kinds": {"make": {"done": 3, "came_to": -1.0}}}), found=[])


@pytest.fixture
def ledger(tmp_path):
    return ProjectLedger(path=tmp_path / "ledger.jsonl")


def _set_out(ledger, *more):
    """One that is not measured, with the steps it has: finding out, and a making that waits on it."""
    project = ledger.propose(origin_drive="knowing myself", thesis=WHAT, acceptance_criteria=[DONE_WHEN], why="I lose it.",
                             not_worth_it_if=NOT_WORTH_IT_IF, milestones=[
                                 Milestone(id="MS-0", description=FIND, kind="find_out"),
                                 Milestone(id="MS-1", description=MAKE, kind="make", after=["MS-0"]), *more])
    return ledger.transition(project.project_id, Lifecycle.ACTIVE, reason="set out on")


def _doers(results: dict[str, list[tuple[str, CameOf]]], stands: dict[str, tuple[str, str]]):
    taken: list[tuple[str, str, list[str]]] = []

    def does(kind):
        async def one(step):
            taken.append((kind, step.description, list(step.given)))
            return results[kind].pop(0)
        return one

    return Doers(does={kind: does(kind) for kind in ("find_out", "make", "change")},
                 stands=lambda kind, key: stands.get(key, (objectives.GOING, ""))), taken


def test_first_objective_reads_the_project_ledger_off_the_event_loop(ledger, monkeypatch):
    import threading

    called = []

    def open_ledger():
        called.append(threading.get_ident())
        return ledger

    monkeypatch.setattr(objectives, "get_ledger", open_ledger)
    doers, _ = _doers({}, {})
    asyncio.run(objectives.objectives_of_hers(_hers(), doers))
    assert called and called[0] != threading.get_ident()


def test_with_nothing_set_out_on_she_is_offered_setting_out(ledger):
    doers, _ = _doers({}, {})
    options = asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))
    assert [o.id for o in options] == ["objective:new"] and options[0].kind == "objective"


@pytest.mark.parametrize("found", [True, False])
def test_she_sets_out_only_from_what_she_has_measured_and_her_model_is_not_asked(ledger, monkeypatch, found):
    """Bryan, 30 November 2026: "The point is for the system to be the authority and direction. Not the model"."""
    from core.agency import bettering_herself as bettering

    async def set_out_to_better(_hers, held):
        assert held is ledger
        return CameOf(got=1.0, what="from what she measured") if found else None

    monkeypatch.setattr(bettering, "set_out_to_better", set_out_to_better)
    doers, _ = _doers({}, {})
    (new,) = asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))
    came = asyncio.run(new.does())
    assert came.what == ("from what she measured" if found else "she has measured nothing she falls short in that she could tell a change of")
    assert came.declined is not found and ledger.all() == []
    assert found or abs(came.reward(240.0)) < 0.1, "finding nothing to set out on is no failure (28 November 2026: it came to -1.00)"


# ── one that may not be worth going on with ─────────────────────────────────


def _came_to_nothing_twice(ledger, project, milestone):
    doers, _ = _doers({"find_out": [("inq", CameOf(got=0.0, what="nothing read answers it"))] * 2,
                       "make": [("req", CameOf(got=0.0, what="it could not be made"))] * 2}, {})
    for _ in range(2):
        asyncio.run(objectives.take_a_step(project.project_id, milestone, doers, ledger=ledger))
    (over,) = asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))
    assert over.id == f"objective:{project.project_id}:over" and "2 passes" in over.why
    return asyncio.run(over.does())


def test_a_step_that_comes_to_nothing_twice_is_set_aside_with_all_that_waits_on_it_and_the_rest_goes_on(ledger):
    last = Milestone(id="MS-2", description="I will write down what the tool shows.", kind="make", after=["MS-1"])
    apart = Milestone(id="MS-3", description="I will find out how a bell is cast.", kind="find_out")
    project = _set_out(ledger, last, apart)
    came = _came_to_nothing_twice(ledger, project, "MS-0")
    held = ledger.get(project.project_id)
    assert came.got == 1.0 and held.lifecycle == Lifecycle.ACTIVE and "3 of its steps" in came.what
    first, second, third, fourth = held.milestones
    assert "2 passes" in first.set_aside and second.set_aside == third.set_aside == "it waits on one that was set aside" and not fourth.set_aside
    assert held.revisions[-1].reason == first.set_aside and _offered(ledger, _doers({}, {})[0]) == [f"objective:{project.project_id}:MS-3"]


def test_where_that_leaves_nothing_and_none_of_it_was_done_it_is_ended_with_why(ledger):
    project = _set_out(ledger)
    came = _came_to_nothing_twice(ledger, project, "MS-0")
    held = ledger.get(project.project_id)
    assert came.got == 1.0 and held.lifecycle == Lifecycle.ABANDONED and "2 passes" in held.revisions[-1].reason
    assert objectives.standing(ledger) is None


def test_interrupted_pass_does_not_erase_the_record_of_stalled_work(ledger):
    project = _set_out(ledger)
    failed = ("inquiry", CameOf(what="no progress measured"))
    interrupted = ("", CameOf(put_down=True, what="the host reclaimed compute"))
    doers, _ = _doers({"find_out": [failed, interrupted, failed]}, {})
    for _ in range(3):
        asyncio.run(objectives.take_a_step(project.project_id, "MS-0", doers, ledger=ledger))

    reopened = ProjectLedger(ledger.path)
    step = reopened.get(project.project_id).milestones[0]
    assert (step.tries, step.fruitless, step.key) == (2, 2, "inquiry")
    assert _offered(reopened, doers) == [f"objective:{project.project_id}:over"]


@pytest.mark.parametrize("revise_while_running", [False, True])
def test_completion_and_its_pass_are_kept_together_for_the_current_milestone(ledger, revise_while_running):
    project = _set_out(ledger)
    project_id = project.project_id

    async def find(_step):
        if revise_while_running:
            await asyncio.to_thread(ledger.revise, project_id, reason="the intended result changed", diff={
                "milestones": [Milestone(id="MS-0", description="Check working backups.", kind="find_out")],
            })
        return "inquiry", CameOf(got=1.0, what="checked the original inquiry")

    doers = Doers(does={"find_out": find}, stands=lambda *_args: (objectives.DONE, "verified result"))
    came = asyncio.run(objectives.take_a_step(project_id, "MS-0", doers, ledger=ledger))
    reloaded = ProjectLedger(ledger.path).get(project_id)
    step = reloaded.milestones[0]
    if revise_while_running:
        assert came.put_down and step.tries == 0 and step.completed_at is None and not reloaded.artifacts
    else:
        assert came.got == 1.0 and step.tries == 1 and step.completed_at is not None
        assert step.came == ["checked the original inquiry"] and reloaded.artifacts == ["verified result"]


def test_where_some_of_it_was_done_what_it_came_to_is_seen(ledger):
    project = _set_out(ledger)
    done, _ = _doers({"find_out": [("inq", CameOf(got=1.0, what="answered"))]}, {"inq": (objectives.DONE, "a page")})
    asyncio.run(objectives.take_a_step(project.project_id, "MS-0", done, ledger=ledger))
    _came_to_nothing_twice(ledger, project, "MS-1")
    held = ledger.get(project.project_id)
    assert held.lifecycle == Lifecycle.ACTIVE and held.milestones[0].completed_at is not None and held.milestones[1].set_aside
    assert _offered(ledger, done) == [f"objective:{project.project_id}:end"]


def test_step_prose_does_not_end_an_objective(ledger):
    project = _set_out(ledger)
    doers, _ = _doers({"find_out": [("inq", CameOf(got=1.0, what=NOT_WORTH_IT_IF))]}, {})
    asyncio.run(objectives.take_a_step(project.project_id, "MS-0", doers, ledger=ledger))
    assert ledger.get(project.project_id).lifecycle == Lifecycle.ACTIVE
    assert _offered(ledger, doers) == [f"objective:{project.project_id}:MS-0"]


def test_a_step_is_offered_once_what_it_waits_on_is_done_and_is_done_only_when_what_takes_it_says_so(ledger):
    _set_out(ledger)
    project = objectives.standing(ledger)
    first, second = project.milestones
    doers, taken = _doers({"find_out": [("inq", CameOf(got=0.5, what="asked one, answered: they write a journal"))] * 2,
                           "make": [("req", CameOf(got=1.0, what="made it"))]}, {})
    offered = asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))
    assert [o.id for o in offered] == [f"objective:{project.project_id}:{first.id}"], "the make waits on the finding out"
    came = asyncio.run(offered[0].does())
    held = ledger.get(project.project_id)
    assert came.got == 0.5 and held.milestones[0].completed_at is None, "a pass is not the step done"
    assert held.milestones[0].key == "inq" and held.milestones[0].tries == 1
    # What takes it says it is done.
    done, _ = _doers({"find_out": [("inq", CameOf(got=1.0, what="every question answered: they write a journal"))],
                      "make": [("req", CameOf(got=1.0, what="made it"))]}, {"inq": (objectives.DONE, "https://example.org/journal")})
    asyncio.run(objectives.take_a_step(project.project_id, first.id, done, ledger=ledger))
    held = ledger.get(project.project_id)
    assert held.milestones[0].completed_at is not None and "https://example.org/journal" in held.artifacts
    offered = asyncio.run(objectives.objectives_of_hers(_hers(), done, ledger=ledger))
    assert [o.id for o in offered] == [f"objective:{project.project_id}:{second.id}"]


def test_what_a_step_waited_on_came_to_is_given_to_it(ledger):
    _set_out(ledger)
    project = objectives.standing(ledger)
    first, second = project.milestones
    doers, taken = _doers({"find_out": [("inq", CameOf(got=1.0, what="answered: they write a journal"))],
                           "make": [("req", CameOf(got=0.4, what="begun"))]}, {"inq": (objectives.DONE, "a page")})
    asyncio.run(objectives.take_a_step(project.project_id, first.id, doers, ledger=ledger))
    asyncio.run(objectives.take_a_step(project.project_id, second.id, doers, ledger=ledger))
    assert taken[-1][0] == "make" and taken[-1][2] == [f"{first.description}: answered: they write a journal"]


def test_prose_only_completion_is_held_without_repeating_after_restart(ledger):
    project = _set_out(ledger)
    for milestone in project.milestones:
        ledger.complete_milestone(project.project_id, milestone.id, artifacts=["It works perfectly."])
    doers, _ = _doers({}, {})
    (option,) = asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))
    came = asyncio.run(option.does())
    assert came.declined and "independent checks" in came.what
    held = ProjectLedger(ledger.path)
    state = held.get(project.project_id)
    assert state.lifecycle == Lifecycle.BLOCKED and not state.completion_checks
    assert state.artifacts == ["It works perfectly."] * 2
    assert _offered(held, doers) == ["objective:new"]


def test_completion_requires_every_current_criterion(ledger):
    project = _set_out(ledger)
    pid = project.project_id
    for milestone in project.milestones:
        ledger.complete_milestone(pid, milestone.id, artifacts=["artifact"])
    check = CriterionCheck(DONE_WHEN, "restart_probe", (("passed_runs", 1),))
    scope = project.acceptance_scope()
    extra = "All saved records can be read."
    ledger.revise(pid, reason="include the read probe", diff={"acceptance_criteria": [DONE_WHEN, extra]})
    with pytest.raises(ValueError, match="changed since"):
        ledger.mark_completed(pid, scope=scope, checks=(check,), reflection="")
    scope = project.acceptance_scope()
    with pytest.raises(ValueError, match="every acceptance criterion"):
        ledger.mark_completed(pid, scope=scope, checks=(check,), reflection="")
    with pytest.raises(ValueError, match="recorded acceptance checks"):
        ledger.transition(pid, Lifecycle.COMPLETED)
    with pytest.raises(ValueError, match="recorded acceptance checks"):
        ledger.revise(pid, reason="prose alone", diff={"lifecycle": Lifecycle.COMPLETED})
    read = CriterionCheck(extra, "record_probe", (("unreadable_records", 0),))
    ledger.mark_completed(pid, scope=scope, checks=(check, read), reflection="Both probes passed.")
    done = ProjectLedger(ledger.path).get(pid)
    assert done.lifecycle == Lifecycle.COMPLETED and done.completion_checks == [check, read]


def test_what_she_set_out_to_do_is_read_back_whole_after_a_restart(ledger, tmp_path):
    _set_out(ledger)
    project = objectives.standing(ledger)
    doers, _ = _doers({"find_out": [("inq", CameOf(got=0.5, what="asked one"))]}, {})
    asyncio.run(objectives.take_a_step(project.project_id, project.milestones[0].id, doers, ledger=ledger))
    again = ProjectLedger(path=tmp_path / "ledger.jsonl")
    held = objectives.standing(again)
    assert held is not None and held.project_id == project.project_id
    first, second = held.milestones
    assert (first.kind, first.key, first.tries, first.came) == ("find_out", "inq", 1, ["asked one"])
    assert second.after == [first.id] and held.not_worth_it_if == NOT_WORTH_IT_IF


class _CutsWhatDoesNotFit:
    """A reader of entailment standing in for hers: it reads as much of the premise as fits beside the statement and cuts the
    rest, as hers does, and finds a statement borne out where its words are in what it read."""

    max_length = 40
    tokenizer = SimpleNamespace(tokenize=str.split, model_max_length=40)

    def predict(self, pairs):
        import numpy as np

        out = []
        for premise, statement in pairs:
            read = " ".join(premise.split()[: self.max_length - len(statement.split()) - 3])
            denied = statement.startswith("It is not true that ")
            inner = statement[len("It is not true that "):] if denied else statement
            there = inner.rstrip(".").lower() in read.lower()
            # contradiction, entailment, neutral
            out.append([3.0, 0.0, 0.0] if there and denied else [0.0, 3.0, 0.0] if there else [0.0, 0.0, 3.0])
        return np.asarray(out)


def test_a_step_named_late_in_long_words_is_read_in_a_passage_of_its_own(monkeypatch):
    from core.self import how_her_words_stand as reader

    monkeypatch.setattr(reader, "_reader", lambda: (_CutsWhatDoesNotFit(), {"contradiction": 0, "entailment": 1, "neutral": 2}))
    filler = " ".join(f"On day {n} it rained in a town I have never seen." for n in range(12))
    step = "I will build a tool that checks my records survive."
    words = f"{filler} Last of all, {step[0].lower()}{step[1:]}"
    assert (reader.whether_her_words_bear_it_out(words, step) or 0.0) <= 0.0, "read whole, the reader cut the step off"
    assert reader.what_her_words_say_of(words, step) == 1
    assert reader.what_her_words_say_of(filler, step) == 0


# ── more than one, where the rest wait ──────────────────────────────────────


def _another(ledger, what, *, key="", measured=None, kind="make"):
    project = ledger.propose(origin_drive="x", thesis=what, acceptance_criteria=["it is so"], measured=measured or {},
                             milestones=[Milestone(id="MS-0", description=f"I will do {what}.", kind=kind)])
    ledger.transition(project.project_id, Lifecycle.ACTIVE, reason="set out on")
    if key:
        ledger.milestone_changed(project.project_id, "MS-0", key=key)
    return ledger.get(project.project_id)


def _offered(ledger, doers):
    return [o.id for o in asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))]


def test_the_steps_of_all_she_set_out_to_do_are_hers_to_choose_among(ledger):
    first, second = _another(ledger, "a map"), _another(ledger, "a bell")
    doers, _ = _doers({}, {})
    assert objectives.all_standing(ledger) == [first, second] and objectives.standing(ledger) == first
    assert _offered(ledger, doers) == [f"objective:{first.project_id}:MS-0", f"objective:{second.project_id}:MS-0"]


def test_where_one_waits_the_rest_go_on_and_where_all_do_she_can_set_out_on_another(ledger):
    """One that waits for Bryan's word, or for enough to measure it by, can wait for weeks."""
    waits, goes = _another(ledger, "a map", key="waits"), _another(ledger, "a bell", key="goes")
    stands = {"waits": (objectives.WAITS, "")}
    doers, _ = _doers({}, stands)
    assert _offered(ledger, doers) == [f"objective:{goes.project_id}:MS-0"], "with something to do, she sets out on nothing more"
    stands["goes"] = (objectives.WAITS, "")
    (new,) = asyncio.run(objectives.objectives_of_hers(_hers(), doers, ledger=ledger))
    assert new.id == "objective:new" and new.known["waiting"] == pytest.approx(2 / 3) and "2 more" in new.why
    # What she sets out on then is beside them.
    _set_out(ledger)
    assert [p.thesis for p in objectives.all_standing(ledger)] == ["a map", "a bell", WHAT]
    assert waits in objectives.all_standing(ledger)
    assert _offered(ledger, doers) == [f"objective:{objectives.all_standing(ledger)[2].project_id}:MS-0"]


def test_while_one_waits_on_what_it_is_measured_by_she_may_set_out_on_another(ledger, monkeypatch):
    """Of another act only (bettering_herself.being_bettered). Until 17 December 2026 she set out on none while one was
    measured, and one waited from the 13th for outcomes of an act that came about three times a day."""
    from core.agency import bettering_herself as bettering

    monkeypatch.setattr(bettering, "settled", lambda *_how: "")
    _another(ledger, "fewer slips", measured={"key": "slips", "of": "carry_on", "least": 3}, kind="measured")
    doers, _ = _doers({}, {})
    assert _offered(ledger, doers) == ["objective:new"], "its step waits for what is to come"
    assert bettering.being_bettered(ledger) == {"carry_on"}
    for project in objectives.all_standing(ledger):
        ledger.transition(project.project_id, Lifecycle.ABANDONED, reason="over")
    assert _offered(ledger, doers) == ["objective:new"] and bettering.being_bettered(ledger) == set()


@pytest.mark.parametrize("ends", [True, False])
def test_one_that_is_settled_as_it_is_looked_at_is_offered_as_it_stands_then(ledger, monkeypatch, ends):
    from core.agency import bettering_herself as bettering

    measured, other = _another(ledger, "fewer slips", measured={"key": "slips", "least": 3}, kind="change"), _another(ledger, "a bell")

    def settled(project, _hers, held):
        if ends:
            held.transition(project.project_id, Lifecycle.ABANDONED, reason="it was not so")
        return "done"

    monkeypatch.setattr(bettering, "settled", settled)
    doers, _ = _doers({}, {})
    bell = f"objective:{other.project_id}:MS-0"
    assert _offered(ledger, doers) == ([bell] if ends else [f"objective:{measured.project_id}:MS-0", bell])
