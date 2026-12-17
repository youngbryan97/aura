"""The agency pulse only offers work it could independently check."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.agency import cognitive_loop_pathway as clp
from core.container import ServiceContainer


class _Agency:
    def __init__(self, *goals, monologue=""):
        self.state = SimpleNamespace(pending_goals=list(goals))
        self._current_monologue = monologue
        self.registered = []

    def register_pathway_hook(self, pathway, provider):
        assert pathway == "cognitive_loop" and provider is clp.cognitive_loop_provider
        self.registered.append(pathway)


class _Workspace:
    def __init__(self):
        self.calls = []

    async def publish(self, **kwargs):
        self.calls.append(kwargs)
        return True


@pytest.mark.parametrize("flag,enabled", [(None, True), ("0", False), ("1", True)])
def test_the_observed_inquiry_is_registered_by_default(monkeypatch, flag, enabled):
    if flag is None:
        monkeypatch.delenv(clp.ENABLE_FLAG, raising=False)
    else:
        monkeypatch.setenv(clp.ENABLE_FLAG, flag)

    agency = _Agency()
    receipt = clp.register_if_enabled(agency)
    assert receipt["enabled"] is enabled
    assert receipt["registered"] == list(clp.TARGET_PATHWAYS if enabled else ())
    assert receipt["registered"] == agency.registered


def test_the_goal_not_the_monologue_supplies_the_whole_question():
    agency = _Agency(
        {"text": "Already finished", "status": "completed"},
        {"description": "Understand the current memory fault", "status": "pending"},
        monologue="The current monologue is whatever happened to be spoken.",
    )
    assert clp._next_goal_read(agency).query == "Understand the current memory fault"
    agency.state.pending_goals[1]["text"] = "An exact obligation begins here. " * 20
    assert len(clp._next_goal_read(agency).query) > 400


async def _pulse(agency, now=1000.0):
    return await clp.cognitive_loop_provider(pathway="cognitive_loop", now=now, idle_seconds=0.0, agency=agency)


@pytest.mark.parametrize("question,expected,kind", [
    ("2 + 3 = 5", "The equality holds.", "arithmetic"),
    ("What is 20 divided by 17?", "20 / 17 = 20/17.", "calculation"),
    ("Solve (length^2 - 1)/(length - 1) = 0.", "yielded [-1]", "equation"),
    ("Is n^5 - n divisible by 30 for every integer n?", "divisible by 30", "divisibility"),
    ("Is (a^2 - a) * (b^2 - b) divisible by 4 for all integers a and b?", "divisible by 4", "divisibility"),
])
async def test_a_pending_goal_can_broadcast_checked_work_without_a_language_model(monkeypatch, question, expected, kind):
    from dataclasses import replace

    from core.epistemics.checked_answer import AnswerEvidence

    workspace = _Workspace()
    real_get = ServiceContainer.get

    def get(name, default=None):
        if name == "global_workspace":
            return workspace
        if name == "llm_router":
            pytest.fail("The autonomous proof needed a language model.")
        return real_get(name, default=default)

    monkeypatch.setattr(ServiceContainer, "get", get)
    agency = _Agency({"text": question}, monologue="A competing claim with no evidence.")
    assert await _pulse(agency) is None
    assert not agency._cognitive_loop_task.done()
    await agency._cognitive_loop_task
    found = await _pulse(agency)
    assert found["type"] == "internal_reflection" and found["internal_only"]
    assert found["verified"] and found["workspace_admitted"] and found["attempts"] == 1
    assert expected in found["content"]
    evidence = AnswerEvidence.of(found["receipt"]["evidence"])
    assert evidence.matches(question)
    if kind == "calculation":
        assert evidence.candidate == "20/17"
        assert not replace(evidence, answer="20 / 17 = 1.").matches(question)
        assert not replace(evidence, question="What is 20 divided by 18?").matches("What is 20 divided by 18?")
    elif kind == "arithmetic":
        assert evidence.claim_value == "holds"
    elif kind == "equation":
        assert evidence.candidate == "[-1]"
        nearby = question.replace(" = 0.", " = 1.")
        assert not replace(evidence, question=nearby).matches(nearby)
        assert not replace(evidence, answer="It yielded [1].").matches(question)
    else:
        assert evidence.readings[0].artifact["kind"] == kind
    published = [call for call in workspace.calls if call.get("source") == "cognitive_loop_pathway"]
    assert len(published) == 1
    assert published[0]["payload"]["loop_receipt"]["evidence"] == found["receipt"]["evidence"]
    assert published[0]["payload"]["retained_as_belief"] is False


@pytest.mark.asyncio
async def test_an_open_question_records_its_gap_without_drafting_or_publishing(monkeypatch):
    async def no_publication(**_kwargs):
        pytest.fail("An unresolved goal went to the workspace as a conclusion.")

    monkeypatch.setattr(clp, "_publish_result_to_workspace", no_publication)
    agency = _Agency({"text": "Which of these will I want next year?"}, monologue="I already know the answer.")
    assert await _pulse(agency) is None
    await agency._cognitive_loop_task
    assert await _pulse(agency) is None
    receipt = agency._last_cognitive_loop_receipt
    assert receipt["verified"] is False
    assert receipt["attempts"] == 1
    assert receipt["workspace"] == {"admitted": False, "reason": "no_checked_answer"}


@pytest.mark.asyncio
async def test_active_thinking_can_use_a_registered_specialist_with_no_language_generation(monkeypatch):
    from dataclasses import replace

    from core.epistemics.checked_answer import AnswerEvidence

    question = ('{"schema":"aura.native_problem.v1","backend":"quantity bounds",'
                '"inputs":{"expression":"rate * elapsed","to":"count","inputs":'
                '{"rate":{"lower":9,"upper":11,"unit":"1/s"},"elapsed":{"lower":2,"upper":3,"unit":"s"}}}}')
    workspace = _Workspace()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: workspace if name == "global_workspace" else default)
    agency = _Agency({"text": question}, monologue="I cannot do uncertainty calculations.")
    assert await _pulse(agency) is None
    await agency._cognitive_loop_task
    reflection = await _pulse(agency)
    assert reflection["verified"] and reflection["workspace_admitted"]
    evidence = AnswerEvidence.of(reflection["receipt"]["evidence"])
    assert evidence.matches(question) and evidence.candidate == "[18, 33] count"
    modified = question.replace('"upper":11', '"upper":12')
    assert not replace(evidence, question=modified).matches(modified)
    assert not replace(evidence, answer="An unverified calculation.").matches(question)


@pytest.mark.asyncio
@pytest.mark.parametrize("first,other,closed", [
    ("Is n^3 - n divisible by 6 for every integer n?", "Is n * (n - 1) divisible by 2 for every integer n?", True),
    ("Is n^3 - n divisible by 6 for every integer n?", "How should we use that result in a spare-capacity plan?", False),
    ("Solve 3*length = 12.", "Compute 17 times 23.", True),
    ("Solve 3*length = 12.", "How should we use that length to pack an irregular load?", False),
])
async def test_autonomous_thinking_keeps_verified_parts_of_a_compound_goal(monkeypatch, first, other, closed):
    from core.epistemics.checked_answer import AnswerEvidence

    goal = f"{first} {other}"
    workspace = _Workspace()
    original = ServiceContainer.get

    def get(name, default=None):
        if name == "global_workspace":
            return workspace
        if name == "llm_router":
            pytest.fail("Independent clauses reached the language model.")
        return original(name, default=default)

    monkeypatch.setattr(ServiceContainer, "get", get)
    agency = _Agency({"text": goal})
    assert await _pulse(agency) is None
    await agency._cognitive_loop_task
    reflection = await _pulse(agency)
    receipt = agency._last_cognitive_loop_receipt
    assert receipt["query"] == goal
    assert receipt["verified"] is closed, receipt
    _, proved, following = receipt["stages"]
    assert AnswerEvidence.of(proved["evidence"]).matches(first)
    assert following["question"] == other
    if closed:
        assert reflection["verified"] and reflection["workspace_admitted"]
        group = receipt["evidence"]
        assert group["question"] == goal
        assert len(group["readings"]) == 2
        assert AnswerEvidence.of(group["readings"][1]).matches(other)
    else:
        assert reflection is None and "evidence" not in following
        assert all(call.get("source") != "cognitive_loop_pathway" for call in workspace.calls)


@pytest.mark.asyncio
async def test_a_monologue_cannot_schedule_its_own_activity():
    agency = _Agency(monologue="Is n^5 - n divisible by 30 for every integer n?")
    assert await _pulse(agency) is None
    assert not hasattr(agency, "_cognitive_loop_task")


@pytest.mark.asyncio
async def test_cooldown_prevents_firing_the_loop_every_pulse(monkeypatch):
    monkeypatch.setattr(clp, "COOLDOWN_SECONDS", 180.0)

    async def approved(**_kwargs):
        return {"admitted": True, "reason": "accepted_for_competition"}

    monkeypatch.setattr(clp, "_publish_result_to_workspace", approved)
    agency = _Agency({"text": "2 + 3 = 5"}, {"text": "2 + 4 = 6"})
    assert await _pulse(agency, 1000.0) is None
    await agency._cognitive_loop_task
    assert (await _pulse(agency, 1000.0))["verified"]
    assert await _pulse(agency, 1005.0) is None
    assert agency._cognitive_loop_task is None
    assert await _pulse(agency, 1200.0) is None
    await agency._cognitive_loop_task
    assert (await _pulse(agency, 1200.0))["receipt"]["query"] == "2 + 4 = 6"


@pytest.mark.asyncio
async def test_a_delivered_proof_waits_for_a_new_goal_or_a_change(monkeypatch):
    monkeypatch.setattr(clp, "COOLDOWN_SECONDS", 0.0)
    workspace = _Workspace()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: workspace if name == "global_workspace" else default)
    goal = {"text": "Solve 3*x = 12."}
    agency = _Agency(goal)
    for now, text in ((1000.0, goal["text"]), (1002.0, "Solve 3*x = 15.")):
        goal["text"] = text
        assert await _pulse(agency, now) is None
        await agency._cognitive_loop_task
        assert (await _pulse(agency, now))["receipt"]["query"] == text
        assert await _pulse(agency, now + 1) is None
        assert agency._cognitive_loop_task is None
    reflections = [call for call in workspace.calls if call.get("source") == "cognitive_loop_pathway"]
    assert len(reflections) == 2


@pytest.mark.asyncio
async def test_workspace_refuses_a_conclusion_without_a_checked_reading(monkeypatch):
    def no_lookup(*_args, **_kwargs):
        pytest.fail("An unverified conclusion reached the workspace.")

    monkeypatch.setattr(ServiceContainer, "get", no_lookup)
    for receipt in ({"verified": False}, {"verified": True}):
        result = await clp._publish_result_to_workspace(
            answer="A tentative internal conclusion", pathway="cognitive_loop", loop_receipt=receipt,
        )
        assert result == {"admitted": False, "reason": "no_checked_answer"}


@pytest.mark.asyncio
async def test_task_tracker_rejection_closes_cycle_and_rolls_back_cooldown(monkeypatch):
    class RejectingTracker:
        def create_task(self, _cycle, *, name):
            assert name == "agency.cognitive_loop.cycle"
            return None

    degradations = []
    monkeypatch.setattr(clp, "_degrade", lambda error, action, **kwargs: degradations.append((error, action)))
    monkeypatch.setattr("core.utils.task_tracker.get_task_tracker", lambda: RejectingTracker())
    agency = _Agency({"text": "2 + 3 = 5"})
    assert await _pulse(agency) is None
    assert agency._cognitive_loop_last_run is None
    assert not hasattr(agency, "_cognitive_loop_task")
    assert degradations[-1][1] == "cognitive-loop supervised task creation rejected"


@pytest.mark.asyncio
async def test_a_pending_gap_does_not_starve_a_later_goal(monkeypatch):
    monkeypatch.setattr(clp, "COOLDOWN_SECONDS", 0.0)

    async def approved(**_kwargs):
        return {"admitted": True}

    monkeypatch.setattr(clp, "_publish_result_to_workspace", approved)
    agency = _Agency({"text": "An unresolved question?"}, {"text": "2 + 3 = 5"})
    assert await _pulse(agency) is None
    await agency._cognitive_loop_task
    assert await _pulse(agency) is None
    assert agency._last_cognitive_loop_receipt["query"] == "An unresolved question?"
    assert await _pulse(agency, now=1001.0) is None
    await agency._cognitive_loop_task
    found = await _pulse(agency, now=1001.0)
    assert found["verified"]
    assert found["receipt"]["query"] == "2 + 3 = 5"


@pytest.mark.asyncio
@pytest.mark.parametrize("replace_goal", [False, True])
async def test_removing_the_goal_discards_a_result_already_in_flight(monkeypatch, replace_goal):
    from core.epistemics.checked_answer import checked_answer
    from core.learning.cognitive_loop import LoopResult

    began = asyncio.Event()
    released = asyncio.Event()

    async def work(question):
        began.set()
        await released.wait()
        evidence = checked_answer(question)
        assert evidence is not None
        return LoopResult(question, evidence.answer, True, 1, [], False, {"source": "arithmetic"})

    async def no_publication(**_kwargs):
        pytest.fail("The goal had been cancelled before the result arrived.")

    monkeypatch.setattr(clp, "build_live_loop", lambda: SimpleNamespace(arun=work))
    monkeypatch.setattr(clp, "_publish_result_to_workspace", no_publication)
    goal = {"text": "2 + 3 = 5"}
    agency = _Agency(goal)
    assert await _pulse(agency) is None
    await began.wait()
    if replace_goal:
        agency.state.pending_goals[:] = [dict(goal)]
    else:
        goal["status"] = "cancelled"
    released.set()
    await agency._cognitive_loop_task
    assert await _pulse(agency) is None
    assert agency._last_cognitive_loop_receipt["workspace"]["reason"] == "goal_no_longer_pending"
