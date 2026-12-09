from types import SimpleNamespace

import pytest

from core.runtime.errors import get_degradation_tracker
from core.volition import VolitionEngine


class SampleSoul:
    def __init__(self, name: str, urgency: float):
        self.drive = SimpleNamespace(name=name, urgency=urgency)

    def get_dominant_drive(self):
        return self.drive


def _orchestrator(**overrides):
    values = {
        "cognitive_engine": None,
        "status": SimpleNamespace(running=True),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_lowercase_competence_drive_sets_the_gap_her_faculty_model_measured(monkeypatch):
    import core.metacognition.faculty_model as faculty_model

    monkeypatch.setattr(faculty_model, "improvement_goal", lambda: {
        "objective": "Raise recall", "origin": "intrinsic_competence_faculty", "faculty": "recall"})
    engine = VolitionEngine(_orchestrator(soul=SampleSoul("competence", 0.8)))

    goal = engine._check_soul_drives()

    assert goal["origin"] == "intrinsic_competence_faculty"
    assert goal["faculty"] == "recall"


def test_lowercase_curiosity_drive_sets_no_sentence_as_her_goal():
    engine = VolitionEngine(_orchestrator(soul=SampleSoul("curiosity", 0.8)))

    assert engine._check_soul_drives() is None


@pytest.mark.asyncio
async def test_volition_does_not_route_an_inquiry_into_web_search(monkeypatch):
    def read_private_inquiry():
        pytest.fail("Volition cannot consume the local inquiry queue")

    inquiry = SimpleNamespace(get_active_question=read_private_inquiry)
    engine = VolitionEngine(_orchestrator(inquiry_engine=inquiry))
    monkeypatch.setattr(engine, "_check_soul_drives", lambda: None)
    monkeypatch.setattr(engine, "_seconds_since_activity", lambda *_now: 0.0)
    assert await engine._search_for_autonomous_goals() == []


@pytest.mark.asyncio
async def test_tick_fails_closed_when_unified_will_is_unavailable(monkeypatch):
    import core.will as will

    get_degradation_tracker().reset()
    engine = VolitionEngine(_orchestrator())

    def broken_get_will():
        broken_get_will.called = True
        raise RuntimeError("will offline")

    async def should_not_search():
        should_not_search.called = True
        raise AssertionError("volition searched for goals after Will failure")

    monkeypatch.setattr(will, "get_will", broken_get_will)
    monkeypatch.setattr(engine, "_search_for_autonomous_goals", should_not_search)

    assert await engine.tick(current_goal=None) is None
    assert getattr(broken_get_will, "called", False) is True
    assert getattr(should_not_search, "called", False) is False
    assert any(
        "suppressed autonomous volition tick" in record.action
        for record in get_degradation_tracker().recent(subsystem="volition_will_gate")
    )


def test_a_connection_drive_asks_nothing_of_the_will_and_sets_no_goal(monkeypatch):
    """It set "Reach out to the user — say something genuine, not a check-in template" until 8 December 2026. What she
    has to tell somebody is offered by her own time."""
    import core.will as will

    engine = VolitionEngine(_orchestrator(soul=SampleSoul("connection", 0.95)))
    engine.last_speak_time = 0.0
    monkeypatch.setattr(will, "get_will", lambda: pytest.fail("a connection drive asked the will to speak"))

    assert engine._check_soul_drives() is None
    assert engine.unanswered_speak_count == 0
