import time
from types import SimpleNamespace

import pytest

import core.volition as volition_module
from core.volition import VolitionEngine


@pytest.fixture
def orchestrator():
    return OrchestratorProbe()

@pytest.fixture
def engine(orchestrator, monkeypatch, tmp_path):
    paths = SimpleNamespace(
        home_dir=tmp_path,
        brain_dir=tmp_path / "brain",
        data_dir=tmp_path / "data",
    )
    paths.brain_dir.mkdir(parents=True, exist_ok=True)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(volition_module.config, "paths", paths)
    monkeypatch.setattr(
        "core.will.get_will",
        lambda: SimpleNamespace(
            decide=lambda *args, **kwargs: SimpleNamespace(
                is_approved=lambda: True,
                receipt_id="will_unit_test",
            ),
            verify_receipt=lambda _receipt_id: True,
        ),
    )
    return VolitionEngine(orchestrator)


class StatusProbe:
    def __init__(self, running=True):
        self.running = running


class DriveProbe:
    def __init__(self, name="Connection", urgency=0.5):
        self.name = name
        self.urgency = urgency


class SoulProbe:
    def __init__(self):
        self.drive = DriveProbe()

    def get_dominant_drive(self):
        return self.drive


class ProjectStoreProbe:
    def __init__(self):
        self.active_projects = []

    def get_active_projects(self):
        return list(self.active_projects)


class StrategicPlannerProbe:
    def __init__(self):
        self.next_task = None

    def get_next_task(self, _project_id):
        return self.next_task


class OrchestratorProbe:
    def __init__(self):
        self.status = StatusProbe()
        self.cognitive_engine = object()
        self.project_store = ProjectStoreProbe()
        self.strategic_planner = StrategicPlannerProbe()
        self.soul = SoulProbe()
        self.conversation_history = []


def test_init(engine, orchestrator):
    assert engine.orchestrator == orchestrator
    assert engine.brain == orchestrator.cognitive_engine
    assert engine.boredom_threshold == 45
    assert not engine.is_dreaming
    assert engine._consecutive_idle_cycles == 0
    # No subjects are written in for her: what she wants to find out is her own time's to offer.
    for name in ("general_interests", "fun_interests", "technical_interests", "impulse_templates", "milestones"):
        assert not hasattr(engine, name), name


@pytest.mark.asyncio
async def test_tick_skip_not_running(engine):
    engine.orchestrator.status.running = False
    assert await engine.tick(current_goal=None) is None


@pytest.mark.asyncio
async def test_tick_skip_has_goal(engine):
    engine.last_activity_time = 0.0
    engine._consecutive_idle_cycles = 5

    assert await engine.tick(current_goal="Working on a user request") is None

    assert engine.last_activity_time > 0.0
    assert engine._consecutive_idle_cycles == 0


@pytest.mark.asyncio
async def test_idle_she_is_offered_the_next_line_of_her_task_list(engine):
    engine.last_activity_time = time.monotonic() - 100
    engine.boredom_threshold = 45
    engine.orchestrator.strategic_planner = None
    task_dir = volition_module.config.paths.brain_dir / "phase"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.md").write_text("- [x] Done already\n- [ ] Refactor Core\n", encoding="utf-8")

    goals = await engine._search_for_autonomous_goals()

    assert [goal["origin"] for goal in goals] == ["intrinsic_duty"]
    assert "Refactor Core" in goals[0]["objective"]


@pytest.mark.asyncio
async def test_idle_with_nothing_on_her_record_to_do_she_is_set_no_goal(engine):
    """Until 8 December 2026 an idle cycle drew a reflection or a curiosity goal at random from sentences written
    for her; with no task of hers waiting, there is now nothing to set."""
    engine.last_activity_time = time.monotonic() - 100
    engine.orchestrator.soul.drive.name = "Curiosity"
    engine.orchestrator.soul.drive.urgency = 0.95

    assert await engine._search_for_autonomous_goals() == []


@pytest.mark.asyncio
async def test_generate_duty_goal_strategic(engine):
    engine.orchestrator.project_store.active_projects = [
        SimpleNamespace(name="Test Project", id="proj_1")
    ]
    engine.orchestrator.strategic_planner.next_task = SimpleNamespace(
        description="Test task description",
        id="task_1",
    )

    goal = await engine._generate_duty_goal()
    assert goal is not None
    assert goal["origin"] == "intrinsic_duty_strategic"
    assert "Test Project" in goal["objective"]


def test_notify_activity(engine):
    engine.last_activity_time = 0.0
    engine._consecutive_idle_cycles = 10
    engine.unanswered_speak_count = 3
    engine.speak_backoff_multiplier = 4.0

    engine.notify_activity()

    assert engine.last_activity_time > 0.0
    assert engine._consecutive_idle_cycles == 0
    assert engine.unanswered_speak_count == 0
    assert engine.speak_backoff_multiplier == 1.0


@pytest.mark.parametrize("drive", ["Connection", "Curiosity"])
def test_a_connection_or_curiosity_drive_sets_no_sentence_as_her_goal(engine, drive):
    engine.orchestrator.soul.drive.name = drive
    engine.orchestrator.soul.drive.urgency = 0.95
    engine.last_speak_time = 0.0

    assert engine._check_soul_drives() is None


@pytest.mark.asyncio
async def test_generate_duty_goal_fallback(engine):
    engine.orchestrator.strategic_planner = None
    task_dir = volition_module.config.paths.brain_dir / "phase"
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.md").write_text("- [ ] Refactor Core\n", encoding="utf-8")

    goal = await engine._generate_duty_goal()

    assert goal is not None
    assert goal["origin"] == "intrinsic_duty"
    assert "Refactor Core" in goal["objective"]


def test_the_competence_drive_sets_the_gap_her_faculty_model_measured_and_nothing_else(engine, monkeypatch):
    """It set "Run a self-diagnosis to check system health and fix anything broken." whenever nothing was measured."""
    import core.metacognition.faculty_model as faculty_model

    engine.orchestrator.soul.drive.name = "Competence"
    engine.orchestrator.soul.drive.urgency = 0.6

    measured = {"objective": "Raise recall: it answered 4 of 10", "origin": "intrinsic_competence_faculty"}
    monkeypatch.setattr(faculty_model, "improvement_goal", lambda: dict(measured))
    goal = engine._check_soul_drives()
    assert goal["objective"] == measured["objective"]
    assert goal["origin"] == "intrinsic_competence_faculty"

    monkeypatch.setattr(faculty_model, "improvement_goal", lambda: None)
    assert engine._check_soul_drives() is None


def test_select_and_parse_goal(engine):
    goals = [
        {"objective": "A task list's line", "origin": "intrinsic_duty", "id": "1"},
        {"objective": "Strategic duty", "origin": "intrinsic_duty_strategic", "id": "2"}
    ]

    selected = engine._select_and_parse_goal(goals)
    # Strategic duty always overrides
    assert selected["origin"] == "intrinsic_duty_strategic"

    # Test selecting the first if no strategic
    goals = [
        {"objective": "A task list's line", "origin": "intrinsic_duty", "id": "1"},
    ]
    selected = engine._select_and_parse_goal(goals)
    assert selected["origin"] == "intrinsic_duty"
