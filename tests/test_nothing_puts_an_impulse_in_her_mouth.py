"""Nothing of hers writes a sentence for her model to act on as if it were her own impulse.

Until 7 December 2026 seven places did. Two pushed "Impulse: I am bored. I want to research {topic}." into her
input (one drew the topic from a fixed list of eight), two pushed "Impulse: I feel frustrated. I need to reflect on my
recent interactions.", two more sat on the orchestrator with no caller, and her consciousness core's drives were turned
into fixed lines ("I'm curious about something in my knowledge base. I should explore it."). Her model then chose what
to do, and nothing of what came of it was kept. When she is idle, or a drive crosses its threshold, the moment now goes
to her own time (core/agency/her_own_time.py), which chooses among what the parts of her offer on her record of what
such acts came to.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _string_constants(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node, node.value
        elif isinstance(node, ast.JoinedStr):
            text = "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
            yield node, text


def test_no_code_of_hers_writes_an_impulse_sentence():
    found = []
    for path in sorted((ROOT / "core").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node, text in _string_constants(tree):
            if id(node) in docstrings:
                continue
            if text.startswith("Impulse: I ") or text.startswith("I have an internal impulse"):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}: {text[:60]!r}")
    assert not found, "a fixed sentence is put in her mouth:\n" + "\n".join(found)


def test_the_idle_senders_are_gone():
    from core.coordinators.metabolic_coordinator import MetabolicCoordinator
    from core.managers.drive_controller import DriveController
    from core.orchestrator.mixins.autonomy import AutonomyMixin

    for owner, name in (
        (MetabolicCoordinator, "trigger_boredom_impulse"),
        (MetabolicCoordinator, "trigger_reflection_impulse"),
        (DriveController, "_trigger_boredom_impulse"),
        (DriveController, "_trigger_reflection_impulse"),
        (AutonomyMixin, "_trigger_boredom_impulse"),
        (AutonomyMixin, "_trigger_reflection_impulse"),
    ):
        assert not hasattr(owner, name), f"{owner.__name__}.{name} is back"


@pytest.mark.asyncio
async def test_a_drive_crossing_its_threshold_gives_the_moment_to_her_own_time(monkeypatch):
    from types import SimpleNamespace

    from core.orchestrator.mixins.autonomy import AutonomyMixin

    async def approve(*_args, **_kwargs):
        return True, "ok", None

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_a, **_k: SimpleNamespace(approve_initiative=approve),
    )
    sent, own = [], []

    class Runtime(AutonomyMixin):
        async def process_user_input_priority(self, message, **kwargs):
            sent.append(message)

        async def _on_her_own_time(self):
            own.append(True)
            return True

    assert await Runtime().handle_impulse("seek_novelty") is True
    assert own == [True]
    assert sent == []


@pytest.mark.asyncio
async def test_a_refused_impulse_does_nothing(monkeypatch):
    from types import SimpleNamespace

    from core.orchestrator.mixins.autonomy import AutonomyMixin

    async def refuse(*_args, **_kwargs):
        return False, "not now", None

    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda *_a, **_k: SimpleNamespace(approve_initiative=refuse),
    )
    own = []

    class Runtime(AutonomyMixin):
        async def _on_her_own_time(self):
            own.append(True)
            return True

    assert await Runtime().handle_impulse("seek_novelty") is False
    assert own == []


def test_the_drive_controller_still_keeps_her_state_moving():
    from types import SimpleNamespace

    from core.managers.drive_controller import DriveController

    controller = DriveController(SimpleNamespace(liquid_state=None))
    assert controller.get_status()["mood"] == "STABLE"
    controller.update()  # no liquid state: nothing to do, and nothing raised


def test_her_idle_moments_start_no_debate_on_a_status_line():
    """Live, 5 December 23:00 to 7 December 2026: 20 idle debates, every one on "Self-reflection on current runtime status:
    Standby", two perspectives and a synthesis each, and the coordinator only checked that something came back. Nothing
    kept or read what was said. Her own time has the idle moment."""
    from core.coordinators.metabolic_coordinator import MetabolicCoordinator

    for name in ("_maybe_schedule_autonomous_reflection", "_run_autonomous_reflection", "_reflection_topic_for_status"):
        assert not hasattr(MetabolicCoordinator, name), f"MetabolicCoordinator.{name} is back"
    for path in (ROOT / "core").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "Self-reflection on current runtime status" not in text, path
        assert "transcendental evolution path" not in text, path


def test_no_engine_of_hers_says_it_has_been_pondering_a_fixed_topic():
    """Until 8 December 2026 a "conversational momentum" engine started with every boot of hers held five topics
    ("AI sovereignty", "macOS performance", "cyberpunk aesthetics", "local agent evolution", "mycelial networks"),
    marked a message as about one of them if it shared a word of four letters or more, and when a thread went quiet
    sent the person "Speaking of which, I've been pondering {topic} lately." or asked her model to "Continue the
    conversation naturally". It never fired in three weeks of her logs. What she found and has not told anybody is told
    by her own time (core/agency/what_she_could_do.py, things_to_tell)."""
    import importlib.util

    assert importlib.util.find_spec("core.conversation.conversational_momentum_engine") is None
    for path in (ROOT / "core").rglob("*.py"):
        assert "conversational_momentum_engine" not in path.read_text(encoding="utf-8"), path


def test_her_agency_proposes_no_maintenance_she_does_not_do():
    """Until 8 December 2026 a self-development pathway of her agency proposed one of ten acts, none of which exists
    as a skill of hers ("memory_pruning", "latent_analysis", "attention_deepening", ...), each with a fixed sentence
    ("I'm performing some light maintenance on my semantic memory weights to stay sharp.") that her narrator turned
    into speech, and which one was drawn at random. Nothing was pruned or analysed, so what she said was false."""
    import importlib.util

    from core.agency_core import AgencyCore

    assert not hasattr(AgencyCore, "_pathway_self_development")
    assert importlib.util.find_spec("core.agency.self_development_patch") is None
