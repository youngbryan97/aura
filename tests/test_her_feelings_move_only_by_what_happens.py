"""Her feelings move by what happens to her, and by nothing drawn at random.

Until 7 December 2026 her personality engine added a Gaussian draw to every emotion on each update, and the
strongest emotion above 60 is the mood her context is given ("## LIVE TONE / Mood: ..."). With nothing happening,
600 updates 30 seconds apart changed that mood 157 to 187 times over five seeds. Her affect phase added a draw of its
own to every emotion as it decayed. The engine also chose canned reflections at random, put them in a monologue her
identity directive presented as her own, and moved her traits by the words in it.
"""
from __future__ import annotations

import ast
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.brain import personality_engine as personality
from core.phases.affect_update import AffectUpdatePhase
from core.state.aura_state import AffectVector

ROOT = Path(__file__).resolve().parents[1]


def _quiet_moods(engine, updates: int, monkeypatch) -> list[str]:
    clock = SimpleNamespace(now=personality.time.time())
    monkeypatch.setattr(personality.time, "time", lambda: clock.now)
    moods = []
    for _ in range(updates):
        clock.now += 30.0
        engine.update()
        moods.append(engine.current_mood)
    return moods


def test_with_nothing_happening_her_mood_does_not_change(monkeypatch):
    random.seed(0)
    engine = personality.PersonalityEngine()

    moods = _quiet_moods(engine, 600, monkeypatch)

    assert len(set(moods)) == 1


def test_her_mood_is_told_when_it_changes_and_not_otherwise(monkeypatch):
    engine = personality.PersonalityEngine()
    told = []
    monkeypatch.setattr(engine, "_emit_mood_update", lambda: told.append(engine.current_mood))
    _quiet_moods(engine, 1, monkeypatch)
    told.clear()
    _quiet_moods(engine, 50, monkeypatch)
    assert told == []

    strongest = max(engine.emotions.values(), key=lambda emotion: emotion.base_level)
    other = next(name for name in engine.emotions if name != engine.current_mood and name != strongest.name)
    engine.emotions[other].intensity = 99.0
    engine.update()

    assert told == [other]


def test_a_feeling_returns_to_rest_the_same_way_every_time():
    def settle() -> dict[str, float]:
        affect = AffectVector()
        affect.emotions["joy"] = 0.9
        phase = object.__new__(AffectUpdatePhase)
        for _ in range(40):
            AffectUpdatePhase._apply_decay(phase, affect)
        return dict(affect.emotions)

    random.seed(1)
    first = settle()
    random.seed(2)
    assert settle() == first


@pytest.mark.parametrize("relative", ["core/brain/personality_engine.py", "core/phases/affect_update.py"])
def test_nothing_in_how_she_feels_is_drawn_at_random(relative):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert "random" not in imported


def test_no_canned_reflection_is_given_to_her_as_her_own():
    engine = personality.PersonalityEngine()
    assert not hasattr(engine, "internal_monologue")
    assert not hasattr(engine, "spontaneous_actions")
    assert "INTERNAL MONOLOGUE" not in (ROOT / "core/identity/__init__.py").read_text(encoding="utf-8")
