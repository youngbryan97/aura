"""The subjects she is drawn to are the ones she wants, and no need of hers asks for a sentence written for it.

Until 8 December 2026 three lists of subjects were written into her code as her interests. Her prompt named three on
every reply, and her motivation engine drew one at random. Her needs asked for fixed sentences: "Running a self-integrity
scan" was chosen 2,005 times from 6 to 8 December and searched for on the web 26 times. "Find something productive to
work on" was worked for 2,294 calls by 28 November. Her interests are now what she wants (core/conation/what_she_wants.py,
her_interests), and a free moment is her own time's to choose.
"""

from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.conation import what_she_wants

ROOT = Path(__file__).resolve().parents[1]


def _want(thing: str, label: str) -> SimpleNamespace:
    return SimpleNamespace(thing=thing, label=label)


@pytest.fixture
def wanting(monkeypatch):
    """Her wants record as last asked: what ``standing`` gives, most wanted first."""

    def held(*wants):
        record = SimpleNamespace(standing=lambda: list(wants))
        monkeypatch.setattr(what_she_wants, "_RECORD", record)
        return record

    return held


def test_her_interests_are_the_subjects_she_wants_most_wanted_first(wanting):
    wanting(
        _want("topic:tide pools", "tide pools"),
        _want("game:https://example.org/board", "a board"),
        _want("topic:bells", "bells"),
        _want("topic:tide pools", "tide pools"),
        _want("topic:unnamed", ""),
    )

    assert what_she_wants.her_interests() == ["tide pools", "bells"]
    assert what_she_wants.her_interests(1) == ["tide pools"]


def test_before_her_record_is_read_she_has_no_interests_and_reading_does_not_load_it(monkeypatch):
    monkeypatch.setattr(what_she_wants, "_RECORD", None)
    monkeypatch.setattr(what_she_wants, "WhatSheWants", lambda *a, **k: pytest.fail("reading her interests loaded her record"))

    assert what_she_wants.her_interests() == []


def test_every_reader_of_her_interests_reads_the_same_ones(wanting):
    from core.brain.personality_engine import PersonalityEngine
    from core.drive_engine import DriveEngine
    from core.motivation.engine import MotivationEngine
    from core.phases.motivation_update import _what_she_wants_most
    from core.state.aura_state import AuraState

    assert AuraState.default().motivation.latent_interests == []
    wanting(_want("topic:bells", "bells"), _want("topic:moths", "moths"))

    assert MotivationEngine().latent_interests == ["bells", "moths"]
    assert DriveEngine().latent_interests == ["bells", "moths"]
    # The personality engine's context of her interests reads them without being built.
    assert PersonalityEngine.interests.fget(None) == ["bells", "moths"]
    assert _what_she_wants_most() == "bells"


#: Names that hold subjects she is drawn to: "latent_interests", "interests", "general_interests", "hobbies", ...
_HOLDS_HER_SUBJECTS = re.compile(r"(?:^|_)(?:interests|hobbies)$")
#: Where such a name holds something else, and what.
_NOT_SUBJECTS = {
    "core/organism/welfare.py": "her vital interests are what her welfare protects (memory integrity, repair), not "
                                "subjects she is drawn to",
}


def _writes_a_subject(value: ast.AST) -> bool:
    """Whether a string in the value is written in, not passed: `getattr(motivation, "latent_interests", [])` and
    `get_recent_nodes(type="interest")` read her subjects; `["philosophy", "music"]` and `"a, b".split(",")` write some."""
    passed = {id(arg) for call in ast.walk(value) if isinstance(call, ast.Call)
              for arg in [*call.args, *(keyword.value for keyword in call.keywords)]}
    return any(isinstance(inner, ast.Constant) and isinstance(inner.value, str) and id(inner) not in passed
               for inner in ast.walk(value))


def test_no_list_of_subjects_is_written_in_as_her_interests():
    """Until 8 December 2026 seven places held subjects written for her: her state, her motivation and drive engines,
    her personality engine (named in every reply's context), her volition engine (nine, "rating horror movie logic"
    among them), her momentum engine and her hobby engine."""
    written = []
    for path in sorted([*(ROOT / "core").rglob("*.py"), *(ROOT / "skills").rglob("*.py")]):
        where = str(path.relative_to(ROOT))
        if where in _NOT_SUBJECTS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            named = any(_HOLDS_HER_SUBJECTS.search(str(getattr(target, "attr", getattr(target, "id", ""))).lower())
                        for target in targets)
            if named and _writes_a_subject(value):
                written.append(f"{where}:{node.lineno}")
    assert not written, "subjects are written in as hers:\n" + "\n".join(written)


def test_her_motivation_engine_makes_no_intention_of_its_own(monkeypatch):
    from core.motivation import engine as motivation

    for name in ("_assess_needs", "_dispatch_intention", "_trigger_spontaneous_curiosity", "_next_growth_goal", "get_imperative"):
        assert not hasattr(motivation.MotivationEngine, name), f"MotivationEngine.{name} is back"

    engine = motivation.MotivationEngine()
    for budget in engine.budgets.values():
        budget.level = 0.0
    said: list[str] = []
    monkeypatch.setattr("core.thought_stream.get_emitter", lambda: SimpleNamespace(emit=lambda *a, **k: said.append(a)))

    async def one_minute(_seconds):
        engine.running = False

    monkeypatch.setattr(motivation.asyncio, "sleep", one_minute)
    engine.running = True
    asyncio.run(engine._motivation_loop())

    assert said == []


def test_a_social_or_integrity_need_asks_for_no_sentence(monkeypatch):
    from core.phases import motivation_update
    from core.phases.motivation_update import MotivationUpdatePhase
    from core.state.aura_state import AuraState

    monkeypatch.setattr(motivation_update, "_background_curiosity_allowed", lambda: True)
    phase = MotivationUpdatePhase(SimpleNamespace(organs={}))
    for name in ("social", "integrity"):
        state = AuraState.default()
        for other, budget in state.motivation.budgets.items():
            budget["level"] = 5.0 if other == name else 95.0
        assert phase._assess_needs(state) is None, f"a {name} need asked for a sentence"


def test_the_initiatives_she_is_offered_carry_no_imperative_from_her_drives(monkeypatch):
    from core import initiative_synthesis

    assert not hasattr(initiative_synthesis.InitiativeSynthesizer, "_gather_boredom_impulses")
    source = (ROOT / "core" / "initiative_synthesis.py").read_text(encoding="utf-8")
    assert "get_imperative" not in source
