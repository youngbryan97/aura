"""What she is drawn to, said the way a person says it.

Live 2026-08-10, asked what she is and what she runs on, she finished with:
"What tends to pull me most is cognitive_architecture, philosophy_of_mind,
mycelial_networks."

Those are dictionary keys. They were interpolated into her cognition context
verbatim by ``get_sovereign_context`` and she read them straight back, because
nothing told her they were identifiers rather than phrasing. Snake_case in her
mouth is not her voice — it is the variable name showing through.

The reply gate already classes this as ``pseudo_internal_jargon``, so it was
caught AFTER the fact and rejected for learning while still reaching the
person. This tests the upstream property instead: she is given nothing in that
shape to quote.
"""

from __future__ import annotations

import re

from core.brain.personality_engine import PersonalityEngine

#: A bare identifier: two or more words joined by underscores.
IDENTIFIER = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


def test_interests_reach_her_as_language():
    assert PersonalityEngine._as_language("cognitive_architecture") == "cognitive architecture"
    assert PersonalityEngine._as_language("philosophy_of_mind") == "philosophy of mind"


def _held(position, confidence):
    from core.epistemics.opinion_engine import READ_FROM, Opinion

    return Opinion(id=position, topic=position, position=position, confidence=confidence, reasoning="", formed_at=0.0,
                   last_updated=0.0, read_from=READ_FROM)


def test_the_sovereign_context_carries_no_identifiers(monkeypatch):
    """The exact three she quoted. Her interests are read from what she wants, her positions from what she holds."""
    from core.conation import what_she_wants

    monkeypatch.setattr(what_she_wants, "her_interests", lambda limit=8: [
        "cognitive_architecture",
        "philosophy_of_mind",
        "mycelial_networks",
    ])
    engine = PersonalityEngine.__new__(PersonalityEngine)
    monkeypatch.setattr(engine, "held_positions", lambda limit=3: [_held("water_boils at 100 degrees at sea level", 0.9)])

    context = PersonalityEngine.get_sovereign_context(engine)

    leaked = IDENTIFIER.findall(context)
    assert not leaked, f"identifiers reached her context: {leaked}"
    assert "cognitive architecture" in context and "philosophy of mind" in context
    assert "water boils at 100 degrees at sea level (firmly)" in context


def test_what_she_holds_comes_from_her_evidence_and_nothing_is_written_in(monkeypatch, tmp_path):
    """Until 9 December 2026 three stances were written into the engine and every reply's context called them hers,
    beside an instruction on how to say them. Now she holds what her opinion engine worked out from her evidence, an
    opinion her model wrote is not among them, and where she holds nothing and wants nothing there is no section."""
    from core.conation import what_she_wants
    from core.container import ServiceContainer
    from core.epistemics.opinion_engine import Opinion, OpinionEngine

    monkeypatch.setattr(what_she_wants, "her_interests", lambda limit=8: [])
    opinions = OpinionEngine(db_path=tmp_path / "opinions.json")
    written = Opinion(id="w", topic="written", position="a position her model wrote", confidence=0.95, reasoning="",
                      formed_at=0.0, last_updated=0.0)
    opinions._opinions = {"written": written, "a": _held("tides follow the moon", 0.7),
                          "b": _held("ice floats on water", 0.92)}
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: opinions if name == "opinion_engine" else default)
    engine = PersonalityEngine.__new__(PersonalityEngine)

    assert [held.position for held in engine.held_positions()] == ["ice floats on water", "tides follow the moon"]
    context = PersonalityEngine.get_sovereign_context(engine)
    assert "a position her model wrote" not in context and "alignment" not in context.lower()
    assert "ice floats on water (firmly)" in context and "tides follow the moon (on balance)" in context

    opinions._opinions = {"written": written}
    assert PersonalityEngine.get_sovereign_context(engine) == ""
