"""What a person tells her is read by her readers and kept as their word; her model extracts nothing from the exchange,
and her own reply is not read (core/cognition/what_a_person_tells.py, core/learning/continuous_learning.py).

Until 6 December 2026 her model was asked to "extract factual knowledge" from each exchange, her reply included, and
every fact it wrote was kept as a fact.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.cognition.what_a_person_tells import CLAIM, LIKES, SELF, Telling

pytestmark = pytest.mark.unit


class _Knowledge:
    def __init__(self) -> None:
        self.kept: list[dict] = []

    def add_knowledge(self, **written):
        self.kept.append(written)
        return "id"


def _engine(monkeypatch, tellings):
    from core.learning.continuous_learning import ContinuousLearningEngine

    async def no_model(*_a, **_k):
        raise AssertionError("her model was asked to extract facts")

    engine = ContinuousLearningEngine.__new__(ContinuousLearningEngine)
    engine.knowledge = _Knowledge()
    engine.logger = SimpleNamespace(debug=lambda *a, **k: None)
    engine.orchestrator = SimpleNamespace(cognitive_engine=SimpleNamespace(generate=no_model, think_structured=no_model))
    read: list[tuple[str, str]] = []

    def reader(turn, *, by):
        read.append((turn, by))
        return tellings

    monkeypatch.setattr("core.cognition.what_a_person_tells.what_a_person_tells", reader)
    return engine, read


def test_what_the_person_told_is_kept_as_theirs_and_her_reply_is_not_read(monkeypatch):
    tellings = [Telling("I'm a carpenter.", "Sam", SELF, (("a carpenter", "the words to be"),)),
                Telling("I love sailing.", "Sam", LIKES, (("sailing", "the words to love"),)),
                Telling("The ferry leaves at nine.", "Sam", CLAIM, (("The ferry", "the one who leaves"),))]
    engine, read = _engine(monkeypatch, tellings)
    asyncio.run(engine._extract_knowledge_async("I'm a carpenter. I love sailing. The ferry leaves at nine.",
                                                "Your reply, which is not read.", "Sam"))
    assert read == [("I'm a carpenter. I love sailing. The ferry leaves at nine.", "Sam")]
    contents = [k["content"] for k in engine.knowledge.kept]
    assert contents == ["Sam said: I'm a carpenter.", "Sam said: I love sailing.", "Sam said: The ferry leaves at nine."]
    assert [k["type"] for k in engine.knowledge.kept] == ["user_message", "preference", "user_message"]
    assert engine.knowledge.kept[2]["metadata"]["claim_status"] == "unverified"
    assert "claim_status" not in engine.knowledge.kept[0]["metadata"]


@pytest.mark.model
def test_her_readers_say_what_a_turn_tells_and_set_aside_what_asks_her():
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.cognition.what_a_person_tells import what_a_person_tells
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_english_grammar()
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    told = what_a_person_tells("I'm a carpenter from Leeds. I love sailing. Is it going to rain? Open the calendar, "
                               "please.", by="Sam")
    assert [(t.kind, t.said) for t in told] == [(SELF, "I'm a carpenter from Leeds."), (LIKES, "I love sailing.")]
    assert ("sailing", "the words to love") in told[1].about
