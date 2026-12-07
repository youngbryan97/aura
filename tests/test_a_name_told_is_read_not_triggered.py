"""A name a person tells her is theirs is read by her encoder and the grammar, and her model extracts nothing from the
exchange (core/coordinators/knowledge_extractor.py, core/cognition/what_a_person_tells.py the_name_they_tell).

Trigger words read the word after "i'm " as a name until 6 December 2026: "I'm tired" remembered a person called
"tired".
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.coordinators.knowledge_extractor import KnowledgeExtractor

pytestmark = pytest.mark.unit


class _Graph:
    def __init__(self) -> None:
        self.people: list[str] = []
        self.kept: list[dict] = []

    def remember_person(self, name, info):
        self.people.append(name)

    def add_knowledge(self, **written):
        self.kept.append(written)

    def ask_question(self, *_a, **_k):
        return None


def _extractor(graph):
    async def no_model(*_a, **_k):
        raise AssertionError("her model was asked to extract knowledge")

    extractor = KnowledgeExtractor(SimpleNamespace(cognitive_engine=SimpleNamespace(think=no_model)))
    extractor._ensure_knowledge_graph = lambda: graph  # type: ignore[method-assign]
    return extractor


def test_her_model_is_not_asked_and_a_name_comes_from_her_reader(monkeypatch):
    graph = _Graph()
    monkeypatch.setattr("core.cognition.what_a_person_tells.the_name_they_tell",
                        lambda said: "Priya" if "Priya" in said else "")
    asyncio.run(_extractor(graph).learn_from_exchange("Hello there, my name is Priya.", "Lovely to meet you, Priya."))
    assert graph.people == ["Priya"]
    asyncio.run(_extractor(graph).learn_from_exchange("I'm tired after such a long day.", "Rest well tonight."))
    assert graph.people == ["Priya"]


@pytest.mark.model
def test_her_readers_tell_a_name_from_what_is_only_said_of_the_speaker():
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.cognition.what_a_person_tells import the_name_they_tell
    from core.language.english_grammar import prewarm_english_grammar

    try:
        prewarm_english_grammar()
        prewarm_evidence_relevance()
    except RuntimeError as exc:
        pytest.skip(f"her encoder is not available here: {exc}")
    assert the_name_they_tell("Folks call me Teddy.") == "Teddy"
    assert the_name_they_tell("I'm exhausted.") == ""
    assert the_name_they_tell("I'm at Gina's place.") == ""
