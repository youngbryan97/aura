"""Her curiosity searched the web for her own records, and the same ones at every start.

Measured on 15 and 16 December 2026: her curiosity sent 190 web searches in three
days. Among them were "bryan said: I'm super impressed :)" and "[User Preference]
strained", which are what a person told her of himself, and "Why is my
affect_valence hard to predict?", which is a question about her. The same eight
records came back at each of five starts in one evening, because the sparse query
returns the least-linked records and nothing joined what she found to what it was
about. These hold the three repairs: a person's own telling is no knowledge gap, a
finding is joined to its record, and a surprise about herself is not a web search.

On 17 December 2026, 1,773 of the 1,806 records it could take for gaps were findings
of her own looking, or what her model wrote of an exchange before those writers were
removed on 6 December. Neither is a gap now.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


@pytest.fixture
def graph(tmp_path, monkeypatch):
    from core.memory.knowledge_graph import PersistentKnowledgeGraph

    kg = PersistentKnowledgeGraph(str(tmp_path / "graph.db"))
    monkeypatch.setattr(kg, "_approve_memory_write", lambda *a, **k: (True, None) if k.get("return_decision") else True)
    return kg


def _sparse(kg, limit=10):
    return {node["content"] for node in kg.get_sparse_nodes(limit=limit, with_ids=True)}


def test_what_a_person_told_her_of_himself_is_no_knowledge_gap(graph):
    graph.add_knowledge("bryan said: I like long walks", type="preference", source="conversation")
    graph.add_knowledge("bryan said: the build is green", type="user_message", source="conversation")
    graph.add_knowledge("User asked about: Well hey there", type="observation", source="conversation")
    graph.add_knowledge("Tidal bores form where a rising tide meets a narrowing river", type="fact")

    assert graph.get_sparse_nodes(limit=10) == ["Tidal bores form where a rising tide meets a narrowing river"]
    assert _sparse(graph) == {"Tidal bores form where a rising tide meets a narrowing river"}


def test_what_she_found_is_joined_to_the_record_it_was_about(graph, monkeypatch):
    from core.autonomy import topic_selection
    from core.container import ServiceContainer
    from core.curiosity_engine import CuriosityEngine

    # More records with no link than one look at the sparse ones takes, as in
    # hers, where 1,182 of her 1,183 facts have none.
    for subject in ("consciousness", "tidal bores", "salt marshes", "lichen", "sundials",
                    "tide tables", "estuaries", "moraines", "drumlins", "eskers"):
        graph.add_knowledge(subject, type="concept", source="graph_contraction")
    monkeypatch.setattr(ServiceContainer, "get", classmethod(
        lambda cls, name, default=None, **kw: graph if name == "knowledge_graph" else default))

    async def search(*_args, **_kwargs):
        return {"ok": True, "answer": "A tidal bore is a wave that travels up a river against its current."}

    orchestrator = SimpleNamespace(is_busy=False, execute_tool=search, knowledge_graph=graph)
    engine = CuriosityEngine(orchestrator=orchestrator)
    topic = engine._get_next()
    assert topic is not None and topic.about, "a topic drawn from her record names the record"
    asyncio.run(engine._explore(topic))

    # A new start knows nothing of what this one explored; her graph does.
    later = topic_selection.collect_autonomous_topics(orchestrator, None)
    gaps = [item.text for item in later if item.source == "knowledge_gap"]
    assert topic.topic not in gaps
    assert gaps, "the record not yet looked into is still offered"


def test_a_surprise_about_herself_is_not_a_web_search():
    from core.consciousness.heartbeat import CognitiveHeartbeat

    assert not hasattr(CognitiveHeartbeat, "_seed_curiosity_from_surprise")


def test_what_her_own_looking_found_is_no_knowledge_gap(graph):
    graph.add_knowledge("Curiosity exploration: tidal bores - a wave up a river", type="curiosity_finding",
                        source="curiosity_engine")
    graph.add_knowledge("Salt marshes trap sediment", type="unverified_research_finding",
                        source="autonomous_research_unverified:curiosity")
    graph.add_knowledge("Lichen is two organisms", type="research_finding", source="autonomous_research:curiosity")
    graph.add_knowledge("moraines", type="concept", source="graph_contraction")

    assert graph.get_sparse_nodes(limit=10) == ["moraines"]


def test_what_her_model_wrote_of_an_exchange_is_no_knowledge_gap(graph):
    graph.add_knowledge("Aura is idle.", type="fact", source="conversation_extraction")
    graph.add_knowledge("Eskers are ridges left by glaciers", type="fact", source="conversation_extraction_grounded")
    graph.add_knowledge("drumlins", type="concept", source="graph_contraction")

    assert graph.get_sparse_nodes(limit=10) == ["drumlins"]


def test_each_kind_her_looking_writes_is_known_as_found():
    """A writer of findings that took a new kind would make each of its answers a gap again."""
    import ast
    from pathlib import Path

    from core.memory.knowledge_graph import PersistentKnowledgeGraph

    root = Path(__file__).resolve().parents[1]
    written = set()
    for path in ("core/curiosity_engine.py", "core/autonomy/research_cycle.py"):
        for node in ast.walk(ast.parse((root / path).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_knowledge":
                written |= {kw.value.value for kw in node.keywords
                            if kw.arg == "type" and isinstance(kw.value, ast.Constant)}
    assert written and written <= set(PersistentKnowledgeGraph.FOUND_BY_LOOKING), written
