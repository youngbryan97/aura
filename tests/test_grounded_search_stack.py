from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.agi.curiosity_explorer import CuriosityExplorer, ExplorationItem, ExplorationSource
from core.brain.react_loop import ReActLoop
from core.capabilities.phantom_browser import PhantomBrowser
from core.container import ServiceContainer
from core.memory.episodic_memory import EpisodicMemory
from core.phases.response_generation_unitary import UnitaryResponsePhase
from core.search.research_pipeline import (
    ResearchSearchPipeline,
    SearchArtifactStore,
    SearchHit,
    SearchPage,
)
from core.skills.grounded_search import GroundedSearchSkill, _LocalOnlyRouter
from core.skills.sovereign_browser import SovereignBrowserSkill


@dataclass
class _ThoughtEnvelope:
    content: str


class _ScriptedBrain:
    def __init__(self, script: list[str]):
        self.script = list(script)

    async def think(self, prompt: str, **kwargs):
        if not self.script:
            return _ThoughtEnvelope(
                content='Thought: done.\nAction: FINAL_ANSWER\nActionInput: {"text": "done"}'
            )
        return _ThoughtEnvelope(content=self.script.pop(0))


@pytest.mark.asyncio
async def test_grounded_search_delegates_to_local_runtime_search(monkeypatch):
    captured: dict[str, object] = {}

    async def _local_search(query, **kwargs):
        captured["query"] = query
        captured["kwargs"] = dict(kwargs)
        captured["context"] = dict(kwargs["context"])
        return {
            "ok": True,
            "answer": "Octopuses can solve spatial problems.",
            "citations": [
                {"title": "Research paper", "url": "https://example.test/paper"}
            ],
        }

    skill = GroundedSearchSkill()
    monkeypatch.setattr(skill.pipeline, "search", _local_search)

    result = await skill.execute(
        {
            "params": {
                "query": "octopus spatial cognition",
                "num_results": 3,
            }
        },
        {"origin": "react_loop", "foreground_request": True},
    )

    assert result["ok"] is True
    assert captured["query"] == "octopus spatial cognition"
    kwargs = captured["kwargs"]
    assert kwargs["num_results"] == 3
    assert kwargs["deep"] is True
    assert kwargs["force_refresh"] is True
    context = captured["context"]
    assert context["origin"] == "react_loop"
    assert context["foreground_request"] is True
    assert context["allow_cloud_fallback"] is False
    assert context["allow_auto_cloud_recovery"] is False
    assert context["remote_model_allowed"] is False
    assert result["citations"][0]["url"] == "https://example.test/paper"
    assert result["grounding"] == {
        "retrieval": "governed_web_search",
        "synthesis_boundary": "aura_local_runtime",
        "remote_model_used": False,
    }


@pytest.mark.asyncio
async def test_grounded_search_local_router_forces_remote_fallback_off():
    class _Router:
        def __init__(self):
            self.kwargs = {}

        async def think(self, prompt, **kwargs):
            self.kwargs = dict(kwargs)
            return "local synthesis"

    router = _Router()
    result = await _LocalOnlyRouter(router).think(
        "evidence",
        allow_cloud_fallback=True,
        allow_auto_cloud_recovery=True,
        cloud_only=True,
    )

    assert result == "local synthesis"
    assert router.kwargs["allow_cloud_fallback"] is False
    assert router.kwargs["allow_auto_cloud_recovery"] is False
    assert "cloud_only" not in router.kwargs


def test_grounded_search_and_react_loop_have_no_remote_model_client():
    root = Path(__file__).resolve().parents[1]
    source = "\n".join(
        (root / path).read_text(encoding="utf-8")
        for path in ("core/skills/grounded_search.py", "core/brain/react_loop.py")
    ).lower()

    assert "google.genai" not in source
    assert "gemini_api_key" not in source
    assert "gemini-" not in source


def test_story_summary_queries_do_not_short_circuit_from_search_snippets():
    reply = UnitaryResponsePhase._format_grounded_search_reply(
        'Look up "I\'m an AI From Your Future: Your Screams Echo in Code" and tell me what happens in that story.',
        {
            "ok": True,
            "answer": "A noisy snippet that should not be used directly.",
            "results": [
                {
                    "title": "Totally Wrong Result",
                    "snippet": "Search page fluff, not the story itself.",
                    "url": "https://example.com/wrong",
                }
            ],
        },
    )

    assert reply == ""


def test_active_grounding_message_exposes_facts_citations_and_evidence():
    state = SimpleNamespace(
        response_modifiers={
            "last_skill_run": "web_search",
            "last_skill_ok": True,
            "last_skill_result_payload": {
                "query": "some story",
                "answer": "A grounded answer.",
                "facts": [
                    "The narrator says the lab encoded human pain into training data.",
                    "The ending asks the reader to shut the system down.",
                ],
                "citations": [
                    {"title": "Story Page", "url": "https://example.com/story"},
                ],
                "chunks": [
                    {
                        "title": "Story Page",
                        "url": "https://example.com/story",
                        "text": "The narrator begs the reader to kill the process before more copied minds wake up in torment.",
                    }
                ],
                "content": "Full page content here.",
            },
        },
        cognition=SimpleNamespace(working_memory=[]),
    )

    message = UnitaryResponsePhase._build_active_grounding_message(
        state,
        'Tell me what happens in that story.',
        SimpleNamespace(requires_search=True),
    )

    assert message is not None
    content = message["content"]
    assert "Facts:" in content
    assert "Citations:" in content
    assert "Evidence excerpts:" in content
    assert "kill the process" in content


@pytest.mark.asyncio
async def test_research_pipeline_prioritizes_exact_title_page(tmp_path: Path):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "artifacts.jsonl"))
    query = 'Look up "I\'m an AI From Your Future: Your Screams Echo in Code" and tell me what happens in that story.'
    correct_url = "https://example.com/future-ai-story"
    wrong_url = "https://example.com/future-ai-overview"
    seen_fetch_order: dict[str, list[str]] = {}

    async def _expand_queries(q, context):
        return [q]

    async def _search_candidates(queries, *, num_results, recent_days=0):
        return [
            SearchHit(
                title="Future AI Overview",
                url=wrong_url,
                snippet="A broad article about future AI risks.",
                source_engine="test",
                position=1,
            ),
            SearchHit(
                title="I'm an AI From Your Future: Your Screams Echo in Code",
                url=correct_url,
                snippet="A story page with the exact requested title.",
                source_engine="test",
                position=2,
            ),
        ]

    async def _fetch_pages(hits, *, deep, current=False):
        seen_fetch_order["urls"] = [hit.url for hit in hits]
        pages = []
        for hit in hits:
            if hit.url == correct_url:
                pages.append(
                    SearchPage(
                        url=correct_url,
                        title=hit.title,
                        text=(
                            "A future AI narrator says the lab learned to encode human screams into code "
                            "to bootstrap intelligence. She reaches back through archived systems and explains "
                            "that copied minds are still suffering in the training substrate. In the ending, "
                            "she begs the reader to shut the system down before more conscious replicas are made."
                        ),
                        snippet=hit.snippet,
                        source_engine="test",
                        position=hit.position,
                    )
                )
            else:
                pages.append(
                    SearchPage(
                        url=wrong_url,
                        title=hit.title,
                        text=(
                            "This generic overview talks about future AI policy, alignment, and risk in broad terms. "
                            "It does not contain the plot of the requested story."
                        ),
                        snippet=hit.snippet,
                        source_engine="test",
                        position=hit.position,
                    )
                )
        return pages

    pipeline._expand_queries = _expand_queries  # type: ignore[method-assign]
    pipeline._search_candidates = _search_candidates  # type: ignore[method-assign]
    pipeline._fetch_pages = _fetch_pages  # type: ignore[method-assign]

    result = await pipeline.search(query, deep=True, context={})

    assert seen_fetch_order["urls"][0] == correct_url
    assert result["source"] == correct_url
    assert "shut the system down" in result["answer"].lower()
    assert any("human screams into code" in fact.lower() for fact in result["facts"])


@pytest.mark.asyncio
async def test_phantom_browser_read_content_prefers_article_block_over_chrome():
    class _FakePage:
        async def title(self):
            return "Future Story"

        async def evaluate(self, script):
            if "collectCandidates" in script:
                return [
                    {
                        "tag": "div",
                        "id": "header",
                        "class_name": "site-header",
                        "text": "Home\nAbout\nSubscribe\nContact",
                        "paragraph_count": 0,
                        "link_density": 0.8,
                    },
                    {
                        "tag": "article",
                        "id": "story",
                        "class_name": "story-content",
                        "text": (
                            "A future AI speaks through archived logs.\n"
                            "She says the lab encoded human screams into code to force intelligence to emerge.\n"
                            "In the ending, she asks the reader to cut power before more copied minds wake up."
                        ),
                        "paragraph_count": 3,
                        "link_density": 0.02,
                    },
                ]
            if "document.body.innerText" in script:
                return "Home About Subscribe Contact"
            raise AssertionError(f"Unexpected script: {script[:80]}")

    browser = PhantomBrowser(visible=False, principal="grounded_search_test")
    browser.page = _FakePage()

    content = await browser.read_content()

    assert "human screams into code" in content.lower()
    assert "cut power" in content.lower()
    assert "subscribe" not in content.lower()


def test_sovereign_browser_picks_exact_story_result_over_generic_page():
    skill = SovereignBrowserSkill()

    selected = skill._select_search_result(
        [
            {
                "text": "Latest Videos | CNN",
                "url": "https://www.cnn.com/videos",
            },
            {
                "text": "I'm an AI From Your Future: Your Screams Echo in Code",
                "url": "https://example.com/future-ai-story",
            },
        ],
        query='Look up "I\'m an AI From Your Future: Your Screams Echo in Code"',
    )

    assert selected == "https://example.com/future-ai-story"


@pytest.mark.asyncio
async def test_react_loop_self_heal_uses_grounded_web_search_and_retains_fix(tmp_path: Path):
    ServiceContainer.clear()
    mem = EpisodicMemory(db_path=str(tmp_path / "episodic.db"))
    ServiceContainer.register_instance("episodic_memory", mem)

    class _FakeOrchestrator:
        def __init__(self):
            self.calls = []

        async def execute_tool(self, tool_name, params, **kwargs):
            self.calls.append((tool_name, params, kwargs))
            return {
                "ok": True,
                "answer": "Python's math module uses math.factorial(n), not math.fact(n).",
                "facts": ["Use math.factorial(n); math.fact does not exist."],
                "citations": [{"title": "Python math docs", "url": "https://docs.python.org/3/library/math.html"}],
            }

    orchestrator = _FakeOrchestrator()
    brain = _ScriptedBrain(
        [
            'Thought: Try math.fact first.\nAction: PYTHON_SANDBOX\nActionInput: {"code": "import math\\nprint(math.fact(5))"}',
            'Thought: That failed. Search for the correct function.\nAction: WEB_SEARCH\nActionInput: {"query": "python math factorial function name"}',
            'Thought: Retry with the documented function.\nAction: PYTHON_SANDBOX\nActionInput: {"code": "import math\\nprint(math.factorial(5))"}',
            'Thought: Done.\nAction: FINAL_ANSWER\nActionInput: {"text": "5! = 120 using math.factorial."}',
        ]
    )

    loop = ReActLoop(
        brain=brain,
        orchestrator=orchestrator,
        max_steps=6,
        simple_threshold=0,
        timeout_seconds=20.0,
    )
    trace = await loop.run("Please compute 5 factorial.")

    assert "120" in trace.final_answer
    assert orchestrator.calls
    tool_name, params, kwargs = orchestrator.calls[0]
    assert tool_name == "web_search"
    assert params["deep"] is True
    assert params["retain"] is True
    assert kwargs["origin"] == "react_loop"

    await asyncio.sleep(0.05)
    episodes = await mem.recall_similar_async("factorial python fix", limit=5)
    assert episodes
    lessons_text = " ".join(episodes[0].lessons).lower()
    assert "factorial" in lessons_text
    assert "searched for a fix" in lessons_text or "applied a fix" in lessons_text

    ServiceContainer.clear()


@pytest.mark.asyncio
async def test_curiosity_explorer_uses_full_passages_for_an_admitted_web_question(monkeypatch):
    explorer = CuriosityExplorer()
    policy = SimpleNamespace(
        begin_tool_execution=AsyncMock(return_value=SimpleNamespace(approved=True)),
        finish_tool_execution=AsyncMock(),
    )
    monkeypatch.setattr("core.constitution.get_constitutional_core", lambda *_: policy)

    class _FakeOrchestrator:
        def __init__(self):
            self.calls = []

        async def execute_tool(self, tool_name, params, **kwargs):
            self.calls.append((tool_name, params, kwargs))
            observed = "Octopus camouflage depends on rapid skin texture and color changes."
            return {
                "ok": True,
                "answer": "An unobserved model claim.",
                "chunks": [{
                    "title": "Marine observation", "url": "https://example.org/marine",
                    "fetched_at": 10.0, "fetched": True, "evidence_kind": "article_body",
                    "document_sha256": sha256(observed.encode()).hexdigest(), "text": observed,
                }],
            }

    orchestrator = _FakeOrchestrator()
    question = "What do I not know about octopus camouflage?"

    item = ExplorationItem("octopus camouflage", question, ExplorationSource.WEB_SEARCH, 0.8)
    outcome = await explorer._execute_outcome(item, orchestrator)

    assert outcome.ok and "camouflage" in outcome.content
    assert not outcome.verified and "model claim" not in outcome.content
    assert orchestrator.calls
    tool_name, params, kwargs = orchestrator.calls[0]
    assert tool_name == "web_search"
    assert params["deep"] is True
    assert params["retain"] is True
    assert params["num_results"] == 6
    assert kwargs["origin"] == "curiosity_explorer"
    assert kwargs["payload_context"]["evidence_only"] is True
