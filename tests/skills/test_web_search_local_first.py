"""Web retrieval precedes snapshot fallback and both carry source provenance."""

from __future__ import annotations

import pytest


def test_finding_out_whether_the_library_holds_anything_never_counts_it(monkeypatch, tmp_path) -> None:
    """The 6-second guard in front of a 47-millisecond answer."""
    from core.knowledge import local_corpus
    from core.skills.local_reference import LocalReferenceInput, LocalReferenceSearchSkill
    from core.skills.web_search import EnhancedWebSearchSkill

    store = local_corpus.LocalCorpusStore(tmp_path / "library.db")
    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda: store)
    monkeypatch.setattr(store, "document_count", lambda: pytest.fail("every document was counted to see whether there is one"))
    asked = []
    monkeypatch.setattr(store, "search", lambda query, **kwargs: asked.append(query) or [])
    look_up = LocalReferenceInput(query="who wrote Solaris")

    assert EnhancedWebSearchSkill._local_corpus_fallback("who wrote Solaris", 3) is None
    assert LocalReferenceSearchSkill._lookup(look_up)["success"] is False
    assert asked == []

    monkeypatch.setattr(store, "has_documents", lambda: True)
    store.db_path.touch()
    EnhancedWebSearchSkill._local_corpus_fallback("who wrote Solaris", 3)
    LocalReferenceSearchSkill._lookup(look_up)
    assert asked == ["who wrote Solaris"] * 2


@pytest.mark.asyncio
async def test_a_web_hit_does_not_consult_the_local_snapshot(monkeypatch) -> None:
    from core.skills.web_search import EnhancedWebSearchSkill

    skill = EnhancedWebSearchSkill()

    async def search(query, **kwargs):
        assert query == "who wrote Solaris"
        return {"ok": True, "results": [{"title": "Solaris", "url": "https://example.org/solaris",
                                         "provenance": "live_web"}]}

    async def unexpected_snapshot(*args):
        pytest.fail("Snapshot consulted despite a successful web lookup")

    monkeypatch.setattr(skill.pipeline, "search", search)
    monkeypatch.setattr(skill, "_local_corpus_fallback_async", unexpected_snapshot)
    result = await skill.execute({"query": "who wrote Solaris"}, {})
    assert result["sources"][0]["provenance"] == "live_web"
    assert result["criteria_results"]["sources gathered"] is True


@pytest.mark.asyncio
async def test_explicit_public_source_stays_open_on_a_failed_web_search(monkeypatch) -> None:
    from core.skills.web_search import EnhancedWebSearchSkill

    skill = EnhancedWebSearchSkill()

    async def unavailable(query, **kwargs):
        return {"ok": False, "error": "Search service unavailable"}

    async def unexpected_snapshot(*args):
        pytest.fail("An explicitly scoped web search tried to substitute a local source")

    monkeypatch.setattr(skill.pipeline, "search", unavailable)
    monkeypatch.setattr(skill, "_local_corpus_fallback_async", unexpected_snapshot)
    result = await skill.execute({"query": "who wrote Solaris"}, {"required_inquiry_source": "public_web"})
    assert result["ok"] is False and result["error"] == "Search service unavailable"


@pytest.mark.asyncio
async def test_web_miss_falls_back_to_snapshot_with_a_verified_source_label(monkeypatch) -> None:
    from core.capability_engine import CapabilityEngine
    from core.runtime.skill_contract import apply_action_expectation_payload
    from core.skills.web_search import EnhancedWebSearchSkill

    skill = EnhancedWebSearchSkill()
    called = []

    async def search(query, **kwargs):
        called.append(("web", query))
        return {"ok": False, "error": "No results"}

    def snapshot(query, count):
        called.append(("snapshot", query))
        return {
            "ok": True,
            "provenance": "local_corpus",
            "offline_fallback": True,
            "results": [{"title": "Solaris", "snippet": "A dated reference entry.",
                         "source": "enwiki:Solaris_(novel)", "provenance": "local_corpus"}],
            "summary": "Answered from the local reference snapshot.",
        }

    monkeypatch.setattr(skill.pipeline, "search", search)
    monkeypatch.setattr(EnhancedWebSearchSkill, "_local_corpus_fallback", staticmethod(snapshot))
    params = {"query": "who wrote Solaris"}
    context = {"origin": "research_cycle", "requires_sources": True}
    payload = await skill.execute(params, context)
    expectation = CapabilityEngine.action_expectation_for("web_search", params, context)
    checked = apply_action_expectation_payload("web_search", payload, expectation)

    assert called == [("web", params["query"]), ("snapshot", params["query"])]
    assert checked["status"] == "success_verified" and checked["web_error"] == "No results"
    assert checked["expectation_verdict"]["present_evidence"] == ["sources", "summary"]
    assert checked["sources"] == [{
        "title": "Solaris", "snippet": "A dated reference entry.",
        "source": "enwiki:Solaris_(novel)", "provenance": "local_corpus",
        "evidence_kind": "offline_reference_snapshot", "fetched": False,
    }]


@pytest.mark.asyncio
async def test_raised_forced_refresh_can_use_a_retained_result_before_snapshot(monkeypatch) -> None:
    from core.skills.web_search import EnhancedWebSearchSkill

    skill = EnhancedWebSearchSkill()
    called = []

    async def search(query, *, force_refresh, **kwargs):
        called.append(force_refresh)
        if force_refresh:
            raise OSError("network unavailable")
        return {"ok": True, "cached": True, "retained": True}

    async def unexpected_snapshot(*args):
        pytest.fail("The retained web result should have been returned")

    monkeypatch.setattr(skill.pipeline, "search", search)
    monkeypatch.setattr(skill, "_local_corpus_fallback_async", unexpected_snapshot)
    result = await skill.execute({"query": "who wrote Solaris", "force_refresh": True}, {})
    assert called == [True, False]
    assert result["cached"] is True and result["retained"] is True


@pytest.mark.asyncio
async def test_raised_web_pipeline_fallback_keeps_sources_for_verification(monkeypatch) -> None:
    """A raising network lane cannot bypass result finalization."""
    from core.skills.web_search import EnhancedWebSearchSkill

    skill = EnhancedWebSearchSkill()

    async def _raise(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(skill.pipeline, "search", _raise)
    monkeypatch.setattr(
        EnhancedWebSearchSkill,
        "_local_corpus_fallback",
        lambda q, n: {
            "ok": True,
            "provenance": "local_corpus",
            "offline_fallback": True,
            "results": [
                {
                    "title": "Biocomputing",
                    "snippet": "A dated reference entry.",
                    "source": "enwiki:Biocomputing",
                    "provenance": "local_corpus",
                }
            ],
            "summary": "Answered from the local reference snapshot.",
        },
    )

    result = await skill.execute(
        {"query": "research the history of biocomputing", "deep": False},
        {"origin": "research_cycle"},
    )

    assert result["ok"] is True
    assert result["web_error"] == "network unavailable"
    assert result["sources"][0]["source"] == "enwiki:Biocomputing"
    assert result["sources"][0]["evidence_kind"] == "offline_reference_snapshot"
    assert result["criteria_results"]["sources gathered"] is True
