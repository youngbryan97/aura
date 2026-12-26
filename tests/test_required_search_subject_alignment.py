"""Retrieved evidence must answer the request that authorized the search."""

from __future__ import annotations

from interface.routes.chat import _filter_required_search_result_by_subject


def _result(*entries: tuple[str, str, str]) -> dict:
    return {
        "ok": True,
        "results": [
            {"title": title, "url": url, "snippet": snippet}
            for title, url, snippet in entries
        ],
    }


def test_unrelated_shipping_result_cannot_become_architecture_evidence():
    result = _filter_required_search_result_by_subject(
        "What is one subtle engineering tradeoff in a hybrid recurrent AI architecture?",
        _result(
            (
                "ONE United States",
                "https://us.one-line.com/",
                "Ocean Network Express provides international container shipping and cargo tracking.",
            )
        ),
    )

    assert result["ok"] is False
    assert result["status"] == "required_search_subject_mismatch"
    assert result["irrelevant_results_removed"] == 1
    assert not result.get("results")


def test_mixed_results_keep_only_subject_aligned_evidence():
    result = _filter_required_search_result_by_subject(
        "Who founded Hugging Face?",
        _result(
            (
                "Hugging Face company history",
                "https://example.org/hugging-face-history",
                "Hugging Face was founded by Clement Delangue, Julien Chaumond, and Thomas Wolf.",
            ),
            (
                "ONE shipping",
                "https://us.one-line.com/",
                "Ocean Network Express provides container shipping and cargo tracking.",
            ),
        ),
    )

    assert result["ok"] is True
    assert len(result["results"]) == 1
    assert result["results"][0]["title"] == "Hugging Face company history"
    assert result["irrelevant_results_removed"] == 1


def test_no_search_result_stays_a_search_failure():
    original = {"ok": False, "error": "network unavailable"}
    assert _filter_required_search_result_by_subject("latest Mistral release", original) is original


def test_filtered_sources_keep_provenance_without_replaying_discarded_material():
    from interface.routes.chat_desktop_evidence import _render_desktop_required_search_evidence

    raw = _result(
        ("Hugging Face company history", "https://example.org/history",
         "Hugging Face was founded by Clement Delangue, Julien Chaumond, and Thomas Wolf."),
        ("ONE shipping", "https://us.one-line.com/", "Ocean Network Express provides cargo tracking."),
    )
    raw["results"][0]["evidence_kind"] = "search_snippet"
    raw.update(message="cargo tracking", citations=[raw["results"][1]],
               summary="Hugging Face was founded to offer cargo tracking.")
    result = _filter_required_search_result_by_subject("Who founded Hugging Face?", raw)
    rendered = _render_desktop_required_search_evidence(query="founders", result=result, contract=None)
    assert "search_snippet" in rendered and "Thomas Wolf" in rendered
    assert "cargo tracking" not in rendered
    assert "citations" not in result and result["count"] == 1


def test_desktop_search_carries_observed_passage_through_subject_filter():
    from interface.routes.chat_desktop_evidence import _pages_from_search

    url = "https://example.org/a/" + "x" * 330
    passage = "Hugging Face was founded by Clement Delangue, Julien Chaumond, and Thomas Wolf."
    result = _result(("Shipping news", url, "Ocean cargo tracking."))
    result["chunks"] = [{"url": url, "title": "Hugging Face company history", "text": passage,
                         "evidence_kind": "article_body", "fetched": True, "fetched_at": 100,
                         "document_sha256": "a" * 64}]
    result["answer"] = "Ocean cargo tracking."
    kept = _filter_required_search_result_by_subject("Who founded Hugging Face?", result)
    page, = _pages_from_search(kept)
    assert page["url"] == url and page["text"] == passage and page["evidence_kind"] == "article_body"
    assert "Ocean cargo" not in str(kept)


def test_several_passages_from_a_single_index_cannot_hide_a_second_document(monkeypatch):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from interface.routes.chat_desktop_evidence import _pages_from_search

    def measure(question, passages):
        assert len(passages) <= 5
        return [SimpleNamespace(relevant="survey" in p, measured=True, score=None, reason="fixture") for p in passages]

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", measure)
    index = {"title": "Publisher", "url": "https://example.org/", "fetched": True, "fetched_at": 7,
             "evidence_kind": "article_body", "publication_collection": True, "document_sha256": "a" * 64}
    article = {**index, "url": "https://example.org/item", "publication_collection": False,
               "text": "A survey of local households.", "document_sha256": "b" * 64}
    rows = [{**index, "text": f"Archive item {i}."} for i in range(5)]
    kept = _filter_required_search_result_by_subject("Which local survey?", {"ok": True, "chunks": [*rows, article]})
    page, = _pages_from_search(kept)
    assert page["url"] == article["url"] and page["text"] == article["text"]
    assert "Archive item" not in str(kept)
