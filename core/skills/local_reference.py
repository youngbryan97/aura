"""Local reference search — the search tool that cannot lose the network.

First-class BaseSkill over the local knowledge corpus
(core/knowledge/local_corpus.py): 6.5M+ offline reference documents behind
FTS5/BM25. Exists so search intent NEVER dead-ends in a local-first
system — web_search can fail (offline, backend down, egress refused);
this lane answers in ~100ms from disk with explicit provenance.

Honesty contract: results carry title/source provenance and the corpus
snapshot is dated — the skill reports "not in the local corpus" rather
than inventing, and never claims freshness it does not have.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, Field

from core.runtime.argument_types import ArgumentRole, InquiryContent, InquiryResultCount
from core.runtime.inquiry_source_contract import InquirySource
from core.runtime.what_is_wanted import Wanted
from core.skills.base_skill import BaseSkill


class LocalReferenceInput(BaseModel):
    wanted: ClassVar[dict[str, Wanted]] = {
        "": Wanted("Someone wants something looked up in their own collection of notes and documents.", ("query",), ("collection", "limit")),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "query": "What is to be looked for?",
        "collection": "Which collection is it looked for in?",
        "limit": "How many results are wanted?",
    }

    query: Annotated[str, InquiryContent("local_corpus", topic_particles=frozenset({("look", "up")}))] = Field(
        ..., min_length=1, max_length=500, description="Question or subject to look up in the local reference corpus.",
        json_schema_extra={"aura_evidence": "local_inquiry"},
    )
    limit: Annotated[int, ArgumentRole("entry"),
                     InquiryResultCount("entry", "on", delivery="return", unit_aliases=frozenset({"result"}),
                                        topic_aliases=frozenset({"about"}), delivery_to_caller="give",
                                        presentation="show")] = Field(
        default=5, ge=1, le=20, description="Maximum number of matching reference entries to return.",
    )
    collection: str = Field(default="", max_length=256, description="An exact named collection in the local corpus.")


class LocalReferenceSearchSkill(BaseSkill):
    """Offline reference lookup over the local knowledge corpus."""
    #: This one answers with `success` rather than `ok`, and a list of hits.
    #: Written out rather than pointed at the shared contract, because
    #: declaring `ok` here would be declaring a field it does not return.
    result_schema = {
        "type": "object",
        "properties": {
            "success": {"type": "boolean"},
            "results": {"type": "array"},
            "summary": {"type": "string"},
            "message": {"type": "string"},
        },
        "required": ["success", "results"],
        "additionalProperties": True,
    }


    name = "local_reference_search"
    description = (
        "Search Aura's LOCAL offline knowledge corpus (a full Wikipedia "
        "snapshot, ~6.5M articles) for factual/background information. "
        "Instant, private, and works with no network. Use for general "
        "knowledge, definitions, science, history, and technical "
        "background. Results are from a dated snapshot — for breaking or "
        "current information use web_search instead."
    )
    input_model: type[BaseModel] | None = LocalReferenceInput
    timeout_seconds: float = 10.0
    metabolic_cost: int = 1  # Light: bounded disk reads, no model, no network
    requires_approval = False
    #: Canonical operations the read interface exposes to source-qualified
    #: clauses. The binder will only recognize these in the observed role.
    inquiry_source_predicate: ClassVar[str] = "say"
    inquiry_object_operation: ClassVar[str] = "search"
    inquiry_source_selection: ClassVar[str] = "check"
    inquiry_locator_predicates: ClassVar[frozenset[str]] = frozenset({"find", "look", inquiry_object_operation})
    inquiry_locator: ClassVar[str] = "in"

    @staticmethod
    def inquiry_sources() -> tuple[InquirySource, ...]:
        """Name the library and its ingested collections from the active store."""
        from core.knowledge.local_corpus import get_local_corpus_store

        populated, collections = get_local_corpus_store().inquiry_catalog()
        library = InquirySource(
            "local_corpus", "Local Reference Library", "local_corpus:documents",
            available=populated, aliases=("Local Reference Corpus", "Saved Library", "Library"),
            access="offline", record_kind="reference", principal_owned=True,
        )
        return (library, *(InquirySource("local_corpus", collection, "local_corpus:collection_metadata",
                                        (("collection", collection),), access=library.access,
                                        principal_owned=library.principal_owned,
                                        parent_label=library.label) for collection in collections))

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        if isinstance(params, dict):
            params = LocalReferenceInput(
                query=str(params.get("query") or params.get("q") or ""),
                limit=int(params.get("limit", 5) or 5),
                collection=str(params.get("collection") or ""),
            )
        return await asyncio.to_thread(self._lookup, params)

    @staticmethod
    def _lookup(params: LocalReferenceInput) -> dict[str, Any]:
        from core.knowledge.local_corpus import get_local_corpus_store

        store = get_local_corpus_store()
        if not store.db_path.exists():
            return {
                "success": False,
                "results": [],
                "message": (
                    "Local knowledge corpus is empty — run "
                    "tools/knowledge_substrate/ingest_wikipedia.py to populate it."
                ),
                "provenance": "local_corpus",
            }

        try:
            hits = store.search(params.query, limit=params.limit, source=params.collection,
                                witness_documents=True, prefer_phrase=True, require_complete=True)
        except (LookupError, TimeoutError) as exc:
            timed_out = isinstance(exc, TimeoutError)
            return {
                "success": False,
                "results": [],
                "message": ("The local library search did not finish in time." if timed_out
                            else "The local library index could not be read."),
                "status": "inquiry_source_timeout" if timed_out else "inquiry_source_unavailable",
                "provenance": "local_corpus",
            }
        if not hits:
            return {
                "success": True,
                "results": [],
                "message": f"No local corpus match for: {params.query!r}",
                "provenance": "local_corpus",
            }
        from core.search.research_pipeline import quoted_for

        return {
            "success": True,
            "results": [hit.source_result() for hit in hits],
            # What the entries say that answers it, as a search of the web gives.
            "summary": quoted_for(params.query, [(f"{hit.source}:{hit.doc_id}", hit.snippet) for hit in hits]),
            "count": len(hits),
            "provenance": "local_corpus",
        }
