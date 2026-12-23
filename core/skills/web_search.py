"""Enhanced web search and research skill for Aura."""


import asyncio
import logging
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, Field

from core.runtime.argument_types import (
    InquiryContent,
    InquiryModifier,
    InquiryResultCondition,
    InquiryResultCount,
)
from core.runtime.errors import record_degradation
from core.runtime.inquiry_source_contract import InquirySource
from core.runtime.what_is_wanted import Wanted
from core.search import ResearchSearchPipeline
from core.search.how_near import what_is_about
from core.search.research_pipeline import query_requires_source_reading
from core.security.search_query_privacy import LOCAL_ADDRESS_ERROR, has_private_search_address
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger("Skills.WebSearch")


class WebSearchInput(BaseModel):
    wanted: ClassVar[dict[str, Wanted]] = {
        "": Wanted("Someone wants something looked up on the web.", ("query",), ("num_results", "require_uncached", "retain", "deep")),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "query": "What is to be looked up?",
        "num_results": "How many results are wanted?",
    }
    one_of: ClassVar[dict[str, dict[bool, str]]] = {
        "require_uncached": {True: "Someone wants it looked up afresh, and not from what was kept."},
        "retain": {True: "Someone wants what is found to be remembered."},
        "deep": {True: "Someone wants the pages that are found opened and read."},
    }

    query: Annotated[str, InquiryContent(qualified_source_identity="public_web",
                                         topic_particles=frozenset({("look", "up")}))] = Field(
        ..., description="The search query to look up on the web.",
    )
    deep: Annotated[bool, InquiryModifier("deep")] = Field(
        False, description="If True, open up to the requested number of result pages.",
    )
    num_results: Annotated[int, InquiryResultCount(
        "article", "on", delivery="return", unit_aliases=frozenset({"result"}),
        topic_aliases=frozenset({"for", "about"}), delivery_to_caller="give", presentation="show",
        addressed_delivery_aliases=frozenset({"tell"}), provides_source_link=True,
    )] = Field(
        5, ge=1, le=20, description="Number of search hits to return.",
    )
    retain: bool | None = Field(
        None,
        description="Whether Aura should retain what she learned from this search.",
    )
    force_refresh: bool = Field(False, description="Try a live search before reusing retained results.")
    require_uncached: Annotated[bool, InquiryResultCondition("fresh"), InquiryResultCondition("cache", negated=True)] = Field(
        False, description="Require a new web retrieval. Reject previously retained results.",
    )


class EnhancedWebSearchSkill(BaseSkill):
    """Hybrid live web search with retrieval, synthesis, and retention."""
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT


    name = "web_search"
    #: What is looked for: what a search is about, and never what searching does (core/skills/base_skill.py).
    own_words = frozenset({"query"})
    description = (
        "Search the internet for current information, research a topic across multiple pages, "
        "synthesize an evidence-grounded answer, and retain what was learned when appropriate."
    )
    input_model = WebSearchInput
    inquiry_registration: ClassVar[str] = name
    default_inquiry_source: ClassVar[str] = "public_web"
    inquiry_locator: ClassVar[str] = "on"
    inquiry_object_operation: ClassVar[str] = "search"
    inquiry_operation_carriers: ClassVar[frozenset[str]] = frozenset({"do", "run", "perform"})
    inquiry_source_selection: ClassVar[str] = "use"
    inquiry_locator_predicates: ClassVar[frozenset[str]] = frozenset({"search", "find", "look"})
    # Page reads use the caller's count and share the search owner's work bounds.
    timeout_seconds = 180.0
    metabolic_cost = 2

    def __init__(self):
        super().__init__()
        self.pipeline = ResearchSearchPipeline()
        self.browser = _DormantBrowser()

    @staticmethod
    def inquiry_sources() -> tuple[InquirySource, ...]:
        return (InquirySource("public_web", "internet", "web_search:public_source", aliases=("web", "Public Web"),
                              adverbial_labels=("online",)),)

    @staticmethod
    def _finalize_result(query: str, result: dict[str, Any]) -> dict[str, Any]:
        """Return one evidence contract for every successful search lane.

        Live search, retained artifacts, snippet-only retrieval, and the local
        reference corpus all produce useful but materially different evidence.
        Capability verification consumes ``sources``; no branch may therefore
        return before its native evidence has been projected onto that field.
        The projection preserves provenance rather than upgrading an offline
        snapshot or search snippet into a page that was fetched and read.
        """
        finalized = dict(result or {})
        finalized.setdefault("query", query)
        finalized.setdefault(
            "summary",
            finalized.get("answer") or finalized.get("message") or "",
        )
        if not finalized.get("ok"):
            return finalized

        provenance = str(finalized.get("provenance") or "").strip()
        native_sources = (
            finalized.get("sources")
            or finalized.get("citations")
            or finalized.get("chunks")
            or finalized.get("results")
            or []
        )
        if isinstance(native_sources, dict):
            native_sources = [native_sources]
        elif not isinstance(native_sources, (list, tuple)):
            native_sources = []

        sources: list[dict[str, Any]] = []
        for item in native_sources:
            if not isinstance(item, dict):
                continue
            source = dict(item)
            if provenance == "local_corpus" or source.get("provenance") == "local_corpus":
                source["provenance"] = "local_corpus"
                source.setdefault("evidence_kind", "offline_reference_snapshot")
                source.setdefault("fetched", False)
            sources.append(source)

        source_ref = str(finalized.get("source") or "").strip()
        if not sources and source_ref:
            if source_ref.startswith(("http://", "https://")):
                sources.append({"url": source_ref, "provenance": provenance or "live_web"})
            else:
                sources.append({"source": source_ref, "provenance": provenance or "declared"})

        finalized["sources"] = sources
        finalized.setdefault("count", len(sources))
        if sources:
            criteria_results = finalized.get("criteria_results")
            if not isinstance(criteria_results, dict):
                criteria_results = {}
            criteria_results["sources gathered"] = True
            finalized["criteria_results"] = criteria_results
        return finalized

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        _ctx = dict(context or {})
        if isinstance(params, dict):
            query = params.get("query") or params.get("q", "")
            deep = bool(params.get("deep", False))
            num_results = int(params.get("num_results", 5))
            retain = params.get("retain")
            force_refresh = bool(params.get("force_refresh", False))
            require_uncached = bool(params.get("require_uncached", False))
        elif isinstance(params, WebSearchInput):
            query = params.query
            deep = params.deep
            num_results = params.num_results
            retain = params.retain
            force_refresh = params.force_refresh
            require_uncached = params.require_uncached
        else:
            query = str(params)
            deep = False
            num_results = 5
            retain = None
            force_refresh = False
            require_uncached = False

        query = str(query or "").strip()
        if not query:
            return {"ok": False, "error": "No search query provided."}
        if has_private_search_address(query):
            return {"ok": False, "error": LOCAL_ADDRESS_ERROR}

        discovery_only = _ctx.get("source_candidates_only") is True
        source_reading = not discovery_only and query_requires_source_reading(query)
        effective_deep = not discovery_only and (deep or source_reading or _ctx.get("read_result_pages") is True)

        logger.info(
            "WebSearch: '%s' (deep=%s, effective_deep=%s, retain=%s, force_refresh=%s)",
            query[:80],
            deep,
            effective_deep,
            retain,
            force_refresh,
        )
        
        # This search is a network action, wrapped in
        # a welfare transaction (begin → execute → complete with outcome) so
        # the consequence bus sees real egress effects, not a decorative
        # import (the previous unused ActionExecutor import was exactly that
        # and rightly died to lint).
        from core.being.welfare_transaction import WelfareTransaction

        _tx = WelfareTransaction.begin(
            domain="network_research",
            action=f"web_search:{query[:80]}",
        )
        result: dict[str, Any] = {}
        failure: Exception | None = None
        attempts = (require_uncached,)
        if not require_uncached and force_refresh and not discovery_only:
            attempts = (True, False)
        for refresh in attempts:
            try:
                if discovery_only:
                    result = await self.pipeline.discover_sources(
                        query, num_results=num_results, recent_days=max(0, int(_ctx.get("recent_days") or 0)),
                        force_refresh=refresh,
                    )
                else:
                    result = await self.pipeline.search(
                        query,
                        num_results=num_results,
                        deep=effective_deep,
                        retain=retain,
                        context=context or {},
                        force_refresh=refresh,
                    )
                if require_uncached and (result.get("cached") or result.get("offline_fallback")):
                    result = {"ok": False, "error": "The source returned previously retained results."}
                failure = None
            except asyncio.CancelledError:
                _tx.complete(outcome="failure", error="web search cancelled")
                raise
            except (RuntimeError, OSError, ValueError, TypeError, AttributeError, ImportError) as exc:
                record_degradation(
                    "web_search", exc, severity="warning",
                    action="continued after a failed web retrieval attempt",
                )
                result, failure = {"ok": False, "error": str(exc)[:200]}, exc
            if result.get("ok"):
                break
        error = "" if result.get("ok") else str(result.get("error") or result.get("message") or "web search failed")[:200]
        _tx.complete(outcome="failure" if error else "success", error=error)
        if error:
            offline = (None if require_uncached or _ctx.get("required_inquiry_source") == "public_web"
                       else await self._local_corpus_fallback_async(query, num_results))
            if offline is not None:
                result = {**offline, "web_error": error}
            elif failure is not None:
                raise failure
        result = self._finalize_result(query, result)
        if discovery_only:
            return result
        try:
            from core.advanced_cognition import ExternalEvidenceDeliberator

            artifacts = result.get("chunks") or result.get("results") or []
            if artifacts:
                result["deliberation_receipts"] = ExternalEvidenceDeliberator.deliberate_many(
                    artifacts,
                    source_type="web_search",
                    goal=query,
                )
            elif result.get("summary"):
                result["deliberation_receipts"] = [
                    ExternalEvidenceDeliberator()
                    .deliberate(
                        source_type="web_search",
                        source_ref=result.get("source") or query,
                        content=str(result.get("summary") or ""),
                        goal=query,
                        metadata=result,
                    )
                    .to_dict()
                ]
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("web_search", exc, severity="warning", action="continued without evidence deliberation receipts")
        return result

    @staticmethod
    def _local_corpus_fallback(query: str, num_results: int) -> dict[str, Any] | None:
        """Degrade to the local knowledge corpus when the web is unreachable.

        Returns None when the corpus is absent/empty or has no match, so the
        caller keeps the original web failure result.
        """
        try:
            from core.knowledge.local_corpus import get_local_corpus_store

            store = get_local_corpus_store()
            # has_documents(), not document_count(): the guard only asks
            # "is there anything here". document_count() is SELECT COUNT(*)
            # over 7.19M rows in a 37GB table — measured at ~6s on this host,
            # which was the entire cost of a corpus consult that then took
            # 29-77ms to actually answer. The O(1) helper already existed and
            # says so in its own docstring; this path had never been switched.
            if not store.has_documents():
                return None
            hits = store.search(query, limit=max(1, min(int(num_results), 10)), witness_documents=True)
            hits = [hits[place] for place in what_is_about(query, [f"{hit.title}. {hit.snippet}" for hit in hits])]
            if not hits:
                return None
            logger.info(
                "WebSearch degraded to local corpus for '%s' (%d offline hits)",
                query[:80],
                len(hits),
            )
            return {
                "ok": True,
                "provenance": "local_corpus",
                "offline_fallback": True,
                "results": [hit.source_result() for hit in hits],
                "answer": f"{hits[0].title}: {hits[0].snippet}",
                "summary": (
                    "The web gave no answer; this is from the local "
                    f"offline reference corpus ({len(hits)} matches, dated snapshot)."
                ),
            }
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError) as exc:
            record_degradation(
                "web_search",
                exc,
                severity="debug",
                action="local corpus fallback unavailable",
            )
            return None

    @classmethod
    async def _local_corpus_fallback_async(
        cls, query: str, num_results: int
    ) -> dict[str, Any] | None:
        """Retrieve snapshot evidence off the event loop."""
        return await asyncio.to_thread(
            cls._local_corpus_fallback,
            query,
            num_results,
        )

    async def on_stop_async(self):
        """Lifecycle hook retained for skill manager shutdown symmetry."""
        return None


class _DormantBrowser:
    """Dormant browser adapter used until a governed browser session is opened."""

    is_active = False

    async def ensure_ready(self):
        return None

    async def browse(self, url: str):
        return False

    async def click(self, text_match: str = "", selector: str = "") -> bool:
        return False

    async def close(self):
        return None
