
"""core/memory/rag_bridge.py

The Invisible RAG Bridge. Runs parallel to the main cognitive pipeline
to fetch semantic context from the BlackHoleVault/MemoryFacade before inference.

Every retrieval is recorded in recall telemetry (hit rate, candidate and
kept counts, latency) so memory quality is a measured quantity, not a
vibe — this is what makes "memory expands effective model capacity" a
checkable claim.
"""
import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from core.container import ServiceContainer
from core.memory.recall_telemetry import get_recall_telemetry
from core.memory.temporal_rag import TimeWeightedRetriever
from core.runtime.errors import record_degradation
from core.runtime.service_access import resolve_orchestrator

logger = logging.getLogger("Aura.RAGBridge")

temporal_retriever = TimeWeightedRetriever(decay_rate=0.012)
_FORMATTED_MEMORIES = 4


@dataclass(frozen=True, slots=True)
class RecallCandidates:
    rows: tuple[dict, ...] = ()
    unavailable: str = ""


async def retrieve_candidates(
    query: str, *, principal_id: str = "", principal_surface: str = "",
    conversation_session_id: str = "", desktop_transcript_host: str | None = None,
) -> RecallCandidates:
    """Keep the retrieved observations available until the current question can be read."""
    facade = ServiceContainer.get("memory_facade", default=None)
    if facade is None:
        return RecallCandidates(unavailable="memory_facade_unavailable")
    search = getattr(facade, "search", None)
    if not callable(search):
        return RecallCandidates(unavailable="memory_facade_has_no_search")
    scope_kwargs: dict[str, str | None] = {}
    if principal_id and principal_surface:
        scope_kwargs.update(principal_id=principal_id, principal_surface=principal_surface)
    if conversation_session_id:
        scope_kwargs.update(conversation_session_id=conversation_session_id,
                            desktop_transcript_host=desktop_transcript_host)
    if asyncio.iscoroutinefunction(search):
        raw = await search(query=query, limit=10, **scope_kwargs)
    else:
        raw = await asyncio.to_thread(search, query=query, limit=10, **scope_kwargs)
    return RecallCandidates(tuple(dict(memory) if isinstance(memory, dict) else {"text": str(memory)}
                                  for memory in raw or ()))


async def _related(
    candidates: RecallCandidates, request: str, *, sitting_began_at: float | None,
    leave_out: Callable[[dict], bool] | None, require_observation: bool,
) -> list[dict]:
    from core.memory.bears_on_it import bear_on

    held = [
        memory for memory in candidates.rows
        if not (sitting_began_at is not None and _asked_before_in_these_words(memory, request, sitting_began_at))
        and not (leave_out is not None and leave_out(memory))
    ]
    if not held:
        return []
    texts = [str(memory.get("text") or memory.get("content") or "") for memory in held]
    kept = await asyncio.to_thread(bear_on, request, texts, require_observation=require_observation)
    if not all(kept):
        logger.info("Of %d memories recalled, %d bear on what is said.", len(held), sum(kept))
    return [memory for memory, bears in zip(held, kept, strict=True) if bears]


async def read_prepared_recall(
    candidates: RecallCandidates, request: str, *,
    sitting_began_at: float | None, leave_out: Callable[[dict], bool] | None,
) -> str:
    """Read prepared observations against the words of the actual next turn."""
    related = await _related(candidates, request, sitting_began_at=sitting_began_at,
                             leave_out=leave_out, require_observation=True)
    return await temporal_retriever.rerank_and_format(related, limit=_FORMATTED_MEMORIES)


def _in_these_words(text: object) -> str:
    """Words only, in lower case, one space apart: what is compared when a memory is asked whether it holds a request."""
    import re

    return " ".join(re.findall(r"[a-z0-9']+", str(text or "").lower()))


def _asked_before_in_these_words(memory: dict, request: str, sitting_began_at: float) -> bool:
    """Whether ``memory`` is of these same words asked in a sitting before this one: what was answered to them then was
    about what was the case then.

    LIVE 8 November 2026, dress rehearsal: asked "So what did you think of all three?" half an hour after the sitting
    before had asked it, her answer gave that sitting's second video, its joke, and its closing line ("if Optimistic
    Nihilism was a hug and Fish Tank was a nap") as this sitting's, recalled by the same words.
    """
    metadata = memory.get("metadata") if isinstance(memory.get("metadata"), dict) else {}
    when = memory.get("timestamp", metadata.get("timestamp"))
    if not isinstance(when, (int, float)) or when <= 0 or when >= sitting_began_at:
        return False
    asked = _in_these_words(request)
    return bool(asked) and asked in _in_these_words(memory.get("text") or memory.get("content") or "")


async def fetch_deep_context(
    user_query: str,
    threshold_words: int = 4,
    *,
    principal_id: str = "",
    principal_surface: str = "",
    conversation_session_id: str = "",
    desktop_transcript_host: str | None = None,
    sitting_began_at: float | None = None,
    leave_out: "Callable[[dict], bool] | None" = None,
) -> str:
    """
    Silently pulls vectorized memories related to the query.
    Bypasses short, meaningless interactions (like "hey") to save compute.
    """
    telemetry = get_recall_telemetry()
    query_words = len(str(user_query or "").split())
    started = time.monotonic()

    def _record(candidates: int, kept: int, skipped_reason: str = "") -> None:
        telemetry.record(
            query_words=query_words,
            candidates=candidates,
            kept=kept,
            latency_ms=(time.monotonic() - started) * 1000.0,
            skipped_reason=skipped_reason,
        )

    if not user_query or query_words < threshold_words:
        _record(0, 0, skipped_reason="query_below_threshold")
        return ""

    try:
        candidates = await retrieve_candidates(
            user_query, principal_id=principal_id, principal_surface=principal_surface,
            conversation_session_id=conversation_session_id, desktop_transcript_host=desktop_transcript_host,
        )
        raw_results = await _related(candidates, user_query, sitting_began_at=sitting_began_at,
                                     leave_out=leave_out, require_observation=False)
        if not raw_results:
            _record(len(candidates.rows), 0, skipped_reason=candidates.unavailable)
            return ""

        # 2. [NEW] Apply Temporal Decay Math and format
        # This filters out stale memories and applies seasonal tags like [2 months ago]
        temporal_context = await temporal_retriever.rerank_and_format(raw_results, limit=_FORMATTED_MEMORIES)

        # Pull any ecosystem context cached by the orchestrator
        ecosystem_context = ""
        if not (principal_id or conversation_session_id):
            try:
                orchestrator = resolve_orchestrator()
                ecosystem_context = getattr(orchestrator, "_current_ecosystem_context", "")
            except (ImportError, AttributeError, RuntimeError) as exc:
                record_degradation("rag_bridge", exc)

        final_context = temporal_context
        if ecosystem_context:
            final_context = f"{ecosystem_context}\n{final_context}"

        kept = min(len(raw_results), _FORMATTED_MEMORIES) if temporal_context.strip() else 0
        _record(len(candidates.rows), kept)
        return final_context if final_context.strip() else ""

    except (ImportError, AttributeError, RuntimeError) as e:
        record_degradation('rag_bridge', e)
        logger.debug("Temporal RAG Bridge failed: %s", e)
        _record(0, 0, skipped_reason=f"error:{type(e).__name__}")
        return ""
