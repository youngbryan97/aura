"""What a person tells her of themselves, and of what they like and dislike, reaches her beliefs about them.

After each exchange her model was asked to "extract knowledge" from the last six messages, her own replies and tool
results among them: facts, entities, preferences and relationships, each written into her knowledge graph, and each
preference into her beliefs about the person as "The user ...". It could write what nobody said. Live, on 6 December
2026, it gave nothing usable eighteen times of eighteen, so nothing reached her beliefs this way at all.

Now the latest thing the person said is read by her readers (core/cognition/what_a_person_tells.py), and what they told
of themselves, or of what they like or dislike, reaches her belief engine as their own words, said by them. A claim about
the world is not a belief of hers, and is not put there. Her knowledge graph keeps what was told through her continuous
learning (core/learning/continuous_learning.py), and nothing is written to it here, so a telling is not kept twice. Only
the latest message is read: a sentence read again on the next turn would reach her beliefs as a second confirmation.

Non-blocking (the reading runs off the event loop) and rate-limited. A failure never touches the conversation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from core.epistemics.belief_revision import BeliefDomain
from core.runtime.errors import record_degradation
from core.runtime.runtime_settings import get_runtime_setting

logger = logging.getLogger("Knowledge.Enrichment")


def _automatic_enrichment_enabled() -> bool:
    return bool(
        get_runtime_setting("learning.auto_enrichment_enabled", True)
    )


def _latest_from_the_person(messages: list[Any] | tuple[Any, ...]) -> str:
    """What the person said last: the latest user message that is not ephemeral."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("ephemeral"):
            continue
        if str(message.get("role", "") or "").strip().lower() == "user":
            return str(message.get("content", "") or "").strip()
    return ""


class KnowledgeEnricher:
    """Takes what a person tells her of themselves into her beliefs about them."""

    _MIN_INTERVAL = 10.0  # Minimum seconds between readings
    _MIN_MESSAGES = 2     # Minimum messages before reading

    def __init__(self, knowledge_graph=None, brain=None, belief_engine=None):
        # The graph and the brain are kept for callers that pass them; neither is used to read what was told.
        self._kg = knowledge_graph
        self._brain = brain
        self._beliefs = belief_engine
        self._last_attempt = 0.0
        self._last_success = 0.0
        self._lock = asyncio.Lock()
        self._extraction_count = 0
        self._last_outcome = "never_run"
        self._last_read = ""

    def _belief_engine(self) -> Any:
        """Her one belief engine, as registered, or None before boot registers it.

        The learning phase passed the container's "belief_engine", a name
        nothing registers, and this enricher is built once, so the preferences
        it heard never reached her beliefs for the life of the process. Read at
        use rather than held from construction, and never built here: building
        the engine loads its store from disk, which boot does off the loop.
        """
        if self._beliefs is not None:
            return self._beliefs
        from core.container import ServiceContainer

        return ServiceContainer.get("belief_revision_engine", default=None)

    async def enrich_from_conversation(
        self,
        messages: list[dict[str, str]],
        force: bool = False,
    ) -> dict[str, Any]:
        """Take what the person said last of themselves into her beliefs about them.

        Returns counts of what was kept: ``beliefs`` for each telling taken in, ``preferences`` for those that were a
        liking or a disliking. ``facts`` and ``entities`` stay 0: nothing is written to her knowledge graph here.
        """
        result = {"facts": 0, "entities": 0, "preferences": 0, "beliefs": 0}

        if not _automatic_enrichment_enabled():
            self._last_outcome = "disabled_by_runtime_setting"
            return result

        if not isinstance(messages, (list, tuple)):
            self._last_outcome = "invalid_messages_container"
            return result

        now = time.time()
        if not force and now - self._last_attempt < self._MIN_INTERVAL:
            self._last_outcome = "rate_limited"
            return result

        if len(messages) < self._MIN_MESSAGES:
            self._last_outcome = "insufficient_messages"
            return result

        if self._lock.locked():
            self._last_outcome = "already_running"
            return result

        async with self._lock:
            said = _latest_from_the_person(messages)
            if not said or said == self._last_read:
                self._last_outcome = "nothing_new_from_the_person"
                return result
            beliefs = self._belief_engine()
            if beliefs is None:
                self._last_outcome = "owner_dependency_unavailable"
                return result
            self._last_attempt = time.time()
            self._last_read = said
            try:
                from core.cognition import what_a_person_tells as telling

                tellings = await asyncio.to_thread(telling.what_a_person_tells, said, by="the person")
            except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                self._last_outcome = f"failed:{type(exc).__name__}"
                record_degradation("knowledge_enrichment", exc)
                return result

            storage_errors: list[tuple[int, str, Exception]] = []
            for index, told in enumerate(tellings):
                if told.kind == telling.CLAIM:
                    continue
                try:
                    await beliefs.process_new_claim(
                        f"{told.by} said: {told.said}", domain=BeliefDomain.USER, source="conversation",
                    )
                except Exception as exc:  # noqa: BLE001 - pluggable belief boundary; one failure leaves the rest
                    storage_errors.append((index, told.kind, exc))
                    continue
                result["beliefs"] += 1
                if told.kind in (telling.LIKES, telling.DISLIKES):
                    result["preferences"] += 1

            self._extraction_count += 1
            if result["beliefs"]:
                self._last_success = time.time()
            if storage_errors:
                self._last_outcome = "completed_with_storage_errors"
                first_index, first_stage, first_error = storage_errors[0]
                record_degradation(
                    "knowledge_enrichment.storage",
                    first_error,
                    severity="warning",
                    action="took the rest of what the person told into her beliefs after one could not be",
                    receipt_required=True,
                    extra={"error_count": len(storage_errors), "first_item_index": first_index,
                           "first_stage": first_stage, "stored_items": result["beliefs"]},
                    enforce_failure_policy=False,
                )
            else:
                self._last_outcome = "completed"
            if result["beliefs"]:
                logger.info("What the person told her of themselves: +%d belief(s), %d of them preferences",
                            result["beliefs"], result["preferences"])
                try:
                    from core.thought_stream import get_emitter

                    get_emitter().emit("Knowledge Enrichment",
                                       f"Took in {result['beliefs']} thing(s) the person told of themselves",
                                       level="info", category="Memory")
                except (ImportError, AttributeError, RuntimeError) as exc:
                    record_degradation("knowledge_enrichment", exc)
        return result

    def get_stats(self) -> dict[str, Any]:
        """Enrichment statistics."""
        return {
            "total_extractions": self._extraction_count,
            "last_extraction": self._last_success,
            "last_attempt": self._last_attempt,
            "last_success": self._last_success,
            "last_outcome": self._last_outcome,
            "enabled": _automatic_enrichment_enabled(),
        }


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------
_instance: KnowledgeEnricher | None = None


def get_enricher(knowledge_graph=None, brain=None, belief_engine=None) -> KnowledgeEnricher:
    """Singleton accessor."""
    global _instance
    if _instance is None:
        _instance = KnowledgeEnricher(
            knowledge_graph=knowledge_graph,
            brain=brain,
            belief_engine=belief_engine,
        )
    return _instance
