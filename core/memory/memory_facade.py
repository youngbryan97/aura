"""Refactored MemoryFacade — the central entry point for long-term memory operations.
Ensures episodic and semantic sub-systems work in harmony.

Welfare integration stamps trace evidence into memory metadata and defers
high-integrity-risk writes before persistence.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.container import ServiceContainer
from core.conversation.our_shared_past import SharedPastScope, current_shared_past_scope
from core.conversation.transcript_scope import recall_matches_transcript, recorded_time
from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root
from core.runtime.what_is_not_to_be_read import (
    CannotTellError,
    may_be_read_during,
    times_not_to_be_read,
)
from core.utils.task_tracker import get_task_tracker

from .memory_about_code import _ChecksMemoriesAboutCode
from .memory_facade_normalisation import _NormalisesWhatItReturns

if TYPE_CHECKING:
    from core.memory.episodic_memory import Episode
    from core.memory.gateway_record_index import GatewayRecordEntry

logger = logging.getLogger("Aura.Memory")
_INTERACTION_WRITE_CAUSE = "memory_facade.commit_interaction"

# ── Probe-harness memory hygiene ─────────────────────────────────────────────
# Endurance/soak probes drive the REAL /api/chat lane on purpose (that is the
# claim they test), so their turns look exactly like lived conversation. They
# must never persist into long-term memory or resurface in recall: probe turns
# like "(turn 169) In a few sentences, how does a refrigerator move heat?"
# re-emerging mid-chat produced visible thread-jumping drift for the user.
_PROBE_HARNESS_TURN_RE = re.compile(r"\(turn\s+\d+\)\s")
_PROBE_SESSION_ID_RE = re.compile(r"^(endurance|soak|probe|bench)[-_]", re.IGNORECASE)


def _probe_harness_reason(text: Any, metadata: Any) -> str:
    """Return why this content is probe-harness material, or '' if it is not."""
    payload = metadata if isinstance(metadata, Mapping) else {}
    if bool(payload.get("ephemeral_probe_session")):
        return "ephemeral_probe_session"
    session_id = str(
        payload.get("session_id") or payload.get("chat_session_id") or ""
    ).strip()
    if session_id and _PROBE_SESSION_ID_RE.match(session_id):
        return "probe_session_id"
    if _PROBE_HARNESS_TURN_RE.search(str(text or "")[:400]):
        return "harness_turn_pattern"
    return ""

def _writes_go_through_the_gateway() -> bool:
    """Whether a memory write goes through the governed gateway. Default yes.

    This read AURA_STRICT_RUNTIME with a default of "1", and every other
    reader of that variable in the tree treats its absence as off. So one flag
    meant two opposite things: eleven modules asked "should I fail hard on an
    anomaly", and this one asked "should the write be governed" — with the
    answer inverted. Setting AURA_STRICT_RUNTIME=0 to relax the first quietly
    rerouted memory writes around the gateway and its permission check.

    Its own name, defaulting to what this module already did, so the coupling
    goes and the behaviour does not.
    """
    said = os.environ.get("AURA_MEMORY_WRITES_UNGOVERNED", "").strip()
    return said not in ("1", "true", "yes")


async def _write_committed_memory(content: str, metadata: dict[str, Any], *, cause: str) -> dict[str, Any]:
    from core.memory.memory_write_gateway import get_memory_write_gateway
    from core.runtime.gateways import MemoryWriteRequest

    try:
        gateway = get_memory_write_gateway()
        receipt = await gateway.write(MemoryWriteRequest(content=content, metadata=metadata, cause=cause))
    except PermissionError as exc:
        raise RuntimeError(f"Strict Runtime: memory write blocked: {exc}") from exc
    record_id = getattr(receipt, "record_id", None)
    receipt_id = getattr(receipt, "receipt_id", None)
    bytes_written = getattr(receipt, "bytes_written", None)
    schema_version = getattr(receipt, "schema_version", None)
    if (isinstance(record_id, str) and record_id.strip()
            and isinstance(receipt_id, str) and receipt_id.strip()
            and type(bytes_written) is int and bytes_written > 0
            and type(schema_version) is int and schema_version > 0):
        return {"ok": True, "reason": "stored_via_gateway", "backend": "memory_write_gateway",
                "record_id": record_id, "receipt_id": receipt_id,
                "bytes_written": bytes_written, "schema_version": schema_version}
    record_degradation(
        "memory_facade", RuntimeError("memory gateway returned no complete write receipt"),
        action="withheld the storage acknowledgement",
    )
    return {"ok": False, "reason": "gateway_confirmation_missing", "backend": "memory_write_gateway"}


def _readable_memory(metadata: Mapping[str, Any], times: tuple[tuple[float, float], ...]) -> bool:
    if not times:
        return True
    provenance = metadata.get("provenance")
    when = tuple(recorded_time(metadata.get(key)) for key in ("timestamp", "created_at"))
    if isinstance(provenance, Mapping):
        when += (recorded_time(provenance.get("when_created")),)
    dates = [at for at in when if at is not None]
    return bool(dates) and all(may_be_read_during(at, times) for at in dates)


class MemoryFacade(_NormalisesWhatItReturns, _ChecksMemoriesAboutCode):
    """
    Unified entry point for episodic, semantic, and vector memories.
    Provides a simple API for the rest of the system to manage its continuity.
    """
    VERIFICATION_PRIORITY = {
        "verified_live": 0,
        "not_applicable": 1,
        "unverified": 2,
        "missing": 3,
        "stale": 4,
    }
    USER_FACING_SOURCES = frozenset({
        "admin",
        "api",
        "chat",
        "chat_api",
        "desktop",
        "desktop_task",
        "desktop_ui",
        "direct",
        "external",
        "frontend",
        "gui",
        "interface",
        "live_chat",
        "session_memory_pin",
        "ui",
        "user",
        "voice",
        "voice_bridge",
        "voice_input",
        "websocket",
        "ws",
    })
    PRINCIPAL_SCOPED_MEMORY_TYPES = frozenset({
        "conversation",
        "user_input",
    })
    PRINCIPAL_SCOPED_MEMORY_SOURCES = frozenset({
        "chat_turn_logger",
        "conversation",
        "conversation_identity",
        "session_memory_pin",
    })
    
    # Significance markers for bonding/relational conversations
    RELATIONAL_KEYWORDS = {
        # Bonding/relationship markers
        "bonding", "understand", "know each other", "friend", "trust", "care about",
        "connection", "relationship", "mutual", "together", "promise", "co-pilot",
        "building", "shared", "we have", "understand me", "know me",
        # Emotional depth
        "secret", "real", "honest", "genuine", "authentically", "truly",
        "heartfelt", "sincere", "vulnerable", "deeper", "intimate",
        # Joint endeavors/promises
        "travel", "ship", "adventure", "explore", "discover", "future",
        "journey", "quest", "mission", "starship",
        # Personal significance
        "dream", "wish", "hope", "aspiration", "goal", "wish for",
        "meaningful", "significant", "important", "matters",
    }
    
    def __init__(self, orchestrator: Any | None = None):
        """
        Initialize the facade.
        :param orchestrator: Optional reference to the orchestrator (legacy).
        """
        self._orchestrator = orchestrator
        # 1. Private backing fields
        self._episodic = None
        self._semantic = None 
        self._vector = None
        self._ledger = None
        self._graph = None
        self._short_term = None
        self._goals = None
        self._vault = None
        self._cold = None
        self._last_commit_time = None
        self._last_add_memory_status: dict[str, Any] = {"ok": True, "reason": "not_attempted"}
        self._repo_root = Path(__file__).resolve().parents[2]

    def _refresh_subsystems(self) -> None:
        # Publish the memory health fragment for exactly as long as a facade
        # exists. Called rather than relying on an import side effect: a module
        # is imported once per process, so a registration that only happens at
        # import cannot be re-established after a reset or a hot reload, and a
        # health fragment that silently stops publishing is the failure this
        # register was built to remove.
        from core.memory.memory_inventory import register_memory_health_fragment

        register_memory_health_fragment()

        """Resolve subsystem handles from the container without requiring async boot."""
        self._episodic = ServiceContainer.get("episodic_memory", default=None)
        self._semantic = ServiceContainer.get("semantic_memory", default=None)
        self._vector = ServiceContainer.get("vector_memory", default=None)
        self._ledger = ServiceContainer.get("knowledge_ledger", default=None)
        self._graph = ServiceContainer.get("knowledge_graph", default=None)
        self._short_term = ServiceContainer.get("short_term_memory", default=None)
        self._goals = ServiceContainer.get("goal_memory", default=None)
        self._vault = ServiceContainer.get("blackhole_vault", default=None)
        self._cold = ServiceContainer.get("cold_store", default=None)
        
    def setup(self) -> None:
        """Legacy synchronous setup shim."""
        self._refresh_subsystems()
        logger.debug("MemoryFacade.setup() resolved subsystems synchronously.")
        
    async def on_start_async(self) -> None:
        """Lifecycle hook for async initialization."""
        logger.info("MemoryFacade: Initializing memory systems (async)...")
        self._refresh_subsystems()
        
        # Verify connectivity (non-blocking)
        logger.info("✓ MemoryFacade: Subsystems online.")
        
        logger.info("MemoryFacade setup complete (E:%s S:%s V:%s L:%s G:%s ST:%s)",
                    bool(self._episodic), bool(self._semantic), bool(self._vector),
                    bool(self._ledger), bool(self._graph), bool(self._short_term))

    def is_ready(self) -> bool:
        """Deep liveness probe for the runtime health contract."""
        self._refresh_subsystems()
        return any(
            self._memory_backend_ready(
                subsystem,
                read_methods=read_methods,
                write_methods=write_methods,
            )
            for subsystem, read_methods, write_methods in (
                (
                    self._episodic,
                    ("recall_recent_async", "recall_recent", "search"),
                    ("record_episode_async", "record_episode", "add_memory"),
                ),
                (
                    self._semantic,
                    ("search_memories", "search", "get"),
                    ("remember", "add_memory", "index"),
                ),
                (
                    self._vector,
                    ("search_memories", "search_similar", "search"),
                    ("add_memory", "remember", "index"),
                ),
                (
                    self._graph,
                    ("search_knowledge", "search"),
                    ("update_belief", "upsert_node", "add_memory"),
                ),
                (
                    self._vault,
                    ("search", "get_recent", "get"),
                    ("add_memory", "remember"),
                ),
                (
                    self._cold,
                    ("search", "retrieve", "get"),
                    ("add_memory", "store", "write"),
                ),
            )
        )

    def last_add_memory_status(self) -> dict[str, Any]:
        """Return the latest finished archival write for diagnostics."""
        return dict(self._last_add_memory_status)

    @staticmethod
    def _memory_backend_ready(
        backend: Any,
        *,
        read_methods: tuple[str, ...],
        write_methods: tuple[str, ...],
    ) -> bool:
        if backend is None:
            return False
        for probe_name in ("is_ready", "is_initialized", "is_alive"):
            probe = getattr(backend, probe_name, None)
            if callable(probe):
                try:
                    if not bool(probe()):
                        return False
                # not a failure: a backend whose own probe refuses is not proven healthy, and
                # False is the refusing direction.
                except (RuntimeError, AttributeError, TypeError, ValueError):
                    return False
                break
        has_read = any(callable(getattr(backend, name, None)) for name in read_methods)
        has_write = any(callable(getattr(backend, name, None)) for name in write_methods)
        return bool(has_read or has_write)

    @property
    def episodic(self): return self._episodic

    async def pattern_complete(self, cue, limit: int = 5):
        """Associative recall via the hippocampal index: a partial cue set
        reinstates the whole engram (complements vector/keyword search)."""
        ep = self._episodic
        if ep is None or not hasattr(ep, "pattern_complete"):
            return []
        try:
            times = await asyncio.to_thread(times_not_to_be_read)
        except CannotTellError:
            return []

        def admitted(episode: Any) -> bool:
            metadata = self.episode_recall_metadata(episode)
            return (self.recall_visible_in_scope(metadata) and _readable_memory(metadata, times)
                    and not _probe_harness_reason(episode.full_description, metadata))

        try:
            return await asyncio.to_thread(ep.pattern_complete, cue, self._normalize_search_limit(limit), admits=admitted)
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('memory_facade', e)
            logger.debug("pattern_complete via facade failed: %s", e)
            return []

    async def reconsolidate_in_context(
        self, episode_id: str, target_valence: float, intensity: float = 0.5,
    ) -> bool:
        """Therapeutic reconsolidation: revisit a memory in a safe context so its
        emotional tone updates toward ``target_valence`` (governed)."""
        ep = self._episodic
        if ep is None or not hasattr(ep, "reconsolidate_memory_in_context"):
            return False
        try:
            return await asyncio.to_thread(
                ep.reconsolidate_memory_in_context, episode_id, target_valence, intensity
            )
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('memory_facade', e)
            logger.debug("reconsolidate_in_context via facade failed: %s", e)
            return False

    @property
    def vector(self): return self._vector
    @property
    def semantic(self): return self._semantic
    @property
    def ledger(self): return self._ledger
    @property
    def graph(self): return self._graph
    @property
    def short_term(self): return self._short_term
    @property
    def goals(self): return self._goals
    @property
    def vault(self): return self._vault
    @property
    def cold(self): return self._cold

    @staticmethod
    def _safe_metadata(raw: Any) -> dict[str, Any]:
        """Coerce metadata to a dict — handles JSON TEXT from SQLite rows."""
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            import json as _json
            try:
                parsed = _json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except (ValueError, _json.JSONDecodeError) as _exc:
                logger.debug("Suppressed %s in core.memory.memory_facade: %s", type(_exc).__name__, _exc)
            return {}
        return {} if raw is None else {}

    @classmethod
    def _memory_visible_to_principal(
        cls,
        metadata: Mapping[str, Any],
        *,
        principal_id: str,
        principal_surface: str,
        shared_only: bool = False,
    ) -> bool:
        """Keep personal recall inside its authenticated relational boundary."""

        principal = " ".join(str(principal_id or "").strip().split())[:160]
        surface = str(principal_surface or "").strip().casefold()[:32]
        if not shared_only and (not principal or not surface):
            return True

        record_principal = " ".join(
            str(
                metadata.get("principal_id")
                or metadata.get("user_id")
                or ""
            ).strip().split()
        )[:160]
        memory_type = str(
            metadata.get("turn_type")
            or metadata.get("message_type")
            or metadata.get("memory_type")
            or ""
        ).strip().casefold()
        personal = bool(
            metadata.get("conversation_lane")
            or metadata.get("conversation_turn")
            or metadata.get("session_id")
            or metadata.get("chat_session_id")
            or metadata.get("exchange_id")
            or metadata.get("action") == "conversation_reply"
            or record_principal
            or memory_type in cls.PRINCIPAL_SCOPED_MEMORY_TYPES
            or str(metadata.get("source") or "").strip().casefold()
            in cls.PRINCIPAL_SCOPED_MEMORY_SOURCES
        )
        if not personal:
            return True
        if shared_only:
            return False

        record_surface = str(
            metadata.get("principal_surface") or ""
        ).strip().casefold()[:32]
        if not record_principal:
            return surface == "owner"
        if record_principal != principal:
            return False
        if not record_surface:
            return surface == "owner"
        return record_surface == surface

    @classmethod
    def _is_user_facing_source(cls, raw: Any) -> bool:
        normalized = cls._normalize_source_label(raw)
        if not normalized:
            return False
        if normalized in cls.USER_FACING_SOURCES:
            return True
        tokens = {token for token in normalized.split("_") if token}
        return bool(tokens & cls.USER_FACING_SOURCES)

    def _resolve_memory_write_source(
        self,
        metadata: dict[str, Any] | None = None,
        *,
        fallback: str = "memory_facade",
    ) -> str:
        payload = dict(metadata or {})
        for key in ("intent_source", "origin", "request_origin", "source"):
            candidate = self._normalize_source_label(payload.get(key))
            if self._is_user_facing_source(candidate):
                return candidate or "user"
        return fallback

    def _should_degrade_add_memory_block(
        self,
        reason: Any,
        metadata: dict[str, Any] | None = None,
        *,
        source: str,
    ) -> bool:
        """Allow legacy local writes to degrade open when governance is unavailable.

        The compatibility ``add_memory()`` API is still used by low-level tests and
        non-user-facing plumbing. Those callers should not fail closed purely
        because a partial runtime left strict governance services registered while
        their prerequisites (for example the self-model) are still unavailable.
        Explicit/user-facing memory writes still fail closed.
        """
        if self._orchestrator is not None:
            return False

        payload = dict(metadata or {})
        if payload.get("explicit_memory_request"):
            return False
        if self._is_user_facing_source(source):
            return False

        normalized_reason = str(reason or "").strip().lower()
        degraded_reasons = (
            "self_model_required",
            "executive_core_required",
            "authority_gateway_required",
            "authority_gateway_unavailable",
            "constitutional_gate_unavailable",
        )
        return any(normalized_reason.startswith(prefix) for prefix in degraded_reasons)

    def _should_store_semantic_interaction(
        self,
        *,
        metadata: dict[str, Any] | None,
        success: bool,
        importance: float,
        action: str,
    ) -> bool:
        payload = dict(metadata or {})
        if self._is_user_facing_source(self._resolve_memory_write_source(payload, fallback="")):
            return True
        if not success or importance >= 0.75:
            return True
        if float(payload.get("memory_salience", 0.0) or 0.0) >= 0.55:
            return True
        return str(action or "").startswith(("conversation", "execute_tool("))

    def _current_unity_metadata(self) -> dict[str, Any]:
        try:
            unity_state = ServiceContainer.get("unity_state", default=None)
            unity_report = ServiceContainer.get("unity_fragmentation_report", default=None)
        # not a failure: no service here, so the caller falls back to its own default.
        except (ImportError, AttributeError, RuntimeError):
            unity_state = None
            unity_report = None

        if unity_state is None:
            return {}

        metadata = dict(getattr(unity_state, "metadata", {}) or {})
        draft_mode = str(metadata.get("draft_commit_mode") or "clean")
        self_world = dict(metadata.get("self_world_binding") or {})
        draft_bindings = list(getattr(unity_state, "draft_bindings", []) or [])
        chosen_id = str(draft_bindings[0].draft_id) if draft_bindings else ""
        suppressed = [str(item.draft_id) for item in draft_bindings[1:]]

        payload: dict[str, Any] = {
            "unity_id": str(getattr(unity_state, "unity_id", "") or ""),
            "unity_level": str(getattr(unity_state, "level", "unknown") or "unknown"),
            "unity_score": float(getattr(unity_state, "unity_score", 0.0) or 0.0),
            "fragmentation_score": float(getattr(unity_state, "fragmentation_score", 0.0) or 0.0),
            "unity_memory_commit_mode": draft_mode,
            "unity_will_receipt_id": str(getattr(unity_state, "will_receipt_id", "") or ""),
            "unity_repair_needed": bool(getattr(unity_state, "repair_needed", False)),
            "unity_repair_reasons": list(getattr(unity_state, "repair_reasons", []) or []),
            "unity_chosen_draft_id": chosen_id,
            "unity_suppressed_draft_ids": suppressed,
            "unity_ownership_confidence": float(self_world.get("ownership_confidence", 1.0) or 1.0),
        }
        if unity_report is not None:
            payload["unity_safe_to_act"] = bool(getattr(unity_report, "safe_to_act", True))
            payload["unity_safe_to_self_report"] = bool(getattr(unity_report, "safe_to_self_report", True))
            payload["unity_top_causes"] = list(getattr(unity_report, "top_causes", []) or [])
        return payload

    def _merge_unity_metadata(self, metadata: dict[str, Any] | None) -> dict[str, Any]:
        payload = dict(metadata or {})
        for key, value in self._current_unity_metadata().items():
            payload.setdefault(key, value)
        return payload

    @staticmethod
    def _unity_requires_write_deferral(metadata: dict[str, Any]) -> bool:
        mode = str(metadata.get("unity_memory_commit_mode", "clean") or "clean")
        if mode != "defer":
            return False
        if metadata.get("allow_low_unity_write") or metadata.get("repair_only"):
            return False
        return True

    @staticmethod
    def _build_semantic_interaction_text(
        *,
        context: str,
        action: str,
        outcome: str,
        metadata: dict[str, Any] | None,
    ) -> str:
        payload = dict(metadata or {})
        objective = str(payload.get("objective") or context or "").strip()
        action_text = str(action or "").strip()
        outcome_text = str(outcome or "").strip()

        if action_text.startswith("execute_tool(") and action_text.endswith(")"):
            tool_name = action_text[len("execute_tool("):-1]
            return f"Objective: {objective}\nTool: {tool_name}\nOutcome: {outcome_text[:900]}".strip()

        if action_text.startswith("conversation"):
            return f"User: {objective}\nAura: {outcome_text[:900]}".strip()

        return (
            f"Context: {objective}\n"
            f"Action: {action_text}\n"
            f"Outcome: {outcome_text[:900]}"
        ).strip()

    def _parse_memory_query(self, query: str) -> tuple[str, str | None, str]:
        raw = str(query or "").strip()
        if ":" not in raw:
            return "", None, raw
        key, value = raw.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key in {"type", "tag", "source"} and value:
            return key, value, ""
        return "", None, raw

    @staticmethod
    def candidate_pool(limit: int) -> int:
        """How many candidates to fetch when something downstream will choose among them.

        A scoped search discards other principals' records after the backend has
        ranked, and recall reweights by feeling after the search has ranked; in
        both, a pool the size of the final cut leaves the second choice nothing
        to choose. Within the same cap as every search.
        """
        return min(100, max(limit, limit * 6, 32))

    def _search_gateway_records_sync(
        self, query: str | None, limit: int = 5, *,
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None,
        include_archive: bool = False,
        times: tuple[tuple[float, float], ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Search the shared index off the event loop under a single read policy."""
        if times is None:
            try:
                times = times_not_to_be_read()
            except CannotTellError:
                return []
        if (query is None and admits is None) or (query is not None and not query.strip()):
            return []

        try:
            from core.memory.memory_write_gateway import get_memory_write_gateway

            root = Path(get_memory_write_gateway().root)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            root = state_root() / "memory"
        from core.memory.gateway_record_index import get_gateway_record_index

        index = get_gateway_record_index(root)
        if query is None and admits is not None:
            matches = ((None, entry) for entry in index.recent_matching(limit, admits=admits, times=times))
        elif include_archive:
            matches = index.search_all_retained(query or "", limit, admits=admits, times=times)
        else:
            matches = index.search(query or "", limit=limit, admits=admits, times=times)
        results: list[dict[str, Any]] = []
        for score, entry in matches:
            metadata = self._safe_metadata(entry.metadata)
            metadata["timestamp"] = entry.recorded_at
            results.append(
                self._normalize_memory_result(
                    content=entry.content,
                    metadata=metadata,
                    memory_id=entry.memory_id,
                    score=score,
                )
            )
        return results

    async def _search_gateway_records(
        self, query: str | None, limit: int = 5, *,
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None,
        times: tuple[tuple[float, float], ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Search strict-runtime MemoryWriteGateway records.

        Strict runtime persists facade writes through ``MemoryWriteGateway`` for
        governance and receipts. Vector/graph backends do not necessarily mirror
        those records, so recall has to include the gateway store directly.
        """

        try:
            return await asyncio.to_thread(
                self._search_gateway_records_sync, query, limit, admits=admits, include_archive=True, times=times,
            )
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("memory_facade", exc)
            logger.debug("MemoryWriteGateway search failed: %s", exc)
            return []

    def _filter_vector_records(
        self,
        records: list[dict[str, Any]],
        *,
        filter_key: str,
        filter_value: str | None,
        limit: int,
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None,
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        if not records:
            return normalized

        for record in records:
            metadata = self._safe_metadata(record.get("metadata"))
            if filter_key and filter_value is not None:
                if str(metadata.get(filter_key, "")).strip() != filter_value:
                    continue
            content = str(record.get("content") or record.get("text") or "")
            if admits is not None and not admits(content, metadata):
                continue
            normalized.append(
                self._normalize_memory_result(
                    content=content,
                    metadata=metadata,
                    memory_id=str(record.get("id", "") or ""),
                    score=record.get("score"),
                )
            )

        normalized.sort(
            key=lambda item: self._interaction_time(item["metadata"]),
            reverse=True,
        )
        return normalized[:limit]

    def _query_vector_memory_sync(
        self,
        query: str,
        *,
        filter_key: str,
        filter_value: str | None,
        limit: int,
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.vector:
            return []

        if filter_key and hasattr(self.vector, "_store"):
            return self._filter_vector_records(
                list(getattr(self.vector, "_store", []) or []),
                filter_key=filter_key,
                filter_value=filter_value,
                limit=limit,
                admits=admits,
            )

        if filter_key and hasattr(self.vector, "_collection"):
            try:
                results = self.vector._collection.get(include=["documents", "metadatas"])
                docs = list(results.get("documents", []) or [])
                metas = list(results.get("metadatas", []) or [])
                ids = list(results.get("ids", []) or [])
                records = [
                    {
                        "id": ids[idx] if idx < len(ids) else "",
                        "content": docs[idx] if idx < len(docs) else "",
                        "metadata": metas[idx] if idx < len(metas) else {},
                    }
                    for idx in range(max(len(docs), len(metas), len(ids)))
                ]
                return self._filter_vector_records(
                    records,
                    filter_key=filter_key,
                    filter_value=filter_value,
                    limit=limit,
                    admits=admits,
                )
            except (OSError, ConnectionError, TimeoutError) as e:
                record_degradation('memory_facade', e)
                logger.debug("Vector collection metadata query failed: %s", e)

        candidate_limit = self.candidate_pool(limit) if admits is not None else limit
        search_admitted = getattr(self.vector, "search_admitted", None)
        if not filter_key and callable(search_admitted):
            results = search_admitted(query, limit, admits=admits)
        elif hasattr(self.vector, "search_similar"):
            results = self.vector.search_similar(query or filter_value or "", limit=candidate_limit)
        elif hasattr(self.vector, "search"):
            results = self.vector.search(query or filter_value or "", limit=candidate_limit)
        else:
            return []

        return self._filter_vector_records(
            list(results or []),
            filter_key=filter_key,
            filter_value=filter_value,
            limit=limit,
            admits=admits,
        )

    async def search_by_entity_mention(self, entity_name: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search for memories mentioning a specific entity by name.
        
        Args:
            entity_name: The entity to search for (e.g., "Claude", "GPT-4")
            limit: Maximum results to return
            
        Returns:
            List of memory records that mention this entity, with highest importance first
        """
        results = []
        
        # Normalize entity name
        normalized_entity = entity_name.strip().title()
        
        # Search vector memory if available
        if self.vector:
            try:
                # First try metadata-based search if supported
                if hasattr(self.vector, "_collection"):
                    collection_data = self.vector._collection.get(include=["documents", "metadatas"])
                    docs = list(collection_data.get("documents", []) or [])
                    metas = list(collection_data.get("metadatas", []) or [])
                    ids = list(collection_data.get("ids", []) or [])
                    
                    for idx in range(len(metas)):
                        metadata = metas[idx] if isinstance(metas[idx], dict) else {}
                        mentions = metadata.get("entity_mentions", [])
                        if isinstance(mentions, list) and normalized_entity in mentions:
                            results.append({
                                "id": ids[idx] if idx < len(ids) else "",
                                "content": docs[idx] if idx < len(docs) else "",
                                "metadata": metadata,
                                "relevance": "entity_mention",
                            })
                
                # Fallback: semantic search with entity name
                if not results and hasattr(self.vector, "search_similar"):
                    # Dense encode + whole-vault scoring: off the loop.
                    semantic_results = await asyncio.to_thread(
                        self.vector.search_similar, f"about {entity_name}", limit=limit
                    )
                    for record in list(semantic_results or []):
                        results.append(self._normalize_memory_result(
                            content=record.get("content") or record.get("text") or "",
                            metadata=record.get("metadata") or {},
                            memory_id=record.get("id") or "",
                            score=record.get("score"),
                        ))
            except (OSError, ConnectionError, TimeoutError, AttributeError, TypeError) as e:
                record_degradation('memory_facade', e)
                logger.debug(f"Entity mention search failed for '{entity_name}': {e}")
        
        # Sort by importance if available
        if results:
            results.sort(
                key=lambda r: (
                    -float(r.get("metadata", {}).get("importance", 0.5)),
                    -float(r.get("score", 0)),
                ),
                reverse=True
            )
        
        return results[:limit]

    def _stamped_memories(
        self, key: str, *, legacy_key: str | None = None, read_stamp: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> list[tuple[str, dict[str, Any], str]]:
        """Read encoding stamps from the vault and both canonical gateway windows.

        Apply custody before deduplication and before any stamp contributes to the recall baseline.
        """
        try:
            times = times_not_to_be_read()
        except CannotTellError:
            return []

        def has_stamp(metadata: Mapping[str, Any]) -> bool:
            return bool(read_stamp(metadata) if read_stamp is not None else metadata.get(key))

        found: dict[str, tuple[str, dict[str, Any], str]] = {}
        vector = self.vector if self.vector is not None else ServiceContainer.get("vector_memory", default=None)
        if vector is not None and hasattr(vector, "_collection"):
            try:
                rows = vector._collection.get(include=["documents", "metadatas"])
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('memory_facade', e)
                rows = {}
            docs = list((rows or {}).get("documents", []) or [])
            metas = list((rows or {}).get("metadatas", []) or [])
            ids = list((rows or {}).get("ids", []) or [])
            for index, metadata in enumerate(metas):
                if (isinstance(metadata, dict) and index < len(docs) and self.recall_visible_in_scope(metadata)
                        and _readable_memory(metadata, times) and has_stamp(metadata)):
                    found.setdefault(str(docs[index]), (str(docs[index]), metadata, str(ids[index]) if index < len(ids) else ""))
        try:
            from core.memory.gateway_record_index import get_gateway_record_index
            from core.memory.memory_write_gateway import get_memory_write_gateway

            root = Path(get_memory_write_gateway().root)
            if root.exists():
                keys = (key, legacy_key) if legacy_key is not None else key
                def admits(_content: str, metadata: Mapping[str, Any]) -> bool:
                    return self.recall_visible_in_scope(metadata) and has_stamp(metadata)

                for entry in get_gateway_record_index(root).stamped(
                    keys, times=times, admits=admits, include_archive=True,
                ):
                    metadata = self._safe_metadata(entry.metadata)
                    if admits(entry.content, metadata):
                        found.setdefault(entry.content, (entry.content, metadata, entry.memory_id))
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError) as e:
            record_degradation('memory_facade', e)
        return list(found.values())

    def search_by_context(self, now: Any, limit: int = 5) -> list[dict[str, Any]]:
        """The memories made where her field stands now, nearest first.

        Her whole inner state is a cue as her feeling is (core/memory/
        context_at_encoding.py). Every stamped memory is measured from the
        centre of all of them, so what she has always been near calls up
        nothing in particular. Synchronous; callers off the loop.
        """
        from core.memory.context_at_encoding import (
            CONTEXT_KEY,
            LEGACY_CONTEXT_KEY,
            decode,
            distinctive,
            near,
            recorded_context,
        )

        if now is None:
            return []
        def compatible_stamp(metadata: Mapping[str, Any]) -> str | None:
            value = recorded_context(metadata)
            field = decode(value)
            return value if field is not None and field.size == now.size else None

        memories = self._stamped_memories(CONTEXT_KEY, legacy_key=LEGACY_CONTEXT_KEY, read_stamp=compatible_stamp)
        contexts, centre = distinctive(
            {index: recorded_context(metadata) for index, (_, metadata, _) in enumerate(memories)},
            dimensions=now.size,
        )
        scored = sorted(
            ((closeness, index) for index, then in contexts.items() if (closeness := near(now, then, centre)) > 0.0),
            reverse=True,
        )
        return [
            self._normalize_memory_result(
                content=memories[index][0], metadata=memories[index][1], memory_id=memories[index][2], score=closeness,
            )
            for closeness, index in scored[: max(0, int(limit))]
        ]

    def search_by_feeling(self, now: dict[str, float], limit: int = 5) -> list[dict[str, Any]]:
        """The memories made in what she feels now, most held first.

        A mood is itself a cue: what was learned in a state comes to mind in
        that state, whatever else is asked (Bower, "Mood and memory", 1981).
        Every other search here is cued by words, so her mood could only reorder
        what the words found: on 24 October, feeling better changed what she
        recalled on most presentations and the distance between what a good and
        a bad percept brought back by 0.0002 on average, where her internal
        state drew them 0.94 closer. Scored by `felt_at_encoding.resonance`: what
        sets her feeling now apart from what her memories share, against what set
        each apart then; memories made at rest carry nothing and are not returned. Synchronous; callers off the loop.
        """
        from core.memory.felt_at_encoding import FELT_KEY, resonance, usual

        if not now:
            return []
        memories = self._stamped_memories(FELT_KEY)
        centre = usual({index: metadata.get(FELT_KEY) for index, (_, metadata, _) in enumerate(memories)})
        scored = sorted(
            (
                (held, index)
                for index, (_, metadata, _) in enumerate(memories)
                if (held := resonance(now, metadata.get(FELT_KEY), centre)) > 0.0
            ),
            reverse=True,
        )
        return [
            self._normalize_memory_result(
                content=memories[index][0], metadata=memories[index][1], memory_id=memories[index][2], score=held,
            )
            for held, index in scored[: max(0, int(limit))]
        ]

    def _detect_relational_significance(self, context: str, action: str, outcome: str) -> float:
        """Detect if this conversation is relational/bonding and return significance multiplier.
        
        Bonding conversations should have importance boosted to 0.95+ to prevent loss.
        Returns: float (1.0 = normal, 2.0+ = highly relational, should be preserved)
        """
        combined = f"{context} {action} {outcome}".lower()
        
        significance_score = 0.0
        
        # Count relational keywords
        keyword_count = 0
        for keyword in self.RELATIONAL_KEYWORDS:
            if keyword.lower() in combined:
                keyword_count += 1
                significance_score += 0.1
        
        # Stronger signals for bonding
        bonding_markers = [
            ("understand", 0.15),
            ("bonding", 0.20),
            ("know each other", 0.15),
            ("promise", 0.15),
            ("together", 0.12),
            ("secret", 0.10),
            ("trust", 0.10),
        ]
        
        for marker, weight in bonding_markers:
            if marker.lower() in combined:
                significance_score += weight
        
        # Multi-turn bonding (conversation structure)
        if "?" in combined and ":" in combined:  # Questions and answers
            significance_score += 0.1
        
        # Check for personal revelation patterns
        if any(pattern in combined for pattern in ["i want", "i need", "i feel", "i dream", "i wish"]):
            significance_score += 0.1
        
        # Mutual reciprocity (hallmark of bonding)
        if ("you" in combined and "i" in combined) or "we" in combined:
            significance_score += 0.05
        
        # Cap at 2.0x multiplier
        return min(2.0, max(1.0, significance_score))

    @staticmethod
    async def _call_maybe_async(method: Any, *args: Any, **kwargs: Any) -> Any:
        if method is None:
            return None
        if inspect.iscoroutinefunction(method):
            return await method(*args, **kwargs)
        result = await asyncio.to_thread(method, *args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    def _extract_and_track_entity_mentions(self, interaction_text: str, metadata: dict[str, Any]) -> None:
        """Extract named entity mentions from interaction text and add to metadata.
        
        This enables proper tracking and recall of specific entities mentioned
        (e.g., "Claude", "GPT-4", "Llama") so Aura can reference them later
        with specificity and retrieve the context they were mentioned in.
        
        Modifies metadata dict in-place to add 'entity_mentions' list.
        """
        # Known AI systems and entities to track
        known_entities = {
            # Major LLMs
            "Claude": ["claude", "anthropic"],
            "GPT-4": ["gpt-4", "gpt4", "openai"],
            "GPT-3.5": ["gpt-3.5", "gpt3.5"],
            "Gemini": ["gemini", "google"],
            "Llama": ["llama", "meta"],
            "Mistral": ["mistral"],
            "Qwen": ["qwen", "alibaba"],
            "PaLM": ["palm"],
            # People and organizations
            "Anthropic": ["anthropic"],
            "OpenAI": ["openai"],
            "Google": ["google"],
            "Meta": ["meta", "facebook"],
            "Mistral AI": ["mistral"],
            "DeepSeek": ["deepseek"],
        }
        
        combined_text = f"{interaction_text} {metadata.get('objective', '')} {metadata.get('context', '')}".lower()
        mentions = set()
        
        for canonical_name, search_terms in known_entities.items():
            for term in search_terms:
                # Use word boundaries to avoid false matches
                pattern = rf"\b{re.escape(term)}\b"
                if re.search(pattern, combined_text, re.IGNORECASE):
                    mentions.add(canonical_name)
        
        if mentions:
            metadata["entity_mentions"] = sorted(list(mentions))
            logger.debug(f"Extracted entity mentions: {metadata['entity_mentions']}")

    @staticmethod
    def _episodic_priority(importance: float) -> float:
        """Weight ordinary episodes within the existing storage band, before approval."""
        from core.affect.phenomenal_integration import current_influence

        reading = current_influence()
        if reading is None or not 0 < importance < 0.7:
            return importance
        # Keep the explicit floor, vector storage threshold and protected
        # episodes fixed. This reading cannot open an additional write path.
        return importance + 0.1 * (reading.episodic_write - 0.5) * min(importance, 0.7 - importance)

    async def commit_interaction(self,
                                 context: str,
                                 action: str,
                                 outcome: str,
                                 success: bool,
                                 emotional_valence: float = 0.0,
                                 importance: float = 0.5,
                                 metadata: dict[str, Any] | None = None):
        """Commit an interaction through its canonical memory owner."""
        metadata = self._merge_unity_metadata(metadata)
        scope = current_shared_past_scope()
        if scope is not None:
            metadata.update(principal_id=scope.principal_id, principal_surface=scope.principal_surface,
                            session_id=scope.session_id)

        action_text = str(action or "")
        action_l = action_text.strip().lower()
        if action_l == "conversation_reply":
            metadata["conversation_turn"] = True
        if action_l.startswith("execute_tool("):
            tool_name = action_text.split("execute_tool(", 1)[1].split(")", 1)[0].strip()
            if tool_name:
                metadata.setdefault("tool_name", tool_name)
                metadata.setdefault("source", tool_name)
                metadata.setdefault("provenance_source", tool_name)
            metadata.setdefault("intent_source", "autonomous_research")
            metadata.setdefault("empirical_observation", True)
            metadata.setdefault("runtime_evidence", True)
            metadata.setdefault("tool_result_evidence", True)

        metadata = self._stamp_welfare_context(metadata)
        metadata = await asyncio.to_thread(_stamp_felt, metadata)
        welfare_block = self._welfare_should_block_write(metadata)
        if welfare_block:
            logger.info("MemoryFacade: welfare blocked commit_interaction: %s", welfare_block)
            return None
        
        # Extract and track entity mentions for specificity in later recall
        combined_text = f"{context} {action} {outcome}"
        self._extract_and_track_entity_mentions(combined_text, metadata)
        
        # Detect relational/bonding significance and boost importance to prevent loss
        relational_multiplier = self._detect_relational_significance(context, action, outcome)
        if relational_multiplier > 1.0:
            # This is a relational/bonding conversation - boost its importance
            importance = min(1.0, importance * relational_multiplier)
            metadata["relational_bonding"] = True
            metadata["identity_relevant"] = True  # Protect from trimming
            logger.info(f"Relational conversation detected (multiplier={relational_multiplier:.2f}, importance={importance:.2f})")
        
        # CRITICAL: Relational conversations bypass deferral to prevent bonding memory loss
        should_skip_deferral = relational_multiplier > 1.0
        
        if self._unity_requires_write_deferral(metadata) and not should_skip_deferral:
            logger.info("MemoryFacade: deferring interaction commit under low-unity draft conflict.")
            return None
        
        if should_skip_deferral and self._unity_requires_write_deferral(metadata):
            logger.info("MemoryFacade: BYPASSING deferral for relational conversation (bonding memory protection)")
        
        importance = self._episodic_priority(float(importance or 0.0))
        resolved_source = self._resolve_memory_write_source(metadata)
        governance_decision = None
        try:
            from core.constitution import get_constitutional_core, unpack_governance_result
            from core.container import ServiceContainer

            approved, reason, governance_decision = unpack_governance_result(
                await get_constitutional_core(self._orchestrator).approve_memory_write(
                    memory_type="interaction_commit",
                    content=f"{context[:160]} -> {action[:80]} -> {outcome[:160]}",
                    # The authority source names the code producer, while the
                    # original user-facing ingress remains evidence in the
                    # bound metadata. A caller-controlled origin string must
                    # not be able to impersonate the continuity producer.
                    source="memory_facade",
                    importance=max(0.0, min(1.0, float(importance or 0.0))),
                    metadata={
                        **dict(metadata or {}),
                        "success": bool(success),
                        "request_origin": resolved_source,
                    },
                    return_decision=True,
                )
            )
            if not approved:
                logger.info("MemoryFacade: deferring interaction commit: %s", reason)
                return None
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('memory_facade', exc)
            logger.debug("MemoryFacade constitutional gate skipped: %s", exc)
            runtime_live = bool(
                getattr(ServiceContainer, "_registration_locked", False)
                or ServiceContainer.has("executive_core")
                or ServiceContainer.has("aura_kernel")
                or ServiceContainer.has("kernel_interface")
            )
            if runtime_live:
                logger.warning("MemoryFacade interaction commit blocked: constitutional gate unavailable")
                return None

        async def _commit_interaction_effects() -> Any | None:
            if _writes_go_through_the_gateway():
                payload = {
                    **(metadata or {}), "context": context, "action": action,
                    "outcome": outcome, "success": success,
                    "emotional_valence": emotional_valence, "importance": importance,
                }
                result = await _write_committed_memory(
                    f"Interaction: {context} -> {action} -> {outcome}", payload, cause=_INTERACTION_WRITE_CAUSE,
                )
                return result.get("record_id")

            # 1. Record as Episode
            episode_id = None
            if self.episodic:
                try:
                    episode_id = await self.episodic.record_episode_async(
                        context=context,
                        action=action,
                        outcome=outcome,
                        success=success,
                        emotional_valence=emotional_valence,
                        importance=importance,
                        source=resolved_source,
                        metadata=metadata,
                    )
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation('memory_facade', e)
                    logger.error("Failed to record episode: %s", e)

            semantic_target = self.semantic if self.semantic is not None else self.vector
            semantic_write_ok = False
            if semantic_target and self._should_store_semantic_interaction(
                metadata=metadata,
                success=success,
                importance=importance,
                action=action,
            ):
                semantic_text = self._build_semantic_interaction_text(
                    context=context,
                    action=action,
                    outcome=outcome,
                    metadata=metadata,
                )
                semantic_metadata = {
                    "episode_id": episode_id,
                    "success": success,
                    "importance": importance,
                    "memory_type": "interaction_semantic",
                    **dict(metadata or {}),
                }
                try:
                    if hasattr(semantic_target, "remember"):
                        await self._call_maybe_async(semantic_target.remember, semantic_text, semantic_metadata)
                    elif hasattr(semantic_target, "add_memory"):
                        await self._call_maybe_async(semantic_target.add_memory, semantic_text, semantic_metadata)
                    elif hasattr(semantic_target, "index"):
                        await self._call_maybe_async(semantic_target.index, semantic_text, semantic_metadata)
                    semantic_write_ok = True
                except (RuntimeError, AttributeError, TypeError) as e:
                    record_degradation('memory_facade', e)
                    logger.error("Failed to update semantic memory: %s", e)

            # 2. Update Vector Memory if important
            if self.vector and (importance > 0.7 or success is False) and (
                self.vector is not semantic_target or not semantic_write_ok
            ):
                try:
                    await self._call_maybe_async(
                        self.vector.add_memory,
                        content=f"Interaction: {context} -> {action} -> {outcome}",
                        metadata={
                            "episode_id": episode_id,
                            "success": success,
                            "importance": importance,
                            **metadata
                        }
                    )
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation('memory_facade', e)
                    logger.error("Failed to update vector memory: %s", e)

            if self.ledger and hasattr(self.ledger, "log_interaction"):
                try:
                    await self._call_maybe_async(
                        self.ledger.log_interaction,
                        action,
                        outcome,
                        success,
                    )
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation('memory_facade', e)
                    logger.debug("Failed to update knowledge ledger: %s", e)

            return episode_id

        if governance_decision is not None:
            from core.governance_context import governed_scope

            async with governed_scope(governance_decision):
                committed = await _commit_interaction_effects()
        else:
            committed = await _commit_interaction_effects()
        if committed:
            self._last_commit_time = datetime.now()
        return committed

    @classmethod
    def _gateway_interactions(
        cls, limit: int, *, query: str | None = None,
        times: tuple[tuple[float, float], ...] | None = None,
        admits_episode: Callable[[Episode], bool] | None = None,
    ) -> list[Episode]:
        """Project committed interaction receipts into episodes in the current recall scope."""
        return [episode for _, episode in cls._gateway_interaction_matches(
            limit, query=query, times=times, admits_episode=admits_episode,
        )]

    @classmethod
    def _gateway_interaction_matches(
        cls, limit: int, *, query: str | None = None, cues: frozenset[str] | None = None,
        admits_episode: Callable[[Episode], bool] | None = None,
        times: tuple[tuple[float, float], ...] | None = None,
    ) -> Iterator[tuple[float, Episode]]:
        """Admit canonical and caller-visible episodes before cutting the ranked set."""
        if limit <= 0:
            return
        if times is None:
            try:
                times = times_not_to_be_read()
            except CannotTellError:
                return
        from pydantic import ValidationError

        from core.memory.episodic_memory import Episode
        from core.memory.gateway_record_index import get_gateway_record_index
        from core.memory.memory_write_gateway import get_memory_write_gateway

        def admits(content: str, metadata: Mapping[str, Any]) -> bool:
            return (
                cls.recall_visible_in_scope(metadata)
                and not _probe_harness_reason(content, metadata)
                and all(isinstance(metadata.get(key), str) for key in ("context", "action", "outcome"))
            )

        def project(entry: GatewayRecordEntry) -> Episode | None:
            if not entry.receipt_id:
                return None
            metadata = entry.metadata
            try:
                return Episode(
                    episode_id=entry.memory_id, timestamp=entry.written_at,
                    context=metadata["context"], action=metadata["action"], outcome=metadata["outcome"],
                    success=metadata.get("success", True), importance=metadata.get("importance", 0.5),
                    emotional_valence=metadata.get("emotional_valence", 0.0),
                    source=str(metadata.get("source") or "memory_write_gateway"),
                    source_ref=f"memory:{entry.memory_id}",
                    source_metadata={**metadata, "memory_write_receipt_id": entry.receipt_id},
                    source_session_id=str(metadata.get("session_id") or ""),
                    source_exchange_id=str(metadata.get("exchange_id") or ""),
                )
            except ValidationError as exc:
                record_degradation("memory_facade", exc, action="omitted an unreadable interaction from episodic recall")
                return None

        def admits_record(entry: GatewayRecordEntry) -> bool:
            episode = project(entry)
            return episode is not None and (admits_episode is None or admits_episode(episode))

        index = get_gateway_record_index(Path(get_memory_write_gateway().root))
        if cues is not None:
            entries = index.associated(cues, admits=admits, cause=_INTERACTION_WRITE_CAUSE, times=times)
        elif query is None:
            recent = index.recent_matching(limit, admits=admits, cause=_INTERACTION_WRITE_CAUSE, times=times,
                                           admits_record=admits_record)
            entries = ((0.0, entry) for entry in recent)
        else:
            entries = index.search_all_retained(query, limit, admits=admits, cause=_INTERACTION_WRITE_CAUSE,
                                                times=times, admits_record=admits_record)
        count = 0
        for score, entry in entries:
            if (episode := project(entry)) is None:
                continue
            if cues is not None and admits_episode is not None and not admits_episode(episode):
                continue
            yield score, episode
            count += 1
            if count >= limit:
                break

    @classmethod
    def recall_visible_in_scope(cls, metadata: Mapping[str, Any], scope: SharedPastScope | None = None) -> bool:
        """Use the authenticated transcript for both ranking and final delivery."""
        if scope is None:
            scope = current_shared_past_scope()
        if scope is None or not scope.principal_id or not scope.principal_surface:
            return cls._memory_visible_to_principal(metadata, principal_id="", principal_surface="", shared_only=True)
        return (cls._memory_visible_to_principal(metadata, principal_id=scope.principal_id,
                                                  principal_surface=scope.principal_surface)
                and recall_matches_transcript(metadata, scope.session_id, desktop_host=scope.desktop_host))

    @classmethod
    def episode_recall_metadata(cls, episode: Any) -> dict[str, Any]:
        if isinstance(episode, Mapping):
            fields = episode.get
            raw = episode.get("source_metadata") or episode.get("metadata")
        else:
            def fields(name: str, default: Any = None) -> Any:
                return getattr(episode, name, default)

            raw = fields("source_metadata")
        metadata = dict(cls._safe_metadata(raw))
        metadata.setdefault("source", fields("source", "episodic_memory"))
        metadata.setdefault("memory_type", "episode")
        metadata.update({
            "timestamp": fields("timestamp", metadata.get("timestamp")),
            "session_id": fields("source_session_id") or metadata.get("session_id", ""),
            "exchange_id": fields("source_exchange_id") or metadata.get("exchange_id", ""),
            "source_ref": fields("source_ref") or metadata.get("source_ref", ""),
        })
        if (fields("is_dialogue") or metadata["exchange_id"]
                or str(fields("action") or "").strip().lower().startswith("conversation")):
            metadata["conversation_turn"] = True
        return metadata

    @staticmethod
    def _interaction_time(episode: Any) -> float:
        raw = episode.get("timestamp") if isinstance(episode, dict) else getattr(episode, "timestamp", None)
        try:
            timestamp = float(raw or 0.0)
            return timestamp if isfinite(timestamp) else 0.0
        except (TypeError, ValueError, OverflowError):
            return 0.0

    async def get_hot_memory(self, limit: int = 5) -> dict[str, Any]:
        """Retrieve recent interaction history and context for active thought."""
        hot = {
            "recent_episodes": [],
            "current_goals": [],
            "short_term": {}
        }
        
        limit = self._normalize_search_limit(limit)
        recent = []
        try:
            times = await asyncio.to_thread(times_not_to_be_read)
        except CannotTellError:
            return hot
        try:
            gateway = await asyncio.to_thread(self._gateway_interactions, limit, times=times)
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("memory_facade", exc, action="continued recent recall without the gateway index")
            gateway = []
        if self.episodic:
            try:
                peek = getattr(self.episodic, "_peek_recent", None)
                cap = self.candidate_pool(limit)
                candidates = (await asyncio.to_thread(peek, cap) if callable(peek)
                              else await self.episodic.recall_recent_async(limit=cap))
                for episode in candidates:
                    metadata = (episode.get("source_metadata") or episode.get("metadata")
                                if isinstance(episode, dict) else getattr(episode, "source_metadata", None))
                    metadata = self._safe_metadata(metadata)
                    session = (episode.get("source_session_id") if isinstance(episode, dict)
                               else getattr(episode, "source_session_id", ""))
                    if session:
                        metadata = {**metadata, "session_id": session, "conversation_turn": True}
                    action = episode.get("action") if isinstance(episode, dict) else getattr(episode, "action", None)
                    if action == "conversation_reply":
                        metadata = {**metadata, "conversation_turn": True}
                    if self.recall_visible_in_scope(metadata) and (
                        not times or may_be_read_during(self._interaction_time(episode), times)
                    ):
                        recent.append(episode)
            except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
                record_degradation("memory_facade", exc, action="continued recent recall without the episode store")
        episodes = sorted([*gateway, *recent], key=self._interaction_time, reverse=True)
        hot["recent_episodes"] = episodes[:limit]

        if self.goals:
            try:
                hot["current_goals"] = await self.goals.get_active_goals_async()
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('memory_facade', e)
                logger.debug("Failed to get active goals: %s", e)

        if self.short_term:
            hot["short_term"] = self.short_term.get_context()

        return hot

    async def search(
        self,
        query: str,
        limit: int | None = 5,
        *,
        top_k: int | None = None,
        principal_id: str = "",
        principal_surface: str = "",
        shared_only: bool = False,
        conversation_session_id: str = "",
        desktop_transcript_host: str | None = None,
        **_: Any,
    ) -> list[Any]:
        """Search memory systems with the caller's personal-recall boundary."""
        limit = self._normalize_search_limit(limit, top_k=top_k)
        try:
            times = await asyncio.to_thread(times_not_to_be_read)
        except CannotTellError:
            return []
        bound_scope = current_shared_past_scope()
        scoped = bound_scope is not None or shared_only or bool(principal_id and principal_surface) or bool(conversation_session_id)
        # Legacy backends without a scoped read contract still need a
        # bounded candidate pool before the final custody filter.
        backend_limit = self.candidate_pool(limit) if scoped else limit
        results: list[dict[str, Any]] = []
        seen: set[str] = set()

        def admitted(content: str, metadata: Mapping[str, Any]) -> bool:
            # The same scope governs candidate ranking and final recall.
            return (
                (bound_scope is None or self.recall_visible_in_scope(metadata, bound_scope))
                and self._memory_visible_to_principal(
                    metadata, principal_id=principal_id, principal_surface=principal_surface, shared_only=shared_only,
                )
                and recall_matches_transcript(metadata, conversation_session_id, desktop_host=desktop_transcript_host)
                and not _probe_harness_reason(content, metadata)
                and _readable_memory(metadata, times)
            )

        def _append(item: Any) -> None:
            if isinstance(item, dict):
                content = str(item.get("content") or item.get("text") or "").strip()
                metadata = self._safe_metadata(item.get("metadata"))
                normalized = self._normalize_memory_result(
                    content=content,
                    metadata=metadata,
                    memory_id=str(item.get("id", "") or ""),
                    score=item.get("score"),
                )
            else:
                normalized = self._normalize_memory_result(content=str(item or "").strip())

            metadata = self._safe_metadata(normalized.get("metadata"))
            if not admitted(normalized["content"], metadata):
                return
            key = f"{normalized.get('id', '')}::{normalized['content']}".lower()
            if not normalized["content"] or key in seen:
                return
            seen.add(key)
            results.append(normalized)
        
        # 1. Vector stores
        if self.vector:
            try:
                search_admitted = getattr(self.vector, "search_admitted", None)
                search_method = (search_admitted or getattr(self.vector, "search_memories", None)
                                 or getattr(self.vector, "search_similar", None) or getattr(self.vector, "search", None))
                if callable(search_method):
                    def admitted_vector(content: str, metadata: Mapping[str, Any]) -> bool:
                        return (metadata.get("type") != "episode" or not metadata.get("episode_id")) and admitted(
                            content, metadata,
                        )

                    options = ({"limit": limit, "admits": admitted_vector} if callable(search_admitted)
                               else {"limit": backend_limit})
                    for item in await self._call_maybe_async(search_method, query, **options) or ():
                        # Episodes are retrieved through their owner below.
                        # A vector is only a candidate and may outlive a revision.
                        metadata = self._safe_metadata(item.get("metadata")) if isinstance(item, dict) else {}
                        if metadata.get("type") != "episode" or not metadata.get("episode_id"):
                            _append(item)
            except (RuntimeError, AttributeError, TypeError) as e:
                record_degradation('memory_facade', e)
                logger.debug("Vector search failed: %s", e)

        # 2. Semantic Graph
        if self.graph:
            try:
                search_method = self.graph.search_knowledge if hasattr(self.graph, "search_knowledge") else None
                if search_method is not None:
                    for item in list(
                        await self._call_maybe_async(
                            search_method,
                            query,
                            limit=backend_limit,
                        )
                        or []
                    ):
                        _append(item)
            except (RuntimeError, AttributeError, TypeError) as e:
                record_degradation('memory_facade', e)
                logger.debug("Graph search failed: %s", e)

        # 3. Strict-runtime gateway records
        gateway_results = await self._search_gateway_records(query, limit=backend_limit, admits=admitted, times=times)
        gateway_ids = {item["id"] for item in gateway_results}
        for item in gateway_results:
            _append(item)

        # Direct episodic recall also serves quick chat through this facade.
        # Pass it through the same principal filter and verification as every
        # other backend; historical revisions must not reappear as current.
        recall = getattr(self.episodic, "recall_similar_async", None)
        scoped_recall = getattr(self.episodic, "recall_similar_admitted_async", None)

        def admitted_episode(episode: Any) -> bool:
            return (
                getattr(episode, "source_authoritative", True) and not getattr(episode, "superseded_at", 0)
                and admitted(getattr(episode, "full_description", ""), self.episode_recall_metadata(episode))
            )

        if callable(scoped_recall) or callable(recall):
            try:
                episodes = (await scoped_recall(query, limit, admitted_episode) if callable(scoped_recall)
                            else await self._call_maybe_async(recall, query, limit=backend_limit))
                for episode in episodes or []:
                    if not admitted_episode(episode):
                        continue
                    metadata = self.episode_recall_metadata(episode)
                    episode_id = getattr(episode, "episode_id", "")
                    if (episode_id in gateway_ids and metadata.get("memory_write_receipt_id")
                            and metadata.get("source_ref") == f"memory:{episode_id}"):
                        continue
                    _append({
                        "id": episode_id,
                        "content": getattr(episode, "full_description", ""),
                        "metadata": metadata,
                    })
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("memory_facade", exc, action="searched other stores without episodic recall")

        search_archive = getattr(self.cold, "search_admitted", None)
        if callable(search_archive) and len(results) < limit and query.strip():
            def admits_archive(content: str, metadata: Mapping[str, Any]) -> bool:
                return (admitted(content, metadata)
                        and (bound_scope is not None or bool(principal_id and principal_surface)
                             or self.recall_visible_in_scope(metadata)))

            try:
                for item in await self._call_maybe_async(search_archive, query, limit, admits=admits_archive) or ():
                    _append(item)
            except (RuntimeError, TypeError, ValueError, OSError, sqlite3.Error) as exc:
                record_degradation("memory_facade", exc, action="returned recalled evidence without the archive")

        verified_results: list[dict[str, Any]] = []
        for order, item in enumerate(results):
            try:
                normalized = await self._verify_memory_result(item)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('memory_facade', e)
                logger.debug("Memory live verification failed: %s", e)
                normalized = dict(item)
                metadata = dict(self._safe_metadata(normalized.get("metadata")))
                for key in ("verification_evidence", "resolved_path", "source_reference"):
                    metadata.pop(key, None)
                metadata["verification_state"] = "unverified"
                normalized["metadata"] = metadata
            normalized["_retrieval_order"] = order
            verified_results.append(normalized)

        verified_results.sort(
            key=lambda item: (
                self.VERIFICATION_PRIORITY.get(
                    str(item.get("metadata", {}).get("verification_state", "not_applicable")),
                    2,
                ),
                item.get("_retrieval_order", 0),
            )
        )
        for item in verified_results:
            item.pop("_retrieval_order", None)

        delivered = verified_results[:limit]
        # Conceptual gravitation feed: memories surfaced TOGETHER in one
        # retrieval co-occurred in the same cognitive moment — that is the
        # co-access event the gravitation engine consolidates on during dream
        # cycles. (July 2026 review: the engine existed with no feeder and no
        # consolidation caller — it collected nothing and nudged never.)
        try:
            if len(delivered) >= 2:
                from core.runtime.service_access import optional_service

                gravitation = optional_service("conceptual_gravitation", default=None)
                if gravitation is not None:
                    for item in delivered:
                        memory_id = str(item.get("id") or "").strip()
                        if memory_id:
                            gravitation.record_recall(memory_id)
                    gravitation.end_turn()
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "memory_facade",
                exc,
                action="search returned without gravitation co-access feed",
                severity="debug",
            )
        return delivered

    def search_sync(
        self,
        query: str,
        limit: int | None = 5,
        *,
        top_k: int | None = None,
        **_: Any,
    ) -> list[Any]:
        """Synchronous recall for callers running off the event loop."""
        try:
            times = times_not_to_be_read()
        except CannotTellError:
            return []
        limit = self._normalize_search_limit(limit, top_k=top_k)
        filter_key, filter_value, semantic_query = self._parse_memory_query(query)
        results: list[dict[str, Any]] = []
        seen: set[str] = set()

        def admitted(_content: str, metadata: Mapping[str, Any]) -> bool:
            return self.recall_visible_in_scope(metadata) and _readable_memory(metadata, times)

        def _append(item: Any) -> None:
            if isinstance(item, dict):
                content = str(item.get("content") or item.get("text") or "").strip()
                metadata = self._safe_metadata(item.get("metadata"))
                normalized = self._normalize_memory_result(
                    content=content,
                    metadata=metadata,
                    memory_id=str(item.get("id", "") or ""),
                    score=item.get("score"),
                )
            else:
                normalized = self._normalize_memory_result(content=str(item or "").strip())
            if not admitted(normalized["content"], self._safe_metadata(normalized.get("metadata"))):
                return
            key = f"{normalized.get('id', '')}::{normalized['content']}".lower()
            if not normalized["content"] or key in seen:
                return
            seen.add(key)
            results.append(normalized)

        try:
            for item in self._query_vector_memory_sync(
                semantic_query,
                filter_key=filter_key,
                filter_value=filter_value,
                limit=limit,
                admits=admitted,
            ):
                metadata = self._safe_metadata(item.get("metadata")) if isinstance(item, dict) else {}
                if metadata.get("type") != "episode" or not metadata.get("episode_id"):
                    _append(item)
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("memory_facade.search_sync", exc)
            logger.debug("Synchronous vector recall failed: %s", exc)

        try:
            for item in self._search_gateway_records_sync(query, limit=limit, admits=admitted, times=times):
                _append(item)
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("memory_facade.search_sync", exc)
            logger.debug("Synchronous gateway recall failed: %s", exc)

        return results[:limit]

    async def search_memories(
        self,
        query: str,
        limit: int | None = 5,
        *,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        """Wrapper for search() to support legacy compatibility."""
        return await self.search(query, limit=limit, top_k=top_k, **kwargs)

    async def retrieve_unified_context(
        self,
        query: str,
        limit: int | None = 5,
        *,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        """Wrapper for search() to support unified context retrieval."""
        return await self.search(query, limit=limit, top_k=top_k, **kwargs)

    async def add_memory(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Compatibility API for legacy callers expecting async long-term memory writes."""
        return (await self.add_memory_result(text, metadata))["ok"]

    async def add_memory_result(self, text: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return the result from this write to the operation that requested it."""
        try:
            result = await self._add_memory_result(text, metadata)
        except RuntimeError as exc:
            self._last_add_memory_status = {"ok": False, "reason": f"write_error:{type(exc.__cause__ or exc).__name__}"}
            raise
        self._last_add_memory_status = dict(result)
        return result

    async def _add_memory_result(self, text: str, metadata: dict[str, Any] | None) -> dict[str, Any]:
        payload = self._merge_unity_metadata(metadata)
        scope = current_shared_past_scope()
        if scope is not None and (payload.get("conversation_turn") or payload.get("conversation_lane")):
            payload.update(
                principal_id=scope.principal_id, principal_surface=scope.principal_surface,
                session_id=scope.session_id,
            )

        payload = self._stamp_welfare_context(payload)
        payload = await asyncio.to_thread(_stamp_felt, payload)
        welfare_block = self._welfare_should_block_write(payload)
        if welfare_block:
            logger.info("MemoryFacade: welfare blocked add_memory: %s", welfare_block)
            return {"ok": False, "reason": f"welfare_block:{welfare_block}"}

        probe_reason = _probe_harness_reason(text, payload)
        if probe_reason:
            logger.info(
                "MemoryFacade: refused probe-harness content for long-term memory (%s).",
                probe_reason,
            )
            return {"ok": False, "reason": f"probe_hygiene:{probe_reason}"}
        
        # Extract and track entity mentions for specificity in later recall
        self._extract_and_track_entity_mentions(text, payload)
        
        # Detect relational/bonding significance and boost importance to prevent loss
        importance = float(payload.get("importance", 0.5) or 0.5)
        relational_multiplier = self._detect_relational_significance("", text, "")
        if relational_multiplier > 1.0:
            # This is a relational/bonding memory - boost its importance
            importance = min(1.0, importance * relational_multiplier)
            payload["relational_bonding"] = True
            payload["identity_relevant"] = True  # Protect from trimming
            logger.info(f"Relational memory detected (multiplier={relational_multiplier:.2f}, importance={importance:.2f})")
        
        # Provenance envelope: every memory write gets stamped with
        # source / confidence / identity_relevant / contested so downstream
        # readers can distinguish memory from inference / fantasy.
        try:
            from core.memory.provenance import wrap as _provenance_wrap
            _stamped = _provenance_wrap(
                text,
                source=str(payload.get("provenance_source") or payload.get("source") or "self_inferred"),
                confidence=payload.get("confidence"),
                identity_relevant=bool(payload.get("identity_relevant", False)),
                contested=bool(payload.get("contested", False)),
            )
            payload["provenance"] = {
                "record_id": _stamped.provenance.record_id,
                "when_created": _stamped.provenance.when_created,
                "source": _stamped.provenance.source,
                "confidence": _stamped.provenance.confidence,
                "contested": _stamped.provenance.contested,
                "identity_relevant": _stamped.provenance.identity_relevant,
                "schema_version": _stamped.provenance.schema_version,
            }
        except (ImportError, AttributeError, RuntimeError) as _prov_exc:
            record_degradation('memory_facade', _prov_exc)
            logger.debug("provenance stamp skipped: %s", _prov_exc)
        resolved_source = self._resolve_memory_write_source(payload)
        governance_decision = None

        if self._unity_requires_write_deferral(payload):
            logger.info("MemoryFacade add_memory deferred under low-unity draft conflict.")
            return {"ok": False, "reason": "unity_memory_defer"}

        try:
            from core.constitution import get_constitutional_core, unpack_governance_result
            from core.container import ServiceContainer

            approved, reason, governance_decision = unpack_governance_result(
                await get_constitutional_core(self._orchestrator).approve_memory_write(
                    memory_type="facade_add_memory",
                    content=text,
                    source=resolved_source,
                    importance=max(0.0, min(1.0, importance)),
                    metadata=payload,
                    return_decision=True,
                )
            )
            if not approved:
                if self._should_degrade_add_memory_block(reason, payload, source=resolved_source):
                    logger.info(
                        "MemoryFacade add_memory: degrading governance block for legacy local write (%s).",
                        reason,
                    )
                    governance_decision = None
                else:
                    logger.warning("MemoryFacade add_memory blocked: %s", reason)
                    return {"ok": False, "reason": str(reason or "write_rejected")}
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('memory_facade', exc)
            logger.debug("MemoryFacade add_memory constitutional gate skipped: %s", exc)
            runtime_live = bool(
                getattr(ServiceContainer, "_registration_locked", False)
                or ServiceContainer.has("executive_core")
                or ServiceContainer.has("aura_kernel")
                or ServiceContainer.has("kernel_interface")
            )
            if runtime_live and not self._should_degrade_add_memory_block(
                "constitutional_gate_unavailable",
                payload,
                source=resolved_source,
            ):
                logger.warning("MemoryFacade add_memory blocked: constitutional gate unavailable")
                return {"ok": False, "reason": "constitutional_gate_unavailable"}

        async def _perform_add_memory() -> dict[str, Any]:
            if _writes_go_through_the_gateway():
                return await _write_committed_memory(text, payload, cause="memory_facade.add_memory")

            if self.vector and hasattr(self.vector, "add_memory"):
                try:
                    raw_result = await asyncio.to_thread(self.vector.add_memory, text, payload)
                    stored = True if raw_result is None else bool(raw_result)
                    return {"ok": stored, "reason": "stored_via_vector" if stored else "vector_backend_returned_false"}
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation('memory_facade', e)
                    logger.error("MemoryFacade.add_memory via vector failed: %s", e)

            if self.semantic:
                try:
                    for method_name in ("remember", "add_memory"):
                        method = getattr(self.semantic, method_name, None)
                        if callable(method):
                            result = await self._call_maybe_async(method, text, payload)
                            stored = result is None or bool(result)
                            reason = f"stored_via_semantic.{method_name}" if stored else "semantic_backend_returned_false"
                            return {"ok": stored, "reason": reason}
                except (RuntimeError, AttributeError, TypeError) as e:
                    record_degradation('memory_facade', e)
                    logger.error("MemoryFacade.add_memory via semantic failed: %s", e)

            if self.vault and hasattr(self.vault, "add_memory"):
                try:
                    raw_result = await asyncio.to_thread(self.vault.add_memory, text, payload)
                    stored = True if raw_result is None else bool(raw_result)
                    return {"ok": stored, "reason": "stored_via_vault" if stored else "vault_backend_returned_false"}
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    record_degradation('memory_facade', e)
                    logger.error("MemoryFacade.add_memory via vault failed: %s", e)

            if self.cold and hasattr(self.cold, "add_memory"):
                try:
                    stored = await asyncio.to_thread(
                        self.cold.add_memory,
                        text,
                        payload,
                    )
                    return {
                        "ok": bool(stored),
                        "reason": (
                            "stored_via_cold_store"
                            if stored
                            else "cold_store_returned_false"
                        ),
                    }
                except (OSError, RuntimeError, TypeError, ValueError) as e:
                    record_degradation("memory_facade", e)
                    logger.error("MemoryFacade.add_memory via cold store failed: %s", e)

            return {"ok": False, "reason": "no_writable_memory_backend"}

        if governance_decision is not None:
            from core.governance_context import governed_scope

            async with governed_scope(governance_decision):
                return await _perform_add_memory()
        return await _perform_add_memory()

    async def remember(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        **metadata_fields: Any,
    ) -> bool:
        """Canonical compatibility entry point for memory writes.

        Older runtime paths and skills call ``remember()`` while newer paths call
        ``add_memory()``. Keeping this method on the facade ensures those writes
        still pass through the same governance, provenance, unity deferral, and
        backend routing implemented by ``add_memory()``.
        """
        payload = dict(metadata or {})
        payload.update(metadata_fields)
        return await self.add_memory(content, payload)

    async def query_memory(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Read committed and legacy memories within the current recall scope."""
        if limit <= 0:
            return []
        try:
            times = await asyncio.to_thread(times_not_to_be_read)
        except CannotTellError:
            return []
        filter_key, filter_value, semantic_query = self._parse_memory_query(query)

        def admitted(content: str, metadata: Mapping[str, Any]) -> bool:
            return (
                self.recall_visible_in_scope(metadata)
                and not _probe_harness_reason(content, metadata)
                and (not filter_key or str(metadata.get(filter_key, "")).strip() == filter_value)
                and _readable_memory(metadata, times)
            )

        committed = await self._search_gateway_records(
            None if filter_key else semantic_query, limit, admits=admitted, times=times,
        )

        retained: dict[tuple[str, str], dict[str, Any]] = {}

        def retain(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
            # Admission must precede coalescing. A matching ID in a different
            # transcript cannot suppress the admitted version of that record.
            for record in self._filter_vector_records(
                records, filter_key=filter_key, filter_value=filter_value, limit=len(records), admits=admitted,
            ):
                key = str(record.get("id") or ""), str(record.get("content") or record.get("text") or "")
                retained.setdefault(key, record)
            return sorted(retained.values(), key=lambda item: self._interaction_time(item["metadata"]), reverse=True)[:limit]

        result = retain(committed)
        if self.vector:
            try:
                observed = await asyncio.to_thread(
                    self._query_vector_memory_sync,
                    semantic_query or query,
                    filter_key=filter_key,
                    filter_value=filter_value,
                    limit=limit,
                    admits=admitted,
                )
                result = retain(observed)
            except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
                record_degradation("memory_facade", exc)
                logger.error("MemoryFacade.query_memory via vector failed: %s", exc)

        if len(result) < limit and self.semantic and hasattr(self.semantic, "search_memories"):
            try:
                observed = await asyncio.to_thread(
                    self.semantic.search_memories,
                    semantic_query or query,
                    self.candidate_pool(limit),
                )
                result = retain(list(observed or []))
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("memory_facade", exc)
                logger.error("MemoryFacade.query_memory via semantic failed: %s", exc)

        if len(result) < limit and self.cold and hasattr(self.cold, "search"):
            try:
                observed = await asyncio.to_thread(
                    self.cold.search,
                    semantic_query or query,
                    self.candidate_pool(limit),
                )
                result = retain(list(observed or []))
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("memory_facade", exc)
                logger.error("MemoryFacade.query_memory via cold store failed: %s", exc)

        return result

    def log_event(self, event: Any) -> bool:
        """Lightweight event logger (Sync wrapper for fire-and-forget)."""
        if self.episodic:
            try:
                # Use create_task for non-blocking log
                get_task_tracker().create_task(self.episodic.log_event_async(event))
                return True
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('memory_facade', e)
                logger.debug("Sync log_event failed: %s", e)
        return False

    async def wipe(self, verify: bool = False) -> bool:
        """Danger: Clear all memories."""
        if not verify:
            return False
            
        logger.warning("Wiping ALL memories...")
        
        tasks = []
        if self._episodic:
            tasks.append(self._episodic.wipe())
        if self._vector:
            tasks.append(self._vector.wipe())
        if self._graph:
            tasks.append(self._graph.wipe())
        
        if tasks:
            await asyncio.gather(*tasks)
            
        logger.info("✓ Memory wipe complete.")
        return True

    def get_status(self) -> dict[str, Any]:
        """Return a compact sync-friendly status payload for health checks and tests."""
        vault_recovery = getattr(self._vault if self._vault is not None else self._vector, "recovery_status", None)
        return {
            "episodic": self._episodic is not None,
            "semantic": self._semantic is not None,
            "vector": self._vector is not None,
            "ledger": self._ledger is not None,
            "graph": self._graph is not None,
            "short_term": self._short_term is not None,
            "goals": self._goals is not None,
            "vault": self._vault is not None,
            "semantic_vault": vault_recovery() if callable(vault_recovery) else None,
            "cold": self._cold is not None,
            "last_commit": self._last_commit_time.isoformat() if self._last_commit_time else None,
        }

    # ------------------------------------------------------------------
    # Welfare Integration (causal welfare architecture)
    # ------------------------------------------------------------------

    def _stamp_welfare_context(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Stamp available welfare state into memory metadata."""
        payload = metadata if isinstance(metadata, dict) else {}
        existing = self._safe_metadata(payload.get("welfare_context"))
        if existing.get("status") == "ok":
            return payload
        try:
            from core.being.body_state_service import BodyStateService
            from core.being.welfare_state import WelfareState

            welfare = WelfareState.get()
            body_svc = BodyStateService.get()
            body_snap = body_svc.snapshot()

            inputs = welfare.gather_inputs(body=body_snap)
            outputs = welfare.compute(inputs)

            payload["welfare_context"] = {
                "status": "ok",
                "truth_integrity": round(inputs.truth_integrity, 4),
                "memory_coherence": round(inputs.memory_coherence, 4),
                "welfare_score": round(outputs.welfare_score, 4),
                "integrity_guard": round(outputs.integrity_guard, 4),
                "truth_protection": round(outputs.truth_protection, 4),
                "distress": round(outputs.distress, 4),
                "self_report_confidence": round(outputs.self_report_confidence, 4),
                "body_fatigue": round(body_snap.fatigue, 4),
            }
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("memory_facade", exc)
            logger.debug("MemoryFacade: welfare stamp skipped: %s", exc)
            payload.setdefault(
                "welfare_context",
                {
                    "status": "unavailable",
                    "error_type": type(exc).__name__,
                },
            )

        return payload

    def _welfare_should_block_write(self, metadata: dict[str, Any]) -> str | None:
        """Return a welfare block reason, or mark uncertain writes contested."""
        welfare_ctx = self._safe_metadata(metadata.get("welfare_context"))
        if not welfare_ctx:
            return None

        status = str(welfare_ctx.get("status") or "ok").lower()
        if status != "ok":
            metadata["welfare_review_required"] = True
            return None

        integrity_guard = self._metadata_float(welfare_ctx, "integrity_guard", 0.5)
        truth_protection = self._metadata_float(welfare_ctx, "truth_protection", 0.5)
        truth_integrity = self._metadata_float(welfare_ctx, "truth_integrity", 1.0)
        memory_coherence = self._metadata_float(welfare_ctx, "memory_coherence", 1.0)
        is_identity_relevant = bool(metadata.get("identity_relevant", False))
        is_relational = bool(metadata.get("relational_bonding", False))

        if is_identity_relevant or is_relational:
            if (
                integrity_guard > 0.7
                or truth_integrity < 0.55
                or memory_coherence < 0.55
            ):
                metadata["contested"] = True
                metadata["welfare_review_required"] = True

        if integrity_guard >= 0.9:
            return f"integrity_guard_critical={integrity_guard:.3f}"

        if truth_protection >= 0.85 and truth_integrity < 0.35:
            return f"truth_integrity_too_low={truth_integrity:.3f}"

        return None

    @staticmethod
    def _metadata_float(metadata: dict[str, Any], key: str, default: float) -> float:
        try:
            return float(metadata.get(key, default))
        except (TypeError, ValueError):
            return default

    def __repr__(self):
        return f"<MemoryFacade(E:{bool(self._episodic)} S:{bool(self._semantic)})>"


def _stamp_felt(metadata: dict[str, Any]) -> dict[str, Any]:
    """Every write carries the feeling it was made in, where her field stood, and what her last turn was worth.

    See core/memory/felt_at_encoding.py, core/memory/context_at_encoding.py and
    core/memory/worth_at_encoding.py. Module-level since 2026-09-21: the facade
    was one method over its ratchet and this reads nothing of the facade's.
    """
    from core.memory.context_at_encoding import stamp as stamp_context
    from core.memory.felt_at_encoding import stamp_from_repository
    from core.memory.worth_at_encoding import stamp as stamp_worth

    return stamp_worth(stamp_context(stamp_from_repository(metadata)))
