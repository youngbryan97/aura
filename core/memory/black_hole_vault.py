import asyncio
import hashlib
import json
import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from copy import deepcopy
from types import MappingProxyType
from typing import Any, Dict, List, Optional

from core.governance_context import local_internal_governed_scope
from core.memory import embedding_model
from core.memory.black_hole import BlackHoleDecodeError, decode_payload, encode_payload
from core.memory.horcrux import HorcruxManager
from core.memory.retention_policy import MemoryRetentionPolicy, black_hole_retention_policy
from core.runtime.errors import record_degradation
from core.runtime.executors import submit_blocking_io
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.lockdep import checked_lock
from core.runtime.state_ownership import state_root
from .black_hole_vault_disposal import _LetsMemoriesGo

try:
    from core.memory.rag import compute_term_freq, retrieve_memories, tokenize
except (ImportError, AttributeError, RuntimeError):
    from core.memory.rag import compute_term_freq, tokenize
    def retrieve_memories(query, memories, top_k=5, threshold=0.01, **kwargs):
        return []

logger = logging.getLogger("Aura.BlackHoleVault")

SEMANTIC_DECAY_LAMBDA_PER_DAY = 0.08
_VAULT_WRITE_TIMEOUT_S = 30.0
_VAULT_LOAD_ERRORS = (
    OSError,
    json.JSONDecodeError,
    RuntimeError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

class BlackHoleVault(_LetsMemoriesGo):
    """The central unified interface replacing VectorMemory.

    Search is hybrid semantic + lexical RAG (dense MiniLM cosine blended
    with TF-IDF — see core/memory/rag.py), Horcrux for keys, and Black
    Hole algorithms for storage.
    """

    memory_consolidation_backend = "black_hole_vault"
    collection_name = "black_hole_vault"
    embedding_metric = "cosine"
    embedding_version = "black-hole-tfhash384-v1"
    single_principal_collection = True

    def __init__(self, data_dir: str | None = None):
        self.data_dir = os.path.expanduser(data_dir) if data_dir is not None else str(state_root() / "vault")
        os.makedirs(self.data_dir, exist_ok=True)
        self.memories_file = os.path.join(self.data_dir, "event_horizon.json")
        
        self.horcrux = HorcruxManager(base_dir=os.path.dirname(self.data_dir))
        self.key = "fallback-locked-key"
        self.memories = []
        self._retention_policy = black_hole_retention_policy()
        self._max_memories = self._retention_policy.max_items
        self._dirty = False
        self._pending_write: Future[None] | None = None
        self._fallback_mode = False
        self._collection = self  # Compatibility surface, not a Chroma collection.
        self._mutation_lock = checked_lock("black_hole_vault.mutation.mutation", reentrant=True)
        self._initialized = False
        self._init_error: Optional[str] = None
        self._ensure_ready()
        
    async def on_start_async(self):
        """Standard lifecycle hook called by ServiceContainer."""
        await self.initialize()

    async def initialize(self) -> bool:
        """Async initialization for Horcrux and Vault."""
        if not await self.horcrux.initialize():
            logger.error("Horcrux failed to initialize! Black Hole Vault is locked.")
            return False
            
        self.key = self.horcrux.get_key_string()
        await asyncio.to_thread(self._load_vault)
        self._initialized = True
        self._init_error = None
        return True

    def _run_initialize_blocking(self) -> bool:
        """Run async Horcrux bootstrap from sync callers safely."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return bool(asyncio.run(self.initialize()))

        result: Dict[str, Any] = {}

        def _runner() -> None:
            try:
                result["ok"] = bool(asyncio.run(self.initialize()))
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:  # pragma: no cover - defensive fallback
                result["error"] = exc

        thread = threading.Thread(
            target=_runner,
            name="BlackHoleVaultInit",
            daemon=True,
        )
        thread.start()
        thread.join()

        if "error" in result:
            raise result["error"]
        return bool(result.get("ok"))

    def _ensure_ready(self) -> None:
        if self._initialized and self.horcrux.derived_key:
            return
        if self.horcrux.derived_key:
            self.key = self.horcrux.get_key_string()
            self._initialized = True
            self._init_error = None
            return
        try:
            if not self._run_initialize_blocking():
                self._init_error = "Horcrux initialization returned False"
                logger.warning("BlackHoleVault running in degraded mode: %s", self._init_error)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation('black_hole_vault', exc)
            self._init_error = str(exc)
            logger.warning("BlackHoleVault initialization degraded: %s", exc)
            
    def _load_vault(self):
        if not os.path.exists(self.memories_file):
            self.memories = []
            return
        try:
            with open(self.memories_file, "r", encoding="utf-8") as f:
                encrypted_data = f.read().strip()
            if not encrypted_data:
                self.memories = []
                return
            res = decode_payload(encrypted_data, self.key, strict=True)
            raw_json = res.get("decoded", "")
            self.memories = json.loads(raw_json) if raw_json else []
            self._ensure_memory_ids(persist=True)
        except BlackHoleDecodeError as exc:
            quarantined = self._quarantine_unreadable_vault(reason=type(exc).__name__)
            logger.warning(
                "BlackHoleVault quarantined unreadable encrypted memory file: %s",
                quarantined or "quarantine_failed",
            )
            self._fallback_mode = True
            self.memories = []
        except _VAULT_LOAD_ERRORS as e:
            record_degradation("black_hole_vault.load", e)
            logger.warning("Failed to load vault (falling back to empty): %s", e)
            self._fallback_mode = True
            self.memories = []

    def _quarantine_unreadable_vault(self, *, reason: str) -> str:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = f"{self.memories_file}.quarantine-{stamp}-{reason}"
        target = base
        counter = 1
        while os.path.exists(target):
            counter += 1
            target = f"{base}-{counter}"
        try:
            os.replace(self.memories_file, target)
            return target
        except OSError as exc:
            record_degradation("black_hole_vault.quarantine", exc)
            logger.warning("Failed to quarantine unreadable vault file: %s", exc)
            return ""
            
    def _mutation_guard(self):
        """Return the one lock that owns the in-memory collection."""
        lock = getattr(self, "_mutation_lock", None)
        if lock is None:
            lock = checked_lock("black_hole_vault.mutation.lock", reentrant=True)
            self._mutation_lock = lock
        return lock

    def _snapshot(self) -> list[dict[str, Any]]:
        """Capture record references. Writers replace records and own their nested data."""
        with self._mutation_guard():
            return self.memories.copy()

    def _persist_encoded_vault(self, encoded_payload: str) -> None:
        with local_internal_governed_scope(
            "black_hole_vault.save_vault",
            domain="memory_write",
            receipt_prefix="black-hole-vault-save",
        ):
            get_file_write_gateway().write_text(
                self.memories_file,
                encoded_payload,
                source="black_hole_vault.save_vault",
            )

    def _persist_vault_snapshot(self, memories: list[dict[str, Any]], key: str) -> None:
        encoded = encode_payload(json.dumps(memories), key)["encoded"]
        self._persist_encoded_vault(encoded)

    def _settle_vault_write(self, write: Future[None]) -> None:
        with self._mutation_guard():
            if self._pending_write is write and write.done():
                if write.cancelled() or write.exception() is not None:
                    self._dirty = True
                self._pending_write = None

    def _save_vault(self) -> None:
        """Wait for the caller's snapshot while leaving memory operations free to proceed."""
        self._ensure_ready()
        deadline = time.monotonic() + _VAULT_WRITE_TIMEOUT_S
        while True:
            with self._mutation_guard():
                write = getattr(self, "_pending_write", None)
                newer = self._dirty
                if write is None:
                    if not newer:
                        return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("black hole vault snapshot was not submitted in time")
                    write = submit_blocking_io(
                        self._persist_vault_snapshot, self.memories.copy(), self.key,
                        label="black_hole_vault.save_vault",
                    )
                    self._pending_write = write
                    self._dirty = newer = False
                    write.add_done_callback(self._settle_vault_write)
            try:
                write.result(timeout=max(0.0, deadline - time.monotonic()))
            finally:
                self._settle_vault_write(write)
            if not newer:
                return

    @staticmethod
    def _memory_id(memory: Dict[str, Any]) -> str:
        return str(memory.get("id") or memory.get("created") or "").strip()

    def _ensure_memory_ids(self, *, persist: bool = False) -> bool:
        """Migrate legacy timestamp identities to stable per-record identities."""
        with self._mutation_guard():
            changed = self._ensure_memory_ids_locked()
        if changed and persist:
            self._save_vault()
        return changed

    def _ensure_memory_ids_locked(self) -> bool:
        changed = False
        occupied = {
            str(memory.get("id"))
            for memory in self.memories
            if str(memory.get("id") or "").strip()
        }
        for ordinal, memory in enumerate(self.memories):
            if str(memory.get("id") or "").strip():
                continue
            seed = json.dumps(
                {
                    "created": memory.get("created"),
                    "text": memory.get("text"),
                    "metadata": memory.get("metadata"),
                    "ordinal": ordinal,
                },
                sort_keys=True,
                default=str,
                separators=(",", ":"),
            )
            candidate = f"bhv-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
            suffix = 1
            unique = candidate
            while unique in occupied:
                suffix += 1
                unique = f"{candidate}-{suffix}"
            self.memories[ordinal] = {**memory, "id": unique}
            occupied.add(unique)
            changed = True
        if changed:
            self._dirty = True
        return changed
            
    def add_memory(
        self,
        text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        """Standard interface matching VectorMemory and legacy content= callers."""
        self._ensure_ready()
        if text is None:
            text = kwargs.get("content")
        content = str(text) if text else ""
        if not content.strip():
            return False
        chunks = embedding_model.chunk_for_embedding(content)
        if not chunks:
            return False
        now_ms = int(time.time() * 1000)
        semantic_meta = self._normalize_memory_metadata(deepcopy(metadata or {}))
        records = [
            {
                "id": f"bhv-{uuid.uuid4().hex}",
                "text": chunk,
                "metadata": semantic_meta,
                "vec": compute_term_freq(tokenize(chunk)),
                "created": now_ms,
                "access_count": 0,
            }
            for chunk in chunks
        ]
        with self._mutation_guard():
            self.memories.extend(records)
            self._enforce_retention_cap()
            self._dirty = True
        self._save_vault()
        return True

    def _policy(self) -> MemoryRetentionPolicy:
        policy = getattr(self, "_retention_policy", None)
        if isinstance(policy, MemoryRetentionPolicy):
            return policy
        max_memories = int(getattr(self, "_max_memories", 5000) or 5000)
        return MemoryRetentionPolicy(max_items=max_memories, prune_keep_fraction=0.90, basis="legacy_fallback")

    def _enforce_retention_cap(self) -> None:
        policy = self._policy()
        self._max_memories = policy.max_items
        if len(self.memories) <= policy.max_items:
            return
        keep_count = policy.keep_count(len(self.memories))
        original_count = len(self.memories)
        self.memories = self._select_semantically_important(self.memories, keep_count)
        logger.info(
            "BlackHoleVault retention cap: kept %d of %d memories using %s policy.",
            len(self.memories),
            original_count,
            policy.basis,
        )

    def _normalize_memory_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(metadata or {})
        centrality = max(
            _safe_float(normalized.get("conceptual_centrality")),
            _safe_float(normalized.get("centrality")),
            _safe_float(normalized.get("identity_centrality")),
            1.0 if normalized.get("core_identity") or normalized.get("pinned") else 0.0,
        )
        affect = max(
            _safe_float(normalized.get("affect_intensity")),
            abs(_safe_float(normalized.get("valence"))),
            _safe_float(normalized.get("arousal")) * 0.5,
            _safe_float(normalized.get("importance")),
        )
        normalized["conceptual_centrality"] = max(0.0, min(1.0, centrality))
        normalized["affect_intensity"] = max(0.0, min(1.0, affect))
        return normalized

    def _memory_importance(self, memory: Dict[str, Any], *, now_ms: int | None = None) -> float:
        now_ms = now_ms or int(time.time() * 1000)
        metadata = memory.get("metadata", {}) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        if metadata.get("pinned") or metadata.get("core_identity") or metadata.get("never_prune"):
            return float("inf")
        age_days = max(0.0, (now_ms - _safe_float(memory.get("created"), now_ms)) / 86_400_000.0)
        access_pressure = min(1.0, _safe_float(memory.get("access_count")) / 10.0)
        affective_amplitude = max(
            _safe_float(metadata.get("affect_intensity")),
            _safe_float(metadata.get("importance")),
            access_pressure,
        )
        conceptual_centrality = max(
            _safe_float(metadata.get("conceptual_centrality")),
            _safe_float(metadata.get("centrality")),
            _safe_float(metadata.get("identity_centrality")),
        )
        decayed_amplitude = affective_amplitude * math.exp(-SEMANTIC_DECAY_LAMBDA_PER_DAY * age_days)
        return decayed_amplitude + conceptual_centrality

    def _select_semantically_important(self, memories: List[Dict[str, Any]], keep_count: int) -> List[Dict[str, Any]]:
        now_ms = int(time.time() * 1000)
        return sorted(
            list(memories),
            key=lambda memory: self._memory_importance(memory, now_ms=now_ms),
            reverse=True,
        )[: max(0, keep_count)]
        
    def search_similar(
        self, query: str, limit: int = 5, *, k: int | None = None,
        filter_metadata: Mapping[str, Any] | None = None, **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Honor the requested limit and exact metadata constraints before ranking."""
        constraints = dict(filter_metadata or {})

        def matches(_content: str, metadata: Mapping[str, Any]) -> bool:
            return all(field in metadata and metadata[field] == value for field, value in constraints.items())

        return self.search_admitted(query, limit if k is None else k, admits=matches if constraints else None)

    def search_admitted(
        self, query: str, limit: int, *, admits: Callable[[str, Mapping[str, Any]], bool] | None,
    ) -> List[Dict[str, Any]]:
        """Rank and rehearse only records admitted by the current reader."""
        if limit <= 0:
            return []
        self._ensure_ready()
        snapshot = self._snapshot()
        if admits is not None:
            eligible = []
            for record in snapshot:
                metadata = record.get("metadata", {})
                content = record.get("text")
                if isinstance(content, str) and isinstance(metadata, Mapping) and admits(
                    content, MappingProxyType(metadata),
                ):
                    eligible.append(record)
            snapshot = eligible
        if not snapshot:
            return []
        # Authentication and retention determine what the vault holds.
        # Age and key material cannot make unchanged source text less faithful.
        results = retrieve_memories(query, snapshot, top_k=limit, threshold=0.01)
        candidates = {self._memory_id(result): result for result in results}
        if not candidates:
            return []

        accepted = {}
        pulses = 0
        with self._mutation_guard():
            for index, record in enumerate(self.memories):
                identity = self._memory_id(record)
                result = candidates.get(identity)
                if result is None:
                    continue
                if (record["text"] != result["text"] or record.get("created") != result.get("created")
                        or record.get("metadata") is not result.get("metadata")
                        or record.get("vec") is not result.get("vec")):
                    continue
                previous = record.get("access_count", 0)
                if isinstance(previous, float) and math.isfinite(previous):
                    previous = int(previous)
                count = previous + 1 if isinstance(previous, int) else 1
                self.memories[index] = {**record, "access_count": count}
                self._dirty = True
                accepted[identity] = (record, result["score"])
                pulses += count > 10

        if pulses:
            try:
                from core.container import ServiceContainer

                mycelium = ServiceContainer.get("mycelium", default=None)
                if mycelium:
                    for _ in range(pulses):
                        mycelium.pulse_hypha("memory", "vault", success=True)
            except (ImportError, AttributeError, RuntimeError) as exc:
                record_degradation("black_hole_vault", exc)
                logger.debug("BlackHoleVault access pulse failed: %s", exc)
        presented = []
        for identity in candidates:
            if identity in accepted:
                record, score = accepted[identity]
                metadata = deepcopy(record.get("metadata") or {})
                created = _safe_float(record.get("created"), math.nan)
                if math.isfinite(created) and created > 0:
                    metadata.setdefault("timestamp", created / 1000.0)
                presented.append({"id": identity, "content": record["text"], "metadata": metadata, "score": score})
        return presented

    # --- Legacy Compatibility Aliases ---
    async def index(self, content: str, metadata: Optional[Dict[str, Any]] = None, **kwargs):
        """Async shim for MemoryManager compatibility."""
        import asyncio
        return await asyncio.to_thread(self.add_memory, content, metadata)
        
    def search(self, query: str, limit: int = 5, **kwargs):
        return self.search_similar(query, limit, **kwargs)
        
    def get(self, ids: Optional[List[str]] = None, limit: Optional[int] = None, include: Optional[List[str]] = None, **kwargs) -> Any:
        """Bulk retrieval for ChromaDB compatibility and SemanticDefragmenter support."""
        snapshot = self._snapshot()
        # If a single string is passed as the first positional arg (legacy behavior)
        if isinstance(ids, str) and not limit and not include:
            memory_id = ids
            for m in snapshot:
                if self._memory_id(m) == str(memory_id) or str(m.get("created")) == str(memory_id):
                    return deepcopy(m)
            return None

        # Bulk retrieval logic
        found = []
        if ids:
            id_set = set(str(i) for i in ids)
            found = [
                m
                for m in snapshot
                if self._memory_id(m) in id_set or str(m.get("created")) in id_set
            ]
        else:
            found = snapshot
            
        if isinstance(found, list) and limit:
            sequence = list(found)
            found = sequence[:limit] if ids else sequence[-limit:]
            
        ret: Dict[str, Any] = {
            "ids": [self._memory_id(m) for m in found] if isinstance(found, list) else [],
            "documents": [str(m.get("text", "")) for m in found] if isinstance(found, list) else [],
            "metadatas": [deepcopy(m.get("metadata", {})) for m in found] if isinstance(found, list) else []
        }
        return ret

    def get_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Alias for get() to support various component integrations."""
        return self.get(memory_id)









