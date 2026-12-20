import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Optional

from core.governance_context import local_internal_governed_scope
from core.memory import embedding_model, vaults_set_aside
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
_VAULT_REOPEN_INTERVAL_S = 30.0
_VAULT_MAX_REOPEN_INTERVAL_S = 300.0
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


def _file_revision(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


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

    def __init__(self, data_dir: str | None = None, *, verify_only: bool = False):
        self.data_dir = os.path.expanduser(data_dir) if data_dir is not None else str(state_root() / "vault")
        if not verify_only:
            os.makedirs(self.data_dir, exist_ok=True)
        self.memories_file = os.path.join(self.data_dir, "event_horizon.json")
        
        self.horcrux = HorcruxManager(base_dir=os.path.dirname(self.data_dir), **({"read_only": True} if verify_only else {}))
        self.key = ""
        self.memories = []
        self._retention_policy = black_hole_retention_policy()
        self._max_memories = self._retention_policy.max_items
        self._dirty = False
        self._pending_write: Future[None] | None = None
        self._fallback_mode = False
        self._collection = self  # Compatibility surface, not a Chroma collection.
        self._mutation_lock = checked_lock("black_hole_vault.mutation.mutation", reentrant=True)
        self._initialization_lock = checked_lock("black_hole_vault.initialization")
        self._bringing_back: Future[int] | None = None
        self._initialization: Future[bool] | None = None
        self._next_passive_open = 0.0
        self._passive_reopen_interval = _VAULT_REOPEN_INTERVAL_S
        self._initialized = False
        self._init_error: Optional[str] = None
        if not verify_only:
            self._ensure_ready()
        
    async def on_start_async(self):
        """Standard lifecycle hook called by ServiceContainer."""
        await self.initialize()

    async def initialize(self) -> bool:
        """Async initialization for Horcrux and Vault."""
        return await asyncio.to_thread(self._run_initialize_blocking, explicit=True)

    def is_ready(self) -> bool:
        """A read-only probe for the facade and health callers."""
        return bool(self._initialized and self.horcrux.derived_key)

    @property
    def health_item_count(self) -> int | None:
        """Count the loaded records when the vault has an admitted key."""
        return len(self.memories) if self.is_ready() else None

    def recovery_state(self) -> str:
        """Observe current availability without starting a retry or reading protected data."""
        if self.is_ready():
            return "ready"
        if self._initialization is not None:
            return "opening"
        return "unavailable" if self._init_error or self._initialized else "unopened"

    def recovery_status(self) -> dict[str, str]:
        """Report availability and the stage that failed without exposing key or vault data."""
        state = self.recovery_state()
        if state == "unavailable":
            return {"state": state, "failure": self._init_error or "key_unavailable"}
        return {"state": state}

    def _run_initialize_blocking(self, *, explicit: bool = False, join_in_flight: bool = True) -> bool:
        """One initializer owns recovery, without holding a lock during I/O."""
        with self._initialization_lock:
            if self.is_ready():
                return True
            pending = self._initialization
            if pending is None:
                if not explicit and time.monotonic() < self._next_passive_open:
                    return False
                flight: Future[bool] = Future()
                self._initialization = flight
        if pending is not None:
            return pending.result() if join_in_flight else False
        available = False
        try:
            available = asyncio.run(self._open_vault())
        except (*_VAULT_LOAD_ERRORS, AttributeError) as exc:
            self._init_error = self._init_error or "initialization_failed"
            self._fallback_mode = True
            record_degradation("black_hole_vault.load", exc,
                               action="left the encrypted vault in place and blocked new vault writes")
        finally:
            with self._initialization_lock:
                if available:
                    self._next_passive_open = 0.0
                    self._passive_reopen_interval = _VAULT_REOPEN_INTERVAL_S
                else:
                    interval = self._passive_reopen_interval
                    self._next_passive_open = time.monotonic() + interval
                    self._passive_reopen_interval = min(2 * interval, _VAULT_MAX_REOPEN_INTERVAL_S)
                self._initialization = None
            flight.set_result(available)
        if available:
            self._begin_bringing_back()
        return available

    def _begin_bringing_back(self) -> None:
        """Have what earlier vaults of hers held read again, away from whoever waits for this one to open."""
        if any(Path(self.data_dir).glob("event_horizon.json.quarantine-*")):
            submit_blocking_io(self.bring_back_what_was_set_aside, label="black_hole_vault.set_aside")

    def bring_back_what_was_set_aside(self) -> int:
        """Add the records of vaults that were set aside and can be opened now; how many came back."""
        with self._initialization_lock:
            pending = self._bringing_back
            if pending is None:
                flight = self._bringing_back = Future()
        if pending is not None:  # two at once would each add what the other had not added yet
            return pending.result()
        came_back = 0
        try:
            came_back = self._bring_back()
        finally:
            with self._initialization_lock:
                self._bringing_back = None
            flight.set_result(came_back)
        return came_back

    def _bring_back(self) -> int:
        directory = Path(self.data_dir)
        try:
            keys = (*self.horcrux.other_keys(), base64.b64decode(self.key))
            if not self.is_ready() or not vaults_set_aside.to_read(directory, keys):
                return 0
            back, made = vaults_set_aside.what_they_hold(directory, keys, self._snapshot())
            if back:
                with self._mutation_guard():
                    self.memories[:0] = back
                    self._ensure_memory_ids_locked()
                    self._enforce_retention_cap()
                    self._dirty = True
                self._save_vault()
            # Kept after they are saved: cut short between the two, they are read again and only what is missing is added.
            self._persist_encoded_vault(json.dumps(made, indent=1), directory / vaults_set_aside.KEPT)
        except _VAULT_LOAD_ERRORS as exc:
            record_degradation("black_hole_vault.set_aside", exc, severity="warning",
                               action="left the vaults set aside to be read when this one is next opened")
            return 0
        if back:
            logger.info("%d memories came back from vaults set aside when they could not be read.", len(back))
        return len(back)

    def _ensure_ready(self, *, join_in_flight: bool = True) -> bool:
        if self.is_ready():
            return True
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._run_initialize_blocking(join_in_flight=join_in_flight)
        # Async callers use the lifecycle initializer rather than joining a
        # Keychain reader on the application loop.
        return False

    async def _open_vault(
        self, *, verify_only: bool = False, recovery_phrase: str = "", hint_answer: str = "",
    ) -> bool:
        self._initialized = False
        self._init_error = None
        path = Path(self.memories_file)
        try:
            with path.open(encoding="utf-8") as vault_file:
                revision = _file_revision(os.fstat(vault_file.fileno()))
                encrypted = vault_file.read().strip()
        except FileNotFoundError:
            encrypted, revision = None, None
        except (OSError, UnicodeError):
            self._init_error = "storage_unreadable"
            raise
        if verify_only and encrypted is None:
            self._init_error = "snapshot_missing"
            return False

        def require_current_storage() -> None:
            try:
                observed = _file_revision(path.stat())
            except FileNotFoundError:
                observed = None
            except OSError:
                self._init_error = "storage_unreadable"
                raise
            if observed != revision:
                self._init_error = "storage_changed"
                raise OSError("the vault file changed during recovery")

        require_current_storage()
        admitted: list[dict[str, Any]] | None = None

        async def check_key(candidate: bytes) -> bool:
            nonlocal admitted
            if encrypted is None:
                return False
            key = base64.b64encode(candidate).decode("ascii")
            try:
                decoded = decode_payload(encrypted, key, strict=True)
            except BlackHoleDecodeError:
                self._init_error = "existing_payload_unverified"
                return False
            try:
                rows = json.loads(decoded["decoded"])
                if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                    raise ValueError("encrypted vault has an invalid record collection")
            except ValueError:
                self._init_error = "record_collection_invalid"
                raise
            require_current_storage()
            admitted = rows
            return True

        initialized = await self.horcrux.initialize(
            allow_provision=encrypted is None, admit_key=check_key if encrypted is not None else None,
            **({"verify_only": True} if verify_only else {}),
            **({"recovery_phrase": recovery_phrase} if recovery_phrase else {}),
            **({"hint_answer": hint_answer} if hint_answer else {}),
        )
        if not initialized or (encrypted is not None and admitted is None):
            self._init_error = self._init_error or ("existing_payload_unverified" if initialized else "key_unavailable")
            self._fallback_mode = True
            return False
        require_current_storage()
        if verify_only:
            return True
        with self._mutation_guard():
            self.key = self.horcrux.get_key_string()
            self.memories = admitted if admitted is not None else []
            self._ensure_memory_ids_locked()
            self._fallback_mode = False
            self._init_error = None
            self._initialized = True
        return True

    @classmethod
    async def verify_snapshot(
        cls, directory: Path, *, recovery_phrase: str = "", hint_answer: str = "",
    ) -> dict[str, str]:
        """Authenticate a saved vault using normal key custody and return only a disposition."""
        if not (directory / "event_horizon.json").is_file():
            return {"state": "unavailable", "failure": "snapshot_missing"}
        try:
            vault = cls(str(directory), verify_only=True)
        except FileNotFoundError:
            return {"state": "unavailable", "failure": "key_unavailable"}
        try:
            if await vault._open_vault(verify_only=True, recovery_phrase=recovery_phrase, hint_answer=hint_answer):
                return {"state": "verified"}
        except _VAULT_LOAD_ERRORS:
            return {"state": "unavailable", "failure": vault._init_error or "initialization_failed"}
        return {"state": "unavailable", "failure": vault._init_error or "initialization_failed"}
            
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

    def _persist_encoded_vault(self, encoded_payload: str, path: Path | None = None) -> None:
        """Write the vault, or ``path``, which is kept beside it."""
        with local_internal_governed_scope(
            "black_hole_vault.save_vault",
            domain="memory_write",
            receipt_prefix="black-hole-vault-save",
        ):
            get_file_write_gateway().write_text(
                path or self.memories_file,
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
        if not self._ensure_ready():
            raise RuntimeError("black hole vault has no admitted key")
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
        if not self._ensure_ready():
            return False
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
        # A concurrent recovery has custody of the key. Recall can proceed
        # through its other stores while that attempt finishes.
        if limit <= 0 or not self._ensure_ready(join_in_flight=False):
            return []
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









