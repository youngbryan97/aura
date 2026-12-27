"""Letting a memory go, and saying how much is left.

Deletion by ID and in bulk, and the counts that make the vault legible from
outside. The mutation lock covers changes to the collection. Durable saves
wait after releasing that lock.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .marks_by_a_person import marks_of

logger = logging.getLogger("Aura.BlackHoleVault")


class _LetsMemoriesGo:
    """Lifted whole from BlackHoleVault; see black_hole_vault.py."""

    def count(self) -> int:
        """Return the authoritative number of records in the event horizon."""
        with self._mutation_guard():
            return len(self.memories)

    @property
    def total_mass_kb(self) -> float:
        """Returns the current mass of the vault in KB."""
        snapshot = self._snapshot()
        total_bytes = len(json.dumps(snapshot).encode()) if snapshot else 0
        return round(total_bytes / 1024, 2)

    def clear(self) -> Any:
        """Standard interface: Reset the vault."""
        if not self._ensure_ready():
            raise RuntimeError("black hole vault has no admitted key")
        with self._mutation_guard():
            self.memories = []
            self._dirty = True
        self._save_vault()
        logger.info("BlackHoleVault: Event horizon cleared.")

    def delete(self, ids: List[str]) -> Any:
        """Standard interface: Delete memories by ID."""
        self.delete_memories(ids)

    def delete_memories(
        self,
        ids: Optional[List[str]]=None,
        *,
        filter_metadata: Optional[Dict[str, Any]]=None,
        **kwargs: Any,
    ) -> int:
        """VectorMemory-compatible deletion shim used by episodic pruning."""
        if not self._ensure_ready():
            raise RuntimeError("black hole vault has no admitted key")
        if kwargs:
            raise ValueError("unsupported memory deletion constraints")
        with self._mutation_guard():
            deleted = self._delete_memories_locked(ids=ids, filter_metadata=filter_metadata)
        if deleted:
            self._save_vault()
            logger.info("BlackHoleVault: Deleted %d memories via compatibility filter.", deleted)
        return deleted

    def _delete_memories_locked(
        self,
        ids: Optional[List[str]]=None,
        *,
        filter_metadata: Optional[Dict[str, Any]]=None,
    ) -> int:
        id_set = {str(memory_id) for memory_id in (ids or []) if str(memory_id)}
        metadata_filters = dict(filter_metadata or {})
        if not id_set and not metadata_filters:
            return 0

        normalized_filters = {
            str(key): tuple(value) if isinstance(value, (list, tuple, set)) else (value,)
            for key, value in metadata_filters.items()
        }

        def metadata_matches(memory: Dict[str, Any]) -> bool:
            metadata = memory.get("metadata", {}) or {}
            if "frozen" in marks_of(metadata):
                return False
            return not normalized_filters or isinstance(metadata, dict) and all(
                key in metadata and any(type(metadata[key]) is type(value) and metadata[key] == value for value in choices)
                for key, choices in normalized_filters.items()
            )

        eligible = {index for index, memory in enumerate(self.memories) if metadata_matches(memory)}
        canonical: dict[str, list[int]] = defaultdict(list)
        legacy: dict[str, list[int]] = defaultdict(list)
        if id_set:
            for index, memory in enumerate(self.memories):
                if memory.get("id") and (identity := str(memory["id"])) in id_set:
                    canonical[identity].append(index)
                if memory.get("created") is not None and (identity := str(memory["created"])) in id_set:
                    legacy[identity].append(index)
        addressed = set()
        for identity in id_set:
            candidates = canonical.get(identity) or legacy.get(identity, [])
            matches = eligible.intersection(candidates)
            if len(matches) > 1:
                raise ValueError("memory deletion address identifies more than one record")
            addressed.update(matches)

        deleted_indices = addressed if id_set else eligible
        before = len(self.memories)
        self.memories = [memory for index, memory in enumerate(self.memories) if index not in deleted_indices]
        deleted = before - len(self.memories)
        if deleted:
            self._dirty = True
        return deleted

    def get_stats(self) -> Dict[str, Any]:
        """Standard interface: Return collection statistics."""
        return {
            "total_vectors": self.count(),
            "total_mass_kb": self.total_mass_kb,
            "max_vectors": self._policy().max_items,
            "retention_policy": self._policy().to_dict(),
            "engine": "black_hole_vault",
            "status": "active" if getattr(self, "_initialized", True) else "unavailable",
        }
