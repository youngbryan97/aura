"""Letting a memory go, and saying how much is left.

Deletion by ID and in bulk, and the counts that make the vault legible from
outside. The mutation lock covers changes to the collection. Durable saves
wait after releasing that lock.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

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
        if not self._ensure_ready():
            raise RuntimeError("black hole vault has no admitted key")
        id_set = {str(memory_id) for memory_id in ids}
        with self._mutation_guard():
            self.memories = [
                m
                for m in self.memories
                if self._memory_id(m) not in id_set and str(m.get("created")) not in id_set
            ]
            self._dirty = True
        self._save_vault()
        logger.info("BlackHoleVault: Deleted %d memories.", len(ids))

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
        with self._mutation_guard():
            deleted = self._delete_memories_locked(ids=ids, filter_metadata=filter_metadata, **kwargs)
        if deleted:
            self._save_vault()
            logger.info("BlackHoleVault: Deleted %d memories via compatibility filter.", deleted)
        return deleted

    def _delete_memories_locked(
        self,
        ids: Optional[List[str]]=None,
        *,
        filter_metadata: Optional[Dict[str, Any]]=None,
        **kwargs: Any,
    ) -> int:
        id_set = {str(memory_id) for memory_id in (ids or []) if str(memory_id)}
        metadata_filters = dict(filter_metadata or {})
        if not id_set and not metadata_filters:
            return 0

        normalized_filters: Dict[str, set[str]] = {}
        for key, raw_value in metadata_filters.items():
            if isinstance(raw_value, (list, tuple, set)):
                values = {str(value) for value in raw_value}
            else:
                values = {str(raw_value)}
            normalized_filters[str(key)] = values

        def _matches(memory: Dict[str, Any]) -> bool:
            if self._memory_id(memory) in id_set or str(memory.get("created")) in id_set:
                return True
            metadata = memory.get("metadata", {}) or {}
            if not isinstance(metadata, dict):
                return False
            return any(
                str(metadata.get(key)) in accepted
                for key, accepted in normalized_filters.items()
            )

        before = len(self.memories)
        self.memories = [memory for memory in self.memories if not _matches(memory)]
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
