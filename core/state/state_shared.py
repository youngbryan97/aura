"""Where her newest state is shared from, and the signature a saved one carries."""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root_override

__all__ = ["get_state_shm_size_bytes", "sign_state_lineage", "state_shm_name"]

logger = logging.getLogger(__name__)


def get_state_shm_size_bytes() -> int:
    """Scale the state SHM segment to the host instead of pinning it at 2MB."""
    override = os.getenv("AURA_STATE_SHM_BYTES")
    if override:
        try:
            return max(2 * 1024 * 1024, int(override))
        except ValueError:
            logger.warning("Invalid AURA_STATE_SHM_BYTES override: %r", override)

    try:
        from core.runtime import resource_psutil as psutil

        total_gb = psutil.virtual_memory().total / float(1024**3)
    # not a failure: a host whose total memory will not read contributes 0 GB, and
    # the sizing below reads that as unknown.
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
        total_gb = 0.0

    if total_gb >= 48:
        return 16 * 1024 * 1024
    if total_gb >= 24:
        return 8 * 1024 * 1024
    return 2 * 1024 * 1024


def state_shm_name() -> str:
    """The shared memory her newest state is read from. A run with a state root of its own has its own."""
    root = state_root_override()
    return f"aura_{hashlib.sha256(root.encode()).hexdigest()[:16]}" if root else "aura_state_shm"


def sign_state_lineage(state: Any) -> None:
    """Extend the entity's signed chain with this state's link to its parent.

    The signature is attached to the state so a committed record carries the
    evidence with it rather than requiring a side lookup, and the chain head
    lives in the entity identity so a tampered historic link breaks every
    signature after it.
    """

    try:
        from core.identity.entity_key import entity_identity

        continuity_hash = ""
        if hasattr(state, "get_continuity_hash"):
            continuity_hash = str(state.get_continuity_hash() or "")
        link = entity_identity().sign_state_link(
            state_id=str(getattr(state, "state_id", "") or ""),
            version=int(getattr(state, "version", 0) or 0),
            parent_state_id=str(getattr(state, "parent_state_id", "") or ""),
            continuity_hash=continuity_hash,
        )
        state.lineage_signature = link.signature
        state.lineage_entity_id = link.entity_id
    except (AttributeError, LookupError, OSError, RuntimeError, TypeError, ValueError, ImportError) as exc:
        record_degradation(
            "state_repository",
            exc,
            action="committed state without a lineage signature",
            severity="warning",
        )
