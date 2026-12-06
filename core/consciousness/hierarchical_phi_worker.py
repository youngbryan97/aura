"""Process entry point for hierarchical Phi subsystem measurements."""

from dataclasses import asdict
from typing import Any


def measure_subsystem(
    history: list[int], name: str, node_indices: tuple[int, ...],
) -> dict[str, Any] | None:
    from core.consciousness.hierarchical_phi import HierarchicalPhi

    result = HierarchicalPhi._compute_subsystem(history, name, node_indices)
    return asdict(result) if result is not None else None
