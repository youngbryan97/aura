"""An observed request that needs more information before it can run."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True, slots=True)
class PendingArguments:
    operation: str
    observed: Mapping[str, Any]
    missing: frozenset[str]
    question: str

    def __post_init__(self) -> None:
        missing = frozenset(self.missing)
        if not self.operation or not self.question or not missing:
            raise ValueError("a pending request must identify an operation and what it needs")
        if self.observed.keys() & missing:
            raise ValueError("an observed input cannot also be missing")
        object.__setattr__(self, "missing", missing)
        object.__setattr__(self, "observed", MappingProxyType(dict(self.observed)))
