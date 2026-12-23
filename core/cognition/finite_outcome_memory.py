"""Reuse verified decision classes without retaining observations or control names."""
from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.cognition.finite_state_abstraction import (
    FiniteObservationWorld,
    FiniteOutcomeSource,
    FiniteStateObservation,
    Outcome,
    _check_outcome_partition,
    _outcome_certificate,
    _outcome_partition,
    _outcome_source_boundaries,
    recheck_finite_outcomes,
)
from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root

_FAMILY = "aura.anonymous_outcome_classes.v1"
_MAX_CLASSES = 128


def _anonymous_source(world: FiniteObservationWorld, proof: Mapping[str, Any]) -> FiniteOutcomeSource | None:
    """Project already checked values onto a smaller graph, then check that graph itself."""
    states = dict(sorted(world.checked().items()))
    partition = _outcome_partition(states)
    rows = _check_outcome_partition(states, partition)
    if len(rows) > _MAX_CLASSES or all(row.terminal is not None for row in rows):
        return None
    compact = {}
    values = {}
    for name, group in partition.items():
        outcome = tuple(proof["outcomes"][proof["class_by_state"][name]])
        if values.setdefault(group, outcome) != outcome:
            raise ValueError("the projection merged conflicting outcomes")
    for group, row in enumerate(rows):
        successors = sorted({partition[target] for target in row.transitions.values()})
        compact[str(group)] = FiniteStateObservation(
            owner=row.owner, terminal=row.terminal, observation="",
            transitions={str(i): str(target) for i, target in enumerate(successors)},
        )
    anonymous = FiniteObservationWorld(states=compact, start=str(partition[world.start]))
    certificate = _outcome_certificate(anonymous, {key: int(key) for key in compact},
                                       [values[i] for i in range(len(rows))])
    if not recheck_finite_outcomes(anonymous, certificate):
        raise ValueError("the anonymous policy did not replay")
    return FiniteOutcomeSource(world=anonymous, receipt=certificate)


def finite_outcome_scope() -> str:
    """Use the authenticated principal and surface of the current conversation."""
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.runtime.chat_delivery_journal import canonical_request_hash

    scope = current_shared_past_scope()
    if scope is None:
        return ""
    if not scope.principal_id or not scope.principal_surface:
        return "unresolved"
    return canonical_request_hash({"surface": scope.principal_surface, "principal": scope.principal_id})


class FiniteOutcomeMemory:
    """One worker's access to a bounded, shared library. No effect or execution authority."""

    def __init__(self, path: Path | None = None, *, scope: str | None = None) -> None:
        self.store = FloorPolicyMemory(path or state_root() / "data" / "finite_outcome_classes.sqlite3")
        scope = os.environ.get("AURA_FINITE_OUTCOME_SCOPE", "") if scope is None else scope
        self._family = f"{_FAMILY}:{scope}" if scope else _FAMILY
        self._retention_allowed = scope != "unresolved"
        self.reused_decisions = 0
        self.rejected = 0
        self.retained = False

    @classmethod
    def for_conversation(cls) -> FiniteOutcomeMemory | None:
        scope = finite_outcome_scope()
        return cls(scope=scope) if scope and scope != "unresolved" else None

    def boundary(self, world: FiniteObservationWorld, partition: Mapping[str, int]) -> dict[int, Outcome]:
        """Recheck sources, match structure, then lift only matching decisions into this task."""
        self.reused_decisions = self.rejected = 0
        self.retained = False
        if not self._retention_allowed:
            return {}
        sources = []
        try:
            for raw in self.store.candidates(self._family):
                try:
                    source = FiniteOutcomeSource.model_validate(raw)
                    if len(source.world.states) > _MAX_CLASSES or not recheck_finite_outcomes(source.world, source.receipt):
                        raise ValueError("invalid retained outcome source")
                except (TypeError, ValueError, RecursionError):
                    self.rejected += 1
                    continue
                sources.append(source)
            if not sources:
                return {}
            matched = _outcome_source_boundaries(world.checked(), sources)
            checked = {}
            decisions = set()
            for name, group in partition.items():
                value = matched.checked_outcomes.get(matched.target_classes[name])
                if value is None:
                    continue
                if checked.setdefault(group, value) != value:
                    raise ValueError("retained outcomes conflict in a target class")
                if world.states[name].transitions:
                    decisions.add(group)
            self.reused_decisions = len(decisions)
            return checked if decisions else {}
        except (OSError, sqlite3.Error, ValueError, RecursionError) as exc:
            record_degradation("finite_outcome_memory", exc, action="computing from current transitions")
            return {}

    def keep(self, world: FiniteObservationWorld, proof: Mapping[str, Any]) -> None:
        if not self._retention_allowed:
            return
        try:
            source = _anonymous_source(world, proof)
            self.retained = source is not None and self.store.keep(self._family, source.model_dump(mode="json"))
        except (OSError, sqlite3.Error, ValueError, RecursionError) as exc:
            record_degradation("finite_outcome_memory", exc, action="returned the checked policy without retaining it")

    def report(self) -> str:
        if not self.reused_decisions:
            return ""
        unit = "class" if self.reused_decisions == 1 else "classes"
        return (f" I reused outcomes for {self.reused_decisions} decision {unit} after matching the available"
                " choices and checking the policy against the current transitions.")
