"""Reuse verified decision classes without retaining observations or control names."""
from __future__ import annotations

import os
import sqlite3
from collections import Counter
from collections.abc import Callable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root

if TYPE_CHECKING:
    from core.cognition.finite_trace_model import StateObservation
    from core.cognition.observed_route_memory import ObservedRouteMemory

_FAMILY = "aura.anonymous_outcome_classes.v1"
_MAX_CLASSES = 128
_MAX_CANDIDATES = 12
_MAX_COMPOSED_SOURCES = 8


def _decision_signatures(states: Mapping[str, FiniteStateObservation]) -> Counter[tuple]:
    """A cheap necessary test for two decision classes to match."""
    marks = {name: (row.owner, row.terminal if row.terminal is not None else 2)
             for name, row in states.items()}
    return Counter((row.owner, tuple(sorted({marks[name] for name in row.transitions.values()})))
                   for row in states.values() if row.transitions)


def _source_order(
    states: Mapping[str, FiniteStateObservation], sources: list[FiniteOutcomeSource],
) -> list[FiniteOutcomeSource]:
    """Look for more possible target coverage per source class checked.

    Signatures give an upper bound on coverage. Only the joint partition
    and policy verifier can establish that a source class actually applies.
    """
    original = _decision_signatures(states)
    pending = original.copy()
    options = [(source, set(_decision_signatures(source.world.states)) & pending.keys()) for source in sources]
    options = [(source, coverage) for source, coverage in options if coverage]
    chosen = []
    while options and len(chosen) < _MAX_COMPOSED_SOURCES:
        def utility(option: tuple[FiniteOutcomeSource, set[tuple]]) -> tuple[Fraction, Fraction]:
            source, coverage = option
            cost = len(source.world.states)
            return (Fraction(sum(pending[mark] for mark in coverage), cost),
                    Fraction(sum(original[mark] for mark in coverage), cost))

        index = max(range(len(options)), key=lambda index: utility(options[index]))
        source, coverage = options.pop(index)
        chosen.append(source)
        for mark in coverage:
            pending.pop(mark, None)
    return chosen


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

    def routes(
        self, *, instrument: str, goal: str,
        projection: Callable[[StateObservation], str | None] | None = None,
        action_classes: Callable[[StateObservation], Mapping[str, str] | None] | None = None,
        projection_only: bool = False,
    ) -> ObservedRouteMemory | None:
        from core.cognition.observed_route_memory import ObservedRouteMemory

        if not self._retention_allowed or self._family == _FAMILY:
            return None
        return ObservedRouteMemory(
            self.store, self._family, instrument, goal, projection=projection, action_classes=action_classes,
            projection_only=projection_only,
        )

    def boundary(self, world: FiniteObservationWorld, partition: Mapping[str, int]) -> dict[int, Outcome]:
        """Recheck sources, match structure, then lift only matching decisions into this task."""
        self.reused_decisions = self.rejected = 0
        self.retained = False
        if not self._retention_allowed:
            return {}
        sources = []
        try:
            states = world.checked()
            needed = _decision_signatures(states).keys()
            if not needed:
                return {}

            def compatible(raw: dict[str, Any]) -> bool:
                # This test only decides which retained candidates get read.
                # The full verifier still runs before using any outcome.
                try:
                    source = FiniteOutcomeSource.model_validate(raw)
                    return (len(source.world.states) <= _MAX_CLASSES
                            and not needed.isdisjoint(_decision_signatures(source.world.checked())))
                except (TypeError, ValueError, RecursionError):
                    self.rejected += 1
                    return False

            candidates = self.store.candidates(self._family) + self.store.analogues(
                self._family, self._family, limit=_MAX_CANDIDATES, compatible=compatible,
            )
            for raw in candidates:
                try:
                    source = FiniteOutcomeSource.model_validate(raw)
                    if len(source.world.states) > _MAX_CLASSES or not recheck_finite_outcomes(source.world, source.receipt):
                        raise ValueError("invalid retained outcome source")
                except (TypeError, ValueError, RecursionError):
                    self.rejected += 1
                    continue
                sources.append(source)
            chosen = _source_order(states, sources)
            if not chosen:
                return {}
            matched = _outcome_source_boundaries(states, chosen)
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
            if source is not None:
                signatures = _decision_signatures(source.world.states)
                shape = canonical_request_hash(sorted(signatures.items()))
                self.retained = self.store.keep(
                    f"{self._family}:{shape}", source.model_dump(mode="json"), structure=self._family,
                )
        except (OSError, sqlite3.Error, ValueError, RecursionError) as exc:
            record_degradation("finite_outcome_memory", exc, action="returned the checked policy without retaining it")

    def report(self) -> str:
        if not self.reused_decisions:
            return ""
        unit = "class" if self.reused_decisions == 1 else "classes"
        return (f" I reused outcomes for {self.reused_decisions} decision {unit} after matching the available"
                " choices and checking the policy against the current transitions.")
