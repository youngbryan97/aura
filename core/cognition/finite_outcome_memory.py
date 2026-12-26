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
from core.cognition.floor_policy_memory import _MAX_RECIPES, FloorPolicyMemory
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.errors import record_degradation
from core.runtime.state_ownership import state_root

if TYPE_CHECKING:
    from core.cognition.finite_trace_model import StateObservation
    from core.cognition.observed_route_memory import ObservedRouteMemory

_FAMILY = "aura.anonymous_outcome_classes.v1"
_MAX_CLASSES = 128
_MAX_COMPOSED_SOURCES = 8
_MAX_SOURCE_CHECKS = 16


def _decision_signatures(states: Mapping[str, FiniteStateObservation]) -> Counter[tuple]:
    """A cheap necessary test for two decision classes to match."""
    marks = {name: (row.owner, row.terminal if row.terminal is not None else 2)
             for name, row in states.items()}
    return Counter((row.owner, tuple(sorted({marks[name] for name in row.transitions.values()})))
                   for row in states.values() if row.transitions)


def _what_follows(
    states: Mapping[str, FiniteStateObservation], seen: dict[tuple, int], steps: int | None = None,
) -> tuple[dict[str, int], int]:
    """Describe each state by what can follow within the given number of steps.

    With no number given it looks as far as telling the decisions of this world apart takes. ``seen`` numbers what has been met, so two
    worlds read with the same one can be compared. Equal within those steps is necessary for two decisions to match, and the joint
    partition still has to show that they do.
    """
    def told_apart(marks: Mapping[str, int] | None) -> dict[str, int]:
        return {name: seen.setdefault(
            (row.owner, row.terminal, None if marks is None else tuple(sorted({marks[at] for at in row.transitions.values()}))), len(seen))
            for name, row in states.items()}

    marks, looked = told_apart(None), 0
    while looked < (len(states) if steps is None else steps):
        further = told_apart(marks)
        settled = steps is None and len(set(further.values())) == len(set(marks.values()))
        marks, looked = further, looked + 1
        if settled:
            break
    return marks, looked


def _source_order(
    wanted: Counter[int], options: list[tuple[FiniteOutcomeSource, set[int]]],
    check: Callable[[FiniteOutcomeSource, set[int]], set[int]],
) -> None:
    """Rank by potential coverage and retire each class only after a checked match."""
    pending = set(wanted)
    options = list(options)
    contributed = 0
    for _ in range(_MAX_SOURCE_CHECKS):
        if not options or not pending or contributed >= _MAX_COMPOSED_SOURCES:
            break
        source, known = options.pop(max(range(len(options)), key=lambda index: Fraction(
            sum(wanted[mark] for mark in options[index][1] & pending), len(options[index][0].world.states))))
        if not known & pending:
            break
        covered = check(source, pending)
        if covered:
            pending -= covered
            contributed += 1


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
        try:
            states = world.checked()
            seen: dict[tuple, int] = {}
            marks, steps = _what_follows(states, seen)
            wanted = Counter(marks[name] for name, row in states.items() if row.transitions)
            if not wanted:
                return {}
            options: list[tuple[FiniteOutcomeSource, set[int]]] = []

            def compatible(raw: dict[str, Any]) -> bool:
                # This only decides which retained sources are worth checking.
                # The full verifier still runs before using any outcome.
                try:
                    source = FiniteOutcomeSource.model_validate(raw)
                    if len(source.world.states) > _MAX_CLASSES:
                        raise ValueError("invalid retained outcome source")
                    source_states = source.world.checked()
                    local, _ = _what_follows(source_states, seen, steps)
                    known = wanted.keys() & {local[name] for name, row in source_states.items() if row.transitions}
                except (TypeError, ValueError, RecursionError):
                    self.rejected += 1
                    return False
                if known:
                    options.append((source, known))
                return bool(known)

            checked: dict[int, Outcome] = {}
            decisions: set[int] = set()

            def check(source: FiniteOutcomeSource, pending: set[int]) -> set[int]:
                try:
                    matched = _outcome_source_boundaries(states, (source,))
                except (TypeError, ValueError, RecursionError):
                    self.rejected += 1
                    return set()
                admitted = {
                    name: matched.checked_outcomes[group]
                    for name, group in matched.target_classes.items() if group in matched.checked_outcomes
                }
                new = {marks[name] for name in admitted if states[name].transitions} & pending
                if not new:
                    return set()
                for name, value in admitted.items():
                    group = partition[name]
                    if checked.setdefault(group, value) != value:
                        raise ValueError("retained outcomes conflict in a target class")
                    if states[name].transitions:
                        decisions.add(group)
                return new

            for raw in self.store.candidates(self._family):
                compatible(raw)
            self.store.analogues(self._family, self._family, limit=_MAX_RECIPES, compatible=compatible)
            _source_order(wanted, options, check)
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
