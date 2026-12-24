"""Retain a verified path as a proposal for the next resettable experiment.

Only fingerprints are durable. A proposal orders outstanding observations.
It cannot create a transition, close an inventory or supply an action name.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation
from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.runtime.chat_delivery_journal import canonical_request_hash as digest
from core.runtime.errors import record_degradation

_LIMIT = 32


def _reading(state: StateObservation) -> str:
    return digest(state.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class _Route:
    states: tuple[str, ...]
    actions: tuple[str, ...]
    projected: bool


class ObservedRouteMemory:
    """One search, scoped by the host to a principal, instrument and objective."""

    def __init__(
        self, store: FloorPolicyMemory, scope: str, instrument: str, goal: str,
        *, projection: Callable[[StateObservation], str | None] | None = None,
    ) -> None:
        self.store = store
        self.family = digest(["aura.observed_route.v1", scope, instrument, goal])
        self.projection = projection
        self._routes: list[_Route] | None = None
        self._prediction: tuple[_Route, str] | None = None
        self.transferred = 0
        self.proposed = 0
        self._refuted: set[tuple[str, ...]] = set()

    @property
    def refuted(self) -> int:
        return len(self._refuted)

    def _discard(self, route: _Route) -> None:
        # Exact and abstract predictions of one sequence count once.
        assert self._routes is not None
        self._routes.remove(route)
        self._refuted.add(route.actions)

    def _key(self, initial: str) -> str:
        return digest([self.family, initial])

    def _project(self, row: StateObservation) -> str | None:
        if self.projection is None:
            return None
        value = self.projection(row)
        if value is None:
            return None
        return digest([self.family, "projection", row.owner, row.terminal, value])

    def _matches(self, route: _Route, row: StateObservation, expected: str) -> bool:
        return (self._project(row) if route.projected else _reading(row)) == expected

    def keep(self, trace: FiniteTraceSpec, replay: dict[str, Any]) -> bool:
        """Accept the host's fresh goal check only for a path the trace also measured."""
        if (replay.get("status") != "verified" or replay.get("reason") != "goal_confirmed"
                or trace.contradictory_read is not None
                or replay.get("receipt_sha256") != digest({k: v for k, v in replay.items() if k != "receipt_sha256"})):
            return False
        actions, readings = replay["actions"], replay["observations"]
        if not 1 <= len(actions) <= _LIMIT or len(readings) != len(actions) + 1:
            return False
        cursor = trace.start
        classes = []
        for i, value in enumerate(readings):
            row = trace.states.get(cursor)
            if row is None or row.model_dump(mode="json") != value or row.owner != "hers":
                return False
            if (group := self._project(row)) is not None:
                classes.append(group)
            if i == len(actions):
                if row.terminal != 1:
                    return False
                break
            action = actions[i]
            options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
            if row.terminal is not None or action not in options:
                return False
            targets = {edge.after for edge in trace.observations if edge.before == cursor and edge.action == action}
            if len(targets) != 1:
                return False
            cursor, = targets
        route = {"states": list(map(digest, readings)), "actions": list(map(digest, actions))}
        structure = None
        if len(classes) == len(readings):
            route["classes"] = classes
            structure = classes[0]
        try:
            return self.store.keep(self._key(route["states"][0]), route, structure=structure)
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="returned the confirmed result without storage")
            return False

    def _load(self, start: StateObservation) -> list[_Route]:
        # Test exact candidates first. The projection can only nominate probes.
        initial, group = _reading(start), self._project(start)
        key = self._key(initial)
        try:
            direct = self.store.candidates(key)
            related = self.store.analogues(key, group) if group else ()
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="exploring from current readings")
            return []
        valid = []
        # A matching start can still lead to a later view whose controls
        # moved. Try the same route's projection after all exact matches.
        alternatives = (*direct, *related) if group else ()
        for rows, field, expected in ((direct, "states", initial), (alternatives, "classes", group)):
            for row in rows:
                states, actions = row.get(field), row.get("actions")
                if (isinstance(actions, list) and 1 <= len(actions) <= _LIMIT
                        and isinstance(states, list) and len(states) == len(actions) + 1 and states[0] == expected
                        and all(isinstance(value, str) and len(value) == 64 for value in states + actions)):
                    candidate = _Route(tuple(states), tuple(actions), field == "classes")
                    if candidate not in valid:
                        valid.append(candidate)
        return sorted(valid, key=lambda route: (route.projected, len(route.actions)))

    def observe(self, result: StateObservation) -> None:
        """A counterexample cancels the remaining suffix, even on the last visit."""
        if self._prediction is not None:
            route, expected = self._prediction
            self._prediction = None
            if not self._matches(route, result, expected):
                self._discard(route)

    def suggest(
        self, trace: FiniteTraceSpec, *, depth: int, visits: int, transitions: int,
    ) -> dict[str, Any] | None:
        """Follow only witnessed edges up to the first untried, currently available action."""
        if self._routes is None:
            self._routes = self._load(trace.states[trace.start])
        if not self._routes:
            return None
        edges = {(edge.before, edge.action): edge for edge in trace.observations}
        for route in self._routes.copy():
            cursor = trace.start
            path: list[dict[str, str]] = []
            length = len(route.actions)
            if length > depth:
                continue
            for index, expected in enumerate(route.states):
                row = trace.states.get(cursor)
                if row is None or row.owner != "hers" or not self._matches(route, row, expected):
                    self._discard(route)
                    break
                if index == length or row.terminal is not None:
                    break
                options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
                action = next((name for name in options
                               if digest(name) == route.actions[index]), None)
                if action is None:
                    break
                edge = edges.get((cursor, action))
                if edge is None:
                    # Each probe starts over. Leave enough for the second visit to success.
                    remaining = length - index
                    cost = sum(range(index + 1, length + 1)) + length
                    if visits >= remaining + 1 and transitions >= cost:
                        self._prediction = route, route.states[index + 1]
                        self.proposed += 1
                        self.transferred += int(route.projected)
                        kind = "observe" if row.legal_actions is not None else "probe_action"
                        return {"kind": kind, "state": cursor, "path": path, "action": action}
                    break
                path.append(edge.model_dump(mode="json"))
                cursor = edge.after
        return None
