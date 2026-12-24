"""Retain a verified path as a proposal for the next resettable experiment.

Only fingerprints are durable. A proposal orders outstanding observations.
It cannot create a transition, close an inventory or supply an action name.
"""
from __future__ import annotations

import sqlite3
from typing import Any

from core.cognition.finite_trace_model import FiniteTraceSpec, StateObservation
from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.runtime.chat_delivery_journal import canonical_request_hash as digest
from core.runtime.errors import record_degradation

_LIMIT = 32


def _reading(state: StateObservation) -> str:
    return digest(state.model_dump(mode="json"))


class ObservedRouteMemory:
    """One search, scoped by the host to a principal, instrument and objective."""

    def __init__(self, store: FloorPolicyMemory, scope: str, instrument: str, goal: str) -> None:
        self.store = store
        self.family = digest(["aura.observed_route.v1", scope, instrument, goal])
        self._routes: list[dict[str, Any]] | None = None
        self._prediction: tuple[dict[str, Any], str] | None = None
        self.proposed = 0
        self.refuted = 0

    def _key(self, initial: str) -> str:
        return digest([self.family, initial])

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
        for i, value in enumerate(readings):
            row = trace.states.get(cursor)
            if row is None or row.model_dump(mode="json") != value or row.owner != "hers":
                return False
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
        try:
            return self.store.keep(self._key(route["states"][0]), route)
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="returned the confirmed result without storage")
            return False

    def _load(self, initial: str) -> list[dict[str, Any]]:
        try:
            rows = self.store.candidates(self._key(initial))
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="exploring from current readings")
            return []
        valid = []
        for row in rows:
            states, actions = row.get("states"), row.get("actions")
            if (isinstance(actions, list) and 1 <= len(actions) <= _LIMIT
                    and isinstance(states, list) and len(states) == len(actions) + 1 and states[0] == initial
                    and all(isinstance(key, str) and len(key) == 64 for key in states + actions)):
                valid.append(row)
        return sorted(valid, key=lambda row: len(row["actions"]))

    def observe(self, result: StateObservation) -> None:
        """A counterexample cancels the remaining suffix, even on the last visit."""
        if self._prediction is not None:
            route, expected = self._prediction
            self._prediction = None
            if _reading(result) != expected:
                assert self._routes is not None
                self._routes.remove(route)
                self.refuted += 1

    def suggest(
        self, trace: FiniteTraceSpec, *, depth: int, visits: int, transitions: int,
    ) -> dict[str, Any] | None:
        """Follow only witnessed edges up to the first untried, currently available action."""
        if self._routes is None:
            self._routes = self._load(_reading(trace.states[trace.start]))
        if not self._routes:
            return None
        edges = {(edge.before, edge.action): edge for edge in trace.observations}
        for route in self._routes.copy():
            cursor = trace.start
            path: list[dict[str, str]] = []
            length = len(route["actions"])
            if length > depth:
                continue
            for index, expected in enumerate(route["states"]):
                row = trace.states.get(cursor)
                if row is None or row.owner != "hers" or _reading(row) != expected:
                    self._routes.remove(route)
                    self.refuted += 1
                    break
                if index == length or row.terminal is not None:
                    break
                options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
                action = next((name for name in options
                               if digest(name) == route["actions"][index]), None)
                if action is None:
                    break
                edge = edges.get((cursor, action))
                if edge is None:
                    # Each probe starts over. Leave enough for the second visit to success.
                    remaining = length - index
                    cost = sum(range(index + 1, length + 1)) + length
                    if visits >= remaining + 1 and transitions >= cost:
                        self._prediction = route, route["states"][index + 1]
                        self.proposed += 1
                        kind = "observe" if row.legal_actions is not None else "probe_action"
                        return {"kind": kind, "state": cursor, "path": path, "action": action}
                    break
                path.append(edge.model_dump(mode="json"))
                cursor = edge.after
        return None
