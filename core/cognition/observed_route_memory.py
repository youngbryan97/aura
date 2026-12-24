"""Retain a verified path as a proposal for the next resettable experiment.

Only fingerprints are durable. A proposal orders outstanding observations.
It cannot create a transition, close an inventory or supply an action name.
"""
from __future__ import annotations

import sqlite3
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from core.cognition.finite_trace_model import (
    FiniteTraceSpec,
    StateObservation,
    TransitionObservation,
)
from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.runtime.chat_delivery_journal import canonical_request_hash as digest
from core.runtime.errors import record_degradation

_LIMIT = 32
_MAX_JOINED_ROUTES = 128


def checked_replay_path(trace: FiniteTraceSpec, replay: dict[str, Any], *, limit: int = _LIMIT) -> list[str] | None:
    """Match every fresh reading and action against one measured route to success."""
    actions, readings = replay.get("actions"), replay.get("observations")
    if (replay.get("status") != "verified" or replay.get("reason") != "goal_confirmed"
            or trace.contradictory_read is not None
            or not isinstance(actions, list) or not 1 <= len(actions) <= limit
            or not all(isinstance(action, str) for action in actions)
            or not isinstance(readings, list) or len(readings) != len(actions) + 1
            or replay.get("receipt_sha256") != digest({k: v for k, v in replay.items() if k != "receipt_sha256"})):
        return None
    path = [trace.start]
    for i, value in enumerate(readings):
        cursor = path[-1]
        row = trace.states.get(cursor)
        if row is None or row.owner != "hers" or row.model_dump(mode="json") != value:
            return None
        if i == len(actions):
            return path if row.terminal == 1 else None
        action = actions[i]
        options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
        if row.terminal is not None or action not in options:
            return None
        targets = {edge.after for edge in trace.observations if edge.before == cursor and edge.action == action}
        if len(targets) != 1:
            return None
        path.append(targets.pop())
    return None


def _fingerprints(values: list[str]) -> tuple[str, ...]:
    """Only record small, distinct sets of opaque visual identifiers."""
    if (2 <= len(values) <= _LIMIT
            and all(isinstance(v, str) and len(v) == 64 and not v.strip("0123456789abcdef") for v in values)
            and len(set(values)) == len(values)):
        return tuple(sorted(values))
    return ()


def _reading(state: StateObservation) -> str:
    return digest(state.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class _Route:
    states: tuple[str, ...]
    actions: tuple[str, ...]
    projected: bool
    class_actions: tuple[str, ...] = ()
    prefix: tuple[TransitionObservation, ...] = ()
    skipped: int = 0
    choice_sets: tuple[tuple[str, ...], ...] = ()
    expanded: bool = False


def _decode(record: dict[str, Any], projected: bool) -> _Route | None:
    states = record.get("classes" if projected else "states")
    actions = record.get("actions")
    names = record.get("class_actions", []) if projected else []
    if (isinstance(actions, list) and 1 <= len(actions) <= _LIMIT
            and isinstance(names, list) and (not names or len(names) == len(actions))
            and isinstance(states, list) and len(states) == len(actions) + 1
            and all(isinstance(value, str) and len(value) == 64 for value in states + actions + names)):
        sets = record.get("choice_sets")
        choices = ()
        if names and isinstance(sets, list) and len(sets) == len(actions):
            choices = tuple(_fingerprints(items) if isinstance(items, list) else () for items in sets)
        return _Route(tuple(states), tuple(actions), projected, tuple(names), choice_sets=choices)
    return None


def _paths(trace: FiniteTraceSpec, depth: int) -> dict[str, tuple[TransitionObservation, ...]]:
    """Only currently reachable, controlled histories can lead into a remembered route."""
    outgoing: dict[str, list[TransitionObservation]] = {}
    for edge in trace.observations:
        outgoing.setdefault(edge.before, []).append(edge)
    paths: dict[str, tuple[TransitionObservation, ...]] = {trace.start: ()}
    pending = deque([trace.start])
    while pending:
        state = pending.popleft()
        row = trace.states.get(state)
        if (row is None or row.owner != "hers" or row.terminal is not None
                or len(paths[state]) + 1 >= depth):
            continue
        for edge in outgoing.get(state, ()):
            if edge.after not in paths:
                paths[edge.after] = (*paths[state], edge)
                pending.append(edge.after)
    return paths


class ObservedRouteMemory:
    """One search, scoped by the host to a principal, instrument and objective."""

    def __init__(
        self, store: FloorPolicyMemory, scope: str, instrument: str, goal: str,
        *, projection: Callable[[StateObservation], str | None] | None = None,
        action_classes: Callable[[StateObservation], Mapping[str, str] | None] | None = None,
        projection_only: bool = False,
    ) -> None:
        self.store = store
        self.family = digest(["aura.observed_route.v1", scope, instrument, goal])
        self.projection = projection
        self.action_classes = action_classes
        self.projection_only = projection_only
        self._routes: list[_Route] | None = None
        self._recent: list[_Route] | None = None
        self._joined: set[str] = set()
        self._joins_left = _MAX_JOINED_ROUTES
        self.rejoined = 0
        self.expanded = 0
        self._prediction: tuple[_Route, str] | None = None
        self.transferred = 0
        self.proposed = 0
        self._refuted: set[tuple[str, ...]] = set()

    @property
    def refuted(self) -> int:
        return len(self._refuted)

    @property
    def fallback_transferred(self) -> int:
        return 0

    def _discard(self, route: _Route) -> None:
        # Exact and abstract predictions of one sequence count once.
        assert self._routes is not None
        self._routes.remove(route)
        self._refuted.add(route.actions)

    def _key(self, initial: str) -> str:
        return digest([self.family, initial])

    def _aliases(self, row: StateObservation) -> Mapping[str, str]:
        if row.terminal is not None or self.action_classes is None:
            return {}
        names = self.action_classes(row)
        return names if names and len(set(names.values())) == len(names) else {}

    def _project(self, row: StateObservation, *, rename: bool = False) -> str | None:
        if self.projection is None:
            return None
        value = self.projection(row)
        if value is None:
            return None
        if rename and (names := self._aliases(row)):
            value = digest(["action-classes.v1", sorted(names.values())])
        return digest([self.family, "projection", row.owner, row.terminal, value])

    def _matches(self, route: _Route, row: StateObservation, expected: str) -> bool:
        if not route.projected:
            return _reading(row) == expected
        return self._project(row, rename=bool(route.class_actions)) == expected

    def keep(self, trace: FiniteTraceSpec, replay: dict[str, Any]) -> bool:
        """Accept the host's fresh goal check only for a path the trace also measured."""
        path = checked_replay_path(trace, replay)
        if path is None:
            return False
        actions, readings = replay["actions"], replay["observations"]
        classes = []
        class_actions = []
        choice_sets = []
        for i, cursor in enumerate(path):
            row = trace.states[cursor]
            if (group := self._project(row, rename=True)) is not None:
                classes.append(group)
            if i == len(actions):
                break
            action = actions[i]
            options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
            aliases = self._aliases(row)
            if aliases and set(aliases) != set(options):
                return False
            class_actions.append(digest(aliases.get(action, action)))
            choice_sets.append(list(_fingerprints(list(aliases.values()))))
        route = {"states": list(map(digest, readings)), "actions": list(map(digest, actions))}
        structure = None
        if len(classes) == len(readings):
            route["classes"] = classes
            if self.action_classes is not None:
                route["class_actions"] = class_actions
                if any(choice_sets):
                    route["choice_sets"] = choice_sets
            structure = classes[0]
        if self.projection_only and structure is None:
            return False
        try:
            return self.store.keep(self._key(route["states"][0]), route, structure=structure)
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="returned the confirmed result without storage")
            return False

    def _load(self, start: StateObservation) -> list[_Route]:
        # Test exact candidates first. The projection can only nominate probes.
        initial, group = _reading(start), self._project(start)
        renamed = self._project(start, rename=True)
        key = self._key(initial)
        try:
            direct = self.store.candidates(key)
            related = self.store.analogues(key, group) if group else ()
            if renamed and renamed != group:
                related += self.store.analogues(key, renamed)
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="exploring from current readings")
            return []
        valid = []
        # A matching start can still lead to a later view whose controls
        # moved. Try the same route's projection after all exact matches.
        alternatives = (*direct, *related) if group else ()
        choices = ((alternatives, "classes"),) if self.projection_only else (
            (direct, "states"), (alternatives, "classes"),
        )
        for rows, field in choices:
            for row in rows:
                candidate = _decode(row, field == "classes")
                if candidate is None:
                    continue
                expected = initial if not candidate.projected else renamed if candidate.class_actions else group
                if candidate.states[0] == expected and candidate not in valid:
                    valid.append(candidate)
        return sorted(valid, key=lambda route: (route.projected, len(route.actions)))

    def _within_scope(self, key: str, record: dict[str, Any]) -> bool:
        original = _decode(record, False)
        return original is not None and self._key(original.states[0]) == key

    def _recent_routes(self) -> list[_Route]:
        """Read each scoped source once. No extra durable copies per intermediate state."""
        try:
            records = self.store.recent(self._within_scope, limit=8)
        except (OSError, sqlite3.Error, ValueError) as exc:
            record_degradation("observed_route_memory", exc, action="exploring without route fragments")
            return []
        modes = (True,) if self.projection_only else (False, True) if self.projection else (False,)
        return [route for projected in modes for record in records
                if (route := _decode(record, projected)) is not None]

    def _expanded_candidate(
        self, row: StateObservation, current: str, path: tuple[TransitionObservation, ...], depth: int,
    ) -> _Route | None:
        """An enlarged display may suggest one probe if all matching subsets agree."""
        visible = set(self._aliases(row).values())
        if len(visible) < 3:
            return None
        best = None
        wanted = None
        for route in self._recent or ():
            for index, previous in enumerate(route.choice_sets):
                if not previous or not set(previous) < visible:
                    continue
                # Rebuild the scoped anchor before trusting its decomposition.
                value = digest(["action-classes.v1", list(previous)])
                if route.states[index] != digest([self.family, "projection", row.owner, row.terminal, value]):
                    continue
                candidate = route.class_actions[index]
                if candidate not in map(digest, previous):
                    continue
                if wanted is not None and candidate != wanted:
                    return None
                wanted = candidate
                remaining = len(route.actions) - index
                if len(path) + remaining > depth or (best and len(best.actions) - best.skipped <= remaining):
                    continue
                states = (*route.states[:index], current, *route.states[index + 1:])
                best = replace(route, states=states, prefix=path, skipped=index, expanded=True)
        return best

    def _join(self, trace: FiniteTraceSpec, depth: int) -> list[_Route]:
        """Join fresh prefixes to learned tails by state, never by position in the trace."""
        if self._recent is None:
            self._recent = self._recent_routes()
        additions = []
        if not self._recent:
            return additions
        for state, path in _paths(trace, depth).items():
            if not self._joins_left:
                break
            row = trace.states.get(state)
            if state in self._joined or row is None or row.owner != "hers" or row.terminal is not None:
                continue
            self._joined.add(state)
            exact = _reading(row)
            group = self._project(row)
            renamed = self._project(row, rename=True)
            for route in self._recent:
                expected = exact if not route.projected else renamed if route.class_actions else group
                for index, anchor in enumerate(route.states[:-1]):
                    if (not self._joins_left or anchor != expected or not (path or index)
                            or len(path) + len(route.actions) - index > depth):
                        continue
                    additions.append(replace(route, prefix=path, skipped=index))
                    self._joins_left -= 1
            if self._joins_left and renamed and self.action_classes is not None:
                candidate = self._expanded_candidate(row, renamed, path, depth)
                if candidate is not None:
                    additions.append(candidate)
                    self._joins_left -= 1
        return sorted(additions, key=lambda r: (r.expanded, r.projected, len(r.prefix) + len(r.actions) - r.skipped))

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
        self._prediction = None
        if (trace.start not in trace.states or trace.contradictory_read is not None or trace.unavailable_actions
                or trace.require_outcome_inventories or trace.outcome_inventories or visits < 2):
            return None
        edges = {(edge.before, edge.action): edge for edge in trace.observations}
        if len(edges) != len(trace.observations):
            return None
        if self._routes is None:
            self._routes = self._load(trace.states[trace.start])
        proposal = self._probe(self._routes.copy(), trace, edges, depth, visits, transitions)
        if proposal is not None:
            return proposal
        joined = self._join(trace, depth)
        self._routes.extend(joined)
        return self._probe(joined, trace, edges, depth, visits, transitions)

    def _probe(
        self, routes: list[_Route], trace: FiniteTraceSpec, edges: dict[tuple[str, str], TransitionObservation],
        depth: int, visits: int, transitions: int,
    ) -> dict[str, Any] | None:
        for route in routes:
            cursor = trace.start
            path = []
            for edge in route.prefix:
                row = trace.states.get(cursor)
                if (edge.before != cursor or edges.get((cursor, edge.action)) != edge
                        or row is None or row.owner != "hers" or row.terminal is not None):
                    break
                # Rejoining still means replaying the prefix on a fresh
                # surface. A coordinate-only probe cannot identify a target
                # among lookalikes, even if it once reached a known state.
                options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
                if edge.action not in options or (self.projection is not None and self._project(row) is None):
                    break
                path.append(edge.model_dump(mode="json"))
                cursor = edge.after
            if len(path) != len(route.prefix):
                continue
            length = len(route.actions)
            total = len(path) + length - route.skipped
            if total > depth:
                continue
            for index in range(route.skipped, length + 1):
                expected = route.states[index]
                row = trace.states.get(cursor)
                if row is None or row.owner != "hers" or not self._matches(route, row, expected):
                    self._discard(route)
                    break
                if index == length or row.terminal is not None:
                    break
                options = row.legal_actions if row.legal_actions is not None else trace.action_hints.get(cursor, [])
                aliases = self._aliases(row) if route.class_actions else {}
                if aliases and set(aliases) != set(options):
                    break
                wanted = (route.class_actions or route.actions)[index]
                matches = [name for name in options if digest(aliases.get(name, name)) == wanted]
                if len(matches) != 1:
                    break
                action, = matches
                edge = edges.get((cursor, action))
                if edge is None:
                    # Each probe starts over. Leave enough for the second visit to success.
                    remaining = length - index
                    cost = sum(range(len(path) + 1, total + 1)) + total
                    if visits >= remaining + 1 and transitions >= cost:
                        self._prediction = route, route.states[index + 1]
                        self.proposed += 1
                        self.rejoined += int(bool(route.prefix or route.skipped))
                        self.expanded += int(route.expanded and index == route.skipped)
                        self.transferred += int(route.projected)
                        kind = "observe" if row.legal_actions is not None else "probe_action"
                        return {"kind": kind, "state": cursor, "path": path, "action": action}
                    break
                path.append(edge.model_dump(mode="json"))
                cursor = edge.after
        return None


class RankedRouteMemory:
    """Use the narrower visual correspondence before the broader one."""

    def __init__(self, primary: ObservedRouteMemory, fallback: ObservedRouteMemory) -> None:
        self._ranked = (primary, fallback)
        self._active: ObservedRouteMemory | None = None

    @property
    def proposed(self) -> int:
        return sum(memory.proposed for memory in self._ranked)

    @property
    def rejoined(self) -> int:
        return sum(memory.rejoined for memory in self._ranked)

    @property
    def expanded(self) -> int:
        return sum(memory.expanded for memory in self._ranked)

    @property
    def transferred(self) -> int:
        return sum(memory.transferred for memory in self._ranked)

    @property
    def fallback_transferred(self) -> int:
        return self._ranked[1].transferred

    @property
    def refuted(self) -> int:
        return len(self._ranked[0]._refuted | self._ranked[1]._refuted)

    def suggest(
        self, trace: FiniteTraceSpec, *, depth: int, visits: int, transitions: int,
    ) -> dict[str, Any] | None:
        self._active = None
        for memory in self._ranked:
            suggestion = memory.suggest(trace, depth=depth, visits=visits, transitions=transitions)
            if suggestion is not None:
                self._active = memory
                return suggestion
        return None

    def observe(self, result: StateObservation) -> None:
        if self._active is not None:
            self._active.observe(result)
            self._active = None

    def keep(self, trace: FiniteTraceSpec, replay: dict[str, Any]) -> bool:
        kept = [memory.keep(trace, replay) for memory in self._ranked]
        return any(kept)
