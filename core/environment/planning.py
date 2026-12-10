"""Bounded non-model search over observed spatial constraints."""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from core.utils.incremental_routes import IncrementalRoutes

from .belief_graph import EnvironmentBeliefGraph
from .command import ActionIntent
from .parsed_state import GridBounds

Point = tuple[int, int]
DIAGONAL = math.sqrt(2.0)
DIRECTIONS: dict[str, Point] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
    "northeast": (1, -1),
    "northwest": (-1, -1),
    "southeast": (1, 1),
    "southwest": (-1, 1),
}


@dataclass(frozen=True)
class SearchNode:
    position: Point
    cost: float
    priority: float
    path: tuple[Point, ...] = field(default_factory=tuple)


def _blocks(cell: dict[str, Any]) -> bool:
    return cell.get("walkable") is False or cell.get("kind") in {"wall", "hazard", "trap", "hostile_entity", "damage"}


def _footprint(start: Point, end: Point) -> tuple[Point, ...]:
    if start[0] == end[0] or start[1] == end[1]:
        return (end,)
    return end, (start[0], end[1]), (end[0], start[1])


def _observed(belief: EnvironmentBeliefGraph, context: str, start: Point, end: Point) -> bool:
    return all(belief.spatial.get((context, *cell), {}).get("walkable") is True
               for cell in _footprint(start, end))


def _lower_bound(a: Point, b: Point) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return abs(dx - dy) + DIAGONAL * min(dx, dy)


@dataclass
class _Topology:
    bounds: GridBounds | None
    blocked: set[Point]

    def contains(self, point: Point) -> bool:
        return self.bounds is None or self.bounds.contains(point)

    def can_enter(self, point: Point) -> bool:
        return self.contains(point) and point not in self.blocked

    def adjacent(self, point: Point) -> Iterator[Point]:
        x, y = point
        for dx, dy in DIRECTIONS.values():
            there = x + dx, y + dy
            if self.contains(there):
                yield there

    def steps(self, point: Point) -> Iterator[tuple[str, Point, float]]:
        if not self.contains(point):
            return
        x, y = point
        for direction, (dx, dy) in DIRECTIONS.items():
            there = x + dx, y + dy
            if not all(self.can_enter(cell) for cell in _footprint(point, there)):
                continue
            yield direction, there, DIAGONAL if dx and dy else 1.0

    def successors(self, point: Point) -> Iterator[tuple[Point, float]]:
        for _, there, distance in self.steps(point):
            yield there, distance


@dataclass
class _Repair:
    belief: EnvironmentBeliefGraph
    context: str
    topology: _Topology
    routes: IncrementalRoutes[Point]


class GridPathPlanner:
    """Shortest routes on the current grid model within the requested work budget."""

    def __init__(self) -> None:
        self._repair: _Repair | None = None

    @staticmethod
    def _topology(belief: EnvironmentBeliefGraph, context: str) -> _Topology:
        blocked = {(x, y) for (ctx, x, y), cell in belief.spatial.items() if ctx == context and _blocks(cell)}
        return _Topology(belief.grid_bounds.get(context), blocked)

    def plan(
        self,
        belief: EnvironmentBeliefGraph,
        *,
        context_id: str,
        start: Point,
        goal: Point,
        max_expansions: int = 512,
    ) -> list[Point]:
        topology = self._topology(belief, context_id)
        if max_expansions <= 0 or not topology.contains(start) or not topology.can_enter(goal):
            return []
        previous = self._repair
        if (previous is None or previous.belief is not belief or previous.context != context_id
                or previous.routes.goal != goal or topology.bounds != previous.topology.bounds):
            route = IncrementalRoutes(goal, topology.successors, topology.adjacent, _lower_bound)
            # Keep progress only in finite declared grids. An exploratory
            # search in unknown bounds stays inside a single work allowance.
            self._repair = _Repair(belief, context_id, topology, route) if topology.bounds is not None else None
        else:
            route = previous.routes
            changed = topology.blocked ^ previous.topology.blocked
            previous.topology.blocked = topology.blocked
            route.changed({origin for cell in changed for origin in topology.adjacent(cell)})
        path = route.path(start, max_expansions=max_expansions)
        return [start, *path] if path or start == goal else []

    def directions(
        self, belief: EnvironmentBeliefGraph, *, context_id: str, start: Point,
    ) -> list[str]:
        topology = self._topology(belief, context_id)
        evidenced: list[str] = []
        exploratory: list[str] = []
        for direction, point, _ in topology.steps(start):
            (evidenced if _observed(belief, context_id, start, point) else exploratory).append(direction)
        return evidenced + exploratory

    def next_move_intent(
        self,
        belief: EnvironmentBeliefGraph,
        *,
        context_id: str,
        goal: Point,
        start: Point | None = None,
    ) -> ActionIntent | None:
        start = start if start is not None else belief.current_position(context_id)
        if start is None:
            return None
        path = self.plan(belief, context_id=context_id, start=start, goal=goal)
        if len(path) < 2:
            return None
        direction = self.direction_between(path[0], path[1])
        tags = {"planned_path"}
        if not _observed(belief, context_id, path[0], path[1]):
            tags.add("unobserved_step")
        return ActionIntent(
            name="move",
            parameters={"direction": direction, "planned_goal": goal},
            expected_effect="planned_progress",
            risk="caution",
            tags=tags,
        )

    @staticmethod
    def direction_between(start: Point, end: Point) -> str | None:
        delta = (max(-1, min(1, end[0] - start[0])), max(-1, min(1, end[1] - start[1])))
        return next((name for name, vector in DIRECTIONS.items() if vector == delta), None)


__all__ = ["GridPathPlanner", "SearchNode"]
