"""Goal-rooted shortest paths over a changing finite graph.

Based on Koenig and Likhachev's D* Lite (AAAI 2002). Only changes to
outgoing costs or availability require invalidation. Moving the origin
does not discard the values already settled toward the same goal.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Hashable, Iterable
from itertools import count
from typing import Generic, TypeVar

Node = TypeVar("Node", bound=Hashable)
_Key = tuple[float, float]


class IncrementalRoutes(Generic[Node]):
    """Shortest routes with positive edge costs and a consistent lower bound.

    Supply every possible predecessor of a node, including sources of
    currently absent edges. The bound must also satisfy the triangle
    inequality as the origin moves. Call `changed` with the sources of all revised
    edges after updating the graph. With no known lower bound, use zero.
    """

    def __init__(
        self,
        goal: Node,
        successors: Callable[[Node], Iterable[tuple[Node, float]]],
        predecessors: Callable[[Node], Iterable[Node]],
        lower_bound: Callable[[Node, Node], float] | None = None,
    ) -> None:
        self.goal = goal
        self._successors = successors
        self._predecessors = predecessors
        self._lower_bound = lower_bound or (lambda a, b: 0.0)
        self._start = goal
        self._offset = 0.0
        self._settled: dict[Node, float] = {}
        self._lookahead: dict[Node, float] = {goal: 0.0}
        self._order = count()
        self._queued: dict[Node, int] = {}
        self._frontier: list[tuple[_Key, int, Node]] = []
        self.expansions = 0
        self._enqueue(goal)

    def changed(self, sources: Iterable[Node]) -> None:
        """Make changed outgoing edges visible to the next route request."""
        for node in sources:
            self._update(node)

    def path(self, start: Node, *, max_expansions: int | None = None) -> list[Node] | None:
        """Return the path after start, [] without a route, or None while repair is incomplete."""
        self._offset += self._lower_bound(self._start, start)
        self._start = start
        if not self._repair(max_expansions):
            return None
        if start not in self._settled:
            return []

        path: list[Node] = []
        here = start
        while here != self.goal:
            there, _ = min(
                self._successors(here),
                key=lambda edge: (
                    edge[1] + self._settled.get(edge[0], math.inf),
                    edge[1],
                ),
            )
            if self._settled.get(there, math.inf) >= self._settled[here]:
                raise ValueError("positive transition cost must strictly decrease distance to the goal")
            path.append(there)
            here = there
        return path

    def _key(self, node: Node) -> _Key:
        distance = min(self._settled.get(node, math.inf), self._lookahead.get(node, math.inf))
        return distance + self._lower_bound(self._start, node) + self._offset, distance

    def _enqueue(self, node: Node) -> None:
        order = next(self._order)
        self._queued[node] = order
        heapq.heappush(self._frontier, (self._key(node), order, node))

    def _consistent(self, node: Node) -> bool:
        return self._settled.get(node, math.inf) == self._lookahead.get(node, math.inf)

    def _update(self, node: Node) -> None:
        if node != self.goal:
            estimate = min(
                (cost + self._settled.get(there, math.inf) for there, cost in self._successors(node)),
                default=math.inf,
            )
            if math.isfinite(estimate):
                self._lookahead[node] = estimate
            else:
                self._lookahead.pop(node, None)
        if self._consistent(node):
            self._queued.pop(node, None)
        else:
            self._enqueue(node)

    def _repair(self, max_expansions: int | None) -> bool:
        remaining = (self.expansions + max_expansions) if max_expansions is not None else math.inf
        complete = True
        while self._frontier:
            key, order, node = self._frontier[0]
            if self._queued.get(node) != order:
                heapq.heappop(self._frontier)
                continue
            if key >= self._key(self._start) and self._consistent(self._start):
                break
            if self.expansions >= remaining:
                complete = False
                break
            heapq.heappop(self._frontier)
            del self._queued[node]
            if key < self._key(node):
                self._enqueue(node)
                continue
            self.expansions += 1
            next_distance = self._lookahead.get(node, math.inf)
            if self._settled.get(node, math.inf) > next_distance:
                self._settled[node] = next_distance
            else:
                del self._settled[node]
                self._update(node)
            for source in self._predecessors(node):
                self._update(source)

        # Keep a long-lived route from accumulating superseded queue entries.
        if len(self._frontier) > 2 * len(self._queued) + 64:
            self._frontier = [item for item in self._frontier if self._queued.get(item[2]) == item[1]]
            heapq.heapify(self._frontier)
        return complete
