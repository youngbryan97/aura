"""Exact canonical labels for finite typed directed relations."""

from __future__ import annotations

from collections import Counter

type Edge = tuple[str, int, int]


def canonical_typed_relations(
    kinds: tuple[str, ...], edges: tuple[Edge, ...],
) -> tuple[tuple[str, ...], tuple[Edge, ...]]:
    """Return the least typed edge inventory over all labelings."""
    order = sorted(range(len(kinds)), key=kinds.__getitem__)
    type_order = tuple(kinds[i] for i in order)
    labels = [-1] * len(kinds)
    neighbors: list[list[tuple[int, str, int]]] = [[] for _ in kinds]
    first: dict[str, int] = {}
    vertices: dict[str, list[int]] = {}
    for label, vertex in enumerate(order):
        kind = kinds[vertex]
        first.setdefault(kind, label)
        vertices.setdefault(kind, []).append(vertex)
        labels[vertex] = label
    for predicate, source, target in edges:
        neighbors[source].append((0, predicate, target))
        neighbors[target].append((1, predicate, source))

    def incidence(vertex: int, other: int) -> Counter[tuple[int, str, int]]:
        endpoints = {vertex: -1, other: -2}
        return Counter((direction, predicate, endpoints.get(neighbor, neighbor))
                       for direction, predicate, neighbor in neighbors[vertex])

    interchangeable = {}
    for group in vertices.values():
        representatives: list[int] = []
        for vertex in group:
            # Matching both directed incidences proves the transposition
            # preserves the complete edge multiset, including loops.
            for other in representatives:
                if incidence(vertex, other) == incidence(other, vertex):
                    interchangeable[vertex] = other
                    break
            else:
                representatives.append(vertex)
                interchangeable[vertex] = vertex

    def inventory(depth: int) -> tuple[Edge, ...]:
        # Each unassigned endpoint uses its earliest possible label. Sorting
        # these optimistic edges gives a lower bound for every completion.
        optimistic = [label if label >= 0 else max(depth, first[kind])
                      for label, kind in zip(labels, kinds, strict=True)]
        return tuple(sorted((predicate, optimistic[left], optimistic[right]) for predicate, left, right in edges))

    best = inventory(0)
    labels[:] = [-1] * len(kinds)

    def search(depth: int, bound: tuple[Edge, ...]) -> None:
        nonlocal best
        if bound >= best:
            return
        if depth == len(kinds):
            best = bound
            return
        seen: set[int] = set()
        candidates = []
        for vertex in vertices[type_order[depth]]:
            representative = interchangeable[vertex]
            if labels[vertex] >= 0 or representative in seen:
                continue
            seen.add(representative)
            labels[vertex] = depth
            candidate = inventory(depth + 1)
            labels[vertex] = -1
            if candidate < best:
                candidates.append((candidate, vertex))
        for candidate, vertex in sorted(candidates):
            if candidate >= best:
                break
            labels[vertex] = depth
            search(depth + 1, candidate)
            labels[vertex] = -1

    search(0, inventory(0))
    return type_order, best
