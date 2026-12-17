"""Retain one lattice placement for each exact vector of network balances."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.cognition.integer_affine_frame import AffineExpression, AffineWork
    from core.cognition.integer_possibilities import IntegerPossibilities

Arc = tuple[int, int, int]


def _balance_edges(
    domains: Mapping[str, range], coordinates: Mapping[str, AffineExpression], work: AffineWork,
) -> list[tuple[int, int]] | None:
    nodes = len(coordinates)
    columns: dict[str, list[tuple[int, int]]] = {axis: [] for axis in domains}
    for node, expression in enumerate(coordinates.values()):
        unit = 0
        for axis, weight in expression.terms:
            work.charge(1)
            size = abs(weight) * domains[axis].step
            work.check(size)
            if unit and size != unit:
                return None
            unit = size
            columns[axis].append((node, 1 if weight > 0 else -1))
    edges = []
    for column in columns.values():
        if len(column) == 1:
            column.append((nodes, -column[0][1]))
        if len(column) != 2 or column[0][1] == column[1][1]:
            return None
        (first, sign), (second, _) = column
        edges.append((first, second) if sign < 0 else (second, first))
    return edges


def _lowering_circuits(
    edges: Sequence[tuple[int, int]], nodes: int, work: AffineWork,
) -> Iterator[tuple[tuple[int, int], ...]]:
    adjacency: list[list[Arc]] = [[] for _ in range(nodes)]
    work.charge(nodes + len(edges))
    for index, (source, target) in enumerate(edges):
        adjacency[source].append((target, index, 1))
        adjacency[target].append((source, index, -1))

    def finish(
        node: int, target: int, first: int, visited: int, path: tuple[tuple[int, int], ...],
    ) -> Iterator[tuple[tuple[int, int], ...]]:
        if node == target:
            yield path
            return
        work.charge(len(adjacency[node]))
        for following, index, direction in adjacency[node]:
            if index > first and not (visited & (1 << following)):
                yield from finish(following, target, first, visited | (1 << following),
                                  (*path, (index, direction)))

    # Each simple circuit has a unique earliest edge and a unique direction
    # that reduces the value of that edge.
    for index, (source, target) in enumerate(edges):
        yield from finish(source, target, index, 1 << source, ((index, -1),))


def quotient_balance_placements(
    worlds: IntegerPossibilities, axes: Sequence[str],
    coordinates: Mapping[str, AffineExpression], work: AffineWork,
) -> IntegerPossibilities | None:
    """Remove placements with a feasible lexicographically lowering circuit.

    After scaling each balance row, a one-step movement of an input is
    a unit transfer between two nodes. Any two placements with the same
    balances differ by a circulation. Its cycles follow the signs of the
    difference, so one cycle lowers the earliest differing input. The
    positions that can take such a step form one product cell per circuit.
    """
    from core.cognition.integer_affine_frame import AffineProofLimit

    envelope, retained = worlds.retained_worlds_key()
    if retained != {(envelope, 1)}:
        return None
    domains = {name: axis for name in axes if isinstance(axis := worlds.unknowns[name], range)}
    if len(domains) != len(axes) or (edges := _balance_edges(domains, coordinates, work)) is None:
        return None

    projected = worlds.project(axes, max_work=work.remaining)
    work.charge(projected.work)
    canonical = projected.worlds
    if canonical is None:
        raise AffineProofLimit(projected.reason)
    for circuit in _lowering_circuits(edges, len(coordinates) + 1, work):
        work.charge(len(circuit))
        blocked = []
        for index, direction in circuit:
            name = axes[index]
            axis = domains[name]
            start = axis[0] + (axis.step if direction < 0 else 0)
            last = axis[-1] - (axis.step if direction > 0 else 0)
            if start > last:
                break
            blocked.append((name, range(start, last + 1, axis.step)))
        else:
            cut = canonical.exclude_product_within(
                tuple(blocked), "a balance-preserving circuit gives an earlier placement", max_work=work.remaining,
            )
            work.charge(cut.work)
            if cut.reason:
                raise AffineProofLimit(cut.reason)
    return canonical
