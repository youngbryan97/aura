"""Certified position bounds in a finite strict partial order."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter


@dataclass(frozen=True, slots=True)
class OrderPosition:
    item: str
    ancestors: frozenset[str]
    descendants: frozenset[str]
    order: tuple[str, ...]

    @property
    def first(self) -> int:
        return len(self.ancestors) + 1

    @property
    def last(self) -> int:
        return len(self.order) - len(self.descendants)

    def at(self, rank: int) -> tuple[str, ...]:
        """Construct a valid total order with the item at this one-based rank."""
        if type(rank) is not int or not self.first <= rank <= self.last:
            raise ValueError("The rank is outside the possible interval.")
        before = tuple(node for node in self.order if node in self.ancestors)
        after = tuple(node for node in self.order if node in self.descendants)
        comparable = self.ancestors | self.descendants | {self.item}
        middle = tuple(node for node in self.order if node not in comparable)
        prefix = rank - self.first
        return (*before, *middle[:prefix], self.item, *middle[prefix:], *after)


class InconsistentOrder(ValueError):
    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("The strict order contains a cycle.")
        self.cycle = cycle


def _reachable(start: str, edges: Mapping[str, set[str]]) -> frozenset[str]:
    found: set[str] = set()
    pending = list(edges[start])
    while pending:
        node = pending.pop()
        if node in found:
            continue
        found.add(node)
        pending.extend(edges[node] - found)
    return frozenset(found)


def verifies_order(order: Sequence[str], predecessors: Mapping[str, set[str]]) -> bool:
    ranks = {item: index for index, item in enumerate(order)}
    return (len(ranks) == len(order) and ranks.keys() == predecessors.keys()
            and all(prior in ranks and ranks[prior] < ranks[item]
                    for item, requirements in predecessors.items() for prior in requirements))


def total_order(predecessors: Mapping[str, set[str]]) -> tuple[str, ...]:
    """Construct a linear witness or a checked cycle of the stated precedences."""
    if (not 1 <= len(predecessors) <= 128
            or any(not requirements <= predecessors.keys() for requirements in predecessors.values())):
        raise ValueError("The order needs a bounded, explicitly named universe.")
    try:
        order = tuple(TopologicalSorter({node: sorted(predecessors[node]) for node in sorted(predecessors)}).static_order())
    except CycleError as error:
        cycle = tuple(error.args[1])
        if cycle[0] != cycle[-1] or not all(left in predecessors[right] for left, right in zip(cycle, cycle[1:])):
            raise ValueError("The cycle did not replay.") from error
        raise InconsistentOrder(cycle) from error
    if not verifies_order(order, predecessors):
        raise ValueError("The order did not replay.")
    return order


def order_position(predecessors: Mapping[str, set[str]], item: str) -> OrderPosition:
    """Return every possible rank as an interval, with an order for each rank.

    Ancestors must all precede the item and descendants must all follow it.
    Every other item can be placed on either side, retaining a topological
    order within the three groups. One split of the middle group realizes
    each rank in the resulting interval.
    """
    if item not in predecessors:
        raise ValueError("The requested member must occur in the order.")
    order = total_order(predecessors)
    successors = {node: set() for node in predecessors}
    for node, requirements in predecessors.items():
        for prior in requirements:
            successors[prior].add(node)
    interval = OrderPosition(item, _reachable(item, predecessors), _reachable(item, successors), order)
    if any(not verifies_order(interval.at(rank), predecessors) for rank in (interval.first, interval.last)):
        raise ValueError("The extreme order did not replay.")
    return interval
