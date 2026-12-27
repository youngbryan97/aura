"""Count linear extensions by composing independent suborders."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import comb

from core.reasoning.partial_order import total_order


class OrderCountLimit(ValueError):
    """The exact count needs more states than the admitted search."""


@dataclass(frozen=True, slots=True)
class OrderCountStep:
    remaining: int
    count: int
    parts: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class OrderCount:
    names: tuple[str, ...]
    steps: tuple[OrderCountStep, ...]

    @property
    def count(self) -> int:
        return self.steps[-1].count


def _bits(mask: int) -> Iterator[int]:
    while mask:
        item = mask & -mask
        yield item
        mask ^= item


def _index(bit: int) -> int:
    return bit.bit_length() - 1


def _requires(names: tuple[str, ...], graph: Mapping[str, set[str]]) -> tuple[int, ...]:
    bit = {name: 1 << i for i, name in enumerate(names)}
    return tuple(sum(bit[prior] for prior in graph[name]) for name in names)


def _components(remaining: int, adjacent: tuple[int, ...]) -> tuple[int, ...]:
    groups = []
    while remaining:
        frontier = remaining & -remaining
        group = 0
        while frontier:
            item = frontier & -frontier
            group |= item
            frontier = (frontier | (adjacent[_index(item)] & remaining)) & ~group
        groups.append(group)
        remaining ^= group
    return tuple(groups)


def _interleave(parts: tuple[int, ...], counts: Mapping[int, int]) -> int:
    result, used = 1, 0
    for part in parts:
        size = part.bit_count()
        result *= counts[part] * comb(used + size, size)
        used += size
    return result


def count_orders(graph: Mapping[str, set[str]], *, max_states: int = 8192) -> OrderCount:
    """Choose each available first item, or interleave proven independent parts."""
    total_order(graph)
    names = tuple(sorted(graph))
    requires = _requires(names, graph)
    connects = list(requires)
    for index, priorities in enumerate(requires):
        for prior in _bits(priorities):
            connects[_index(prior)] |= 1 << index
    adjacent = tuple(connects)
    counts: dict[int, int] = {0: 1}
    steps = [OrderCountStep(0, 1)]

    def settle(remaining: int) -> None:
        if remaining in counts:
            return
        if len(steps) >= max_states:
            raise OrderCountLimit("The exact order count exceeded its state bound.")
        parts = _components(remaining, adjacent)
        if len(parts) > 1:
            for part in parts:
                settle(part)
            answer = _interleave(parts, counts)
        else:
            children = tuple(remaining ^ item for item in _bits(remaining)
                             if not requires[_index(item)] & remaining)
            for child in children:
                settle(child)
            answer = sum(counts[child] for child in children)
            parts = ()
        if len(steps) >= max_states:
            raise OrderCountLimit("The exact order count exceeded its state bound.")
        counts[remaining] = answer
        steps.append(OrderCountStep(remaining, answer, parts))

    settle((1 << len(names)) - 1)
    return OrderCount(names, tuple(steps))


def verifies_order_count(graph: Mapping[str, set[str]], proof: OrderCount) -> bool:
    """Check every recurrence against the original edges and prior subcounts."""
    names = tuple(sorted(graph))
    if proof.names != names or not proof.steps or not names:
        return False
    all_items = (1 << len(names)) - 1
    if proof.steps[-1].remaining != all_items:
        return False
    try:
        requires = _requires(names, graph)
    except KeyError:
        return False
    counts = {}
    for step in proof.steps:
        remaining = step.remaining
        if not 0 <= remaining <= all_items or remaining in counts:
            return False
        if not remaining:
            if step.parts or step.count != 1:
                return False
        elif step.parts:
            covered = 0
            if len(step.parts) < 2:
                return False
            for part in step.parts:
                if not part or part & ~remaining or part & covered or part not in counts:
                    return False
                if any(requires[_index(item)] & (remaining ^ part) for item in _bits(part)):
                    return False
                covered |= part
            if covered != remaining or step.count != _interleave(step.parts, counts):
                return False
        else:
            children = [remaining ^ item for item in _bits(remaining) if not requires[_index(item)] & remaining]
            if not children or any(child not in counts for child in children):
                return False
            if step.count != sum(counts[child] for child in children):
                return False
        counts[remaining] = step.count
    return True
