"""Strong components and exact reachability in finite directed graphs."""

from collections.abc import Collection, Iterable, Mapping


def strong_components(adjacency: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Iterative Tarjan decomposition in sink-first order."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    counter = 0
    components: list[list[str]] = []

    for root in adjacency:
        if root in index:
            continue
        work: list[tuple[str, list[str]]] = [(root, sorted(adjacency[root]))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, pending = work[-1]
            if pending:
                nxt = pending.pop()
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, sorted(adjacency[nxt])))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.discard(member)
                        component.append(member)
                        if member == node:
                            break
                    components.append(sorted(component))
    return components


def reachable_masks(adjacency: Mapping[str, Collection[str]]) -> tuple[dict[str, int], dict[str, int]]:
    """Assign one bit per node and compute reachable sets on the acyclic quotient."""
    bits = {name: 1 << index for index, name in enumerate(adjacency)}
    components = strong_components(adjacency)
    index_by_name = {member: index for index, component in enumerate(components) for member in component}
    closure = []
    for index, component in enumerate(components):
        mask = sum(bits[member] for member in component)
        next_components = {index_by_name[edge] for member in component for edge in adjacency[member]} - {index}
        for child in next_components:
            mask |= closure[child]
        closure.append(mask)
    return bits, {name: closure[group] for name, group in index_by_name.items()}
