"""Exact renamings of finite relation inventories by incidence refinement."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass

type Row = tuple[str, tuple[str, ...]]
type Colors = tuple[int, ...]
type Links = tuple[tuple[tuple[int, int], ...], ...]


@dataclass(frozen=True, slots=True)
class Correspondence:
    objects: dict[str, str]
    predicates: dict[str, str]


@dataclass(frozen=True, slots=True)
class CorrespondenceSearch:
    mappings: tuple[Correspondence, ...]
    complete: bool
    branches: int
    reason: str = ""


@dataclass(frozen=True, slots=True)
class _Inventory:
    objects: tuple[str, ...]
    predicates: tuple[str, ...]
    colors: Colors
    links: Links

    @property
    def named_vertices(self) -> int:
        return len(self.objects) + len(self.predicates)


def _incidence(rows: Collection[Row], *, fixed_predicates: bool = False) -> _Inventory:
    objects = tuple(sorted({value for _, values in rows for value in values}))
    predicates = tuple(sorted({name for name, _ in rows}))
    object_index = {value: i for i, value in enumerate(objects)}
    predicate_index = {name: i for i, name in enumerate(predicates, start=len(objects))}
    predicate_colors = list(range(1, len(predicates) + 1)) if fixed_predicates else [1] * len(predicates)
    colors = [0] * len(objects) + predicate_colors
    first_row_color = len(predicates) + 1 if fixed_predicates else 2
    links: list[list[tuple[int, int]]] = [[] for _ in colors]
    for name, values in sorted(rows):
        vertex = len(links)
        colors.append(first_row_color + len(values))
        endpoints = [predicate_index[name], *(object_index[value] for value in values)]
        links.append(list(enumerate(endpoints)))
        for position, other in enumerate(endpoints):
            links[other].append((position, vertex))
    return _Inventory(objects, predicates, tuple(colors), tuple(tuple(row) for row in links))


class _WorkLimit(Exception):
    pass


def _refine(
    left_links: Links, right_links: Links, left: Colors, right: Colors, *, spend: Callable[[], None],
) -> tuple[Colors, Colors] | None:
    """Refine using common colors and the exact multiset of incident role positions."""
    while True:
        spend()
        previous = Counter(left)
        if previous != Counter(right):
            return None
        signatures = {}

        def refine(colors: Colors, links: Links) -> Colors:
            return tuple(signatures.setdefault(
                (color, tuple(sorted((position, colors[target]) for position, target in attached))),
                len(signatures),
            ) for color, attached in zip(colors, links, strict=True))

        left, right = refine(left, left_links), refine(right, right_links)
        if len(signatures) == len(previous):
            return (left, right) if Counter(left) == Counter(right) else None


def _cells(colors: Colors, limit: int) -> dict[int, list[int]]:
    cells: dict[int, list[int]] = defaultdict(list)
    for vertex, color in enumerate(colors[:limit]):
        cells[color].append(vertex)
    return cells


def _individualize(
    left: Colors, right: Colors, source: int, targets: Sequence[int],
) -> Iterator[tuple[Colors, Colors]]:
    fresh = 1 + max(max(left), max(right))
    fixed = (*left[:source], fresh, *left[source + 1:])
    for target in targets:
        yield fixed, (*right[:target], fresh, *right[target + 1:])


def exact_correspondences(
    source: Collection[Row], target: Collection[Row], *, max_mappings: int = 128, work_limit: int = 2_000_000,
    query_symbols: tuple[Collection[str], Collection[str]] | None = None,
    fixed_predicates: bool = False,
) -> CorrespondenceSearch:
    """Enumerate exact bijections, optionally keeping one witness per query-symbol binding."""
    if max_mappings < 1 or work_limit < 1:
        raise ValueError("correspondence search limits must be positive")
    source, target = set(source), set(target)
    left = _incidence(source, fixed_predicates=fixed_predicates)
    right = _incidence(target, fixed_predicates=fixed_predicates)
    if fixed_predicates and left.predicates != right.predicates:
        return CorrespondenceSearch((), True, 0)
    if (len(left.objects), len(left.predicates), len(source)) != (len(right.objects), len(right.predicates), len(target)):
        return CorrespondenceSearch((), True, 0)
    step_cost = sum(1 + len(row) for row in (*left.links, *right.links))
    work = 0
    branches = 0
    found = []
    covered_queries: set[tuple[int, ...]] = set()
    project = ()
    if query_symbols is not None:
        names, predicates = query_symbols
        if not set(names) <= set(left.objects) or not set(predicates) <= set(left.predicates):
            raise ValueError("the query uses a symbol absent from the source inventory")
        all_symbols = (*left.objects, *left.predicates)
        project = tuple(i for i, name in enumerate(all_symbols)
                        if name in (names if i < len(left.objects) else predicates))

    def spend() -> None:
        nonlocal work
        work += step_cost
        if work > work_limit:
            raise _WorkLimit

    pending = [iter(((left.colors, right.colors),))]
    try:
        while pending:
            pair = next(pending[-1], None)
            if pair is None:
                pending.pop()
                continue
            branches += 1
            refined = _refine(left.links, right.links, *pair, spend=spend)
            if refined is None:
                continue
            a, b = refined
            source_cells, target_cells = _cells(a, left.named_vertices), _cells(b, right.named_vertices)
            query = None
            if query_symbols is not None and all(len(source_cells[a[i]]) == 1 for i in project):
                query = tuple(target_cells[a[i]][0] for i in project)
                if query in covered_queries:
                    continue
            options = [color for color, vertices in source_cells.items() if len(vertices) > 1]
            if options:
                query_colors = {a[i] for i in project}
                color = min(options, key=lambda key: (key not in query_colors, len(source_cells[key]), key))
                pending.append(_individualize(a, b, source_cells[color][0], target_cells[color]))
                continue
            positions = [target_cells[color][0] for color in a[:left.named_vertices]]
            boundary = len(left.objects)
            objects = {name: right.objects[positions[i]] for i, name in enumerate(left.objects)}
            predicates = {name: right.predicates[positions[boundary + i] - boundary]
                          for i, name in enumerate(left.predicates)}
            if {(predicates[name], tuple(objects[value] for value in values)) for name, values in source} != target:
                continue
            if len(found) == max_mappings:
                return CorrespondenceSearch(tuple(found), False, branches, "mapping_bound")
            found.append(Correspondence(objects, predicates))
            if query is not None:
                covered_queries.add(query)
    except _WorkLimit:
        return CorrespondenceSearch(tuple(found), False, branches, "search_bound")
    return CorrespondenceSearch(tuple(found), True, branches)
