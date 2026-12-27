"""Determine what the fitting conjunctive queries agree on for finite examples."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Literal

from core.reasoning.relational_query import Atom, Fact, QueryLimit, Variable, Witness, query, verifies_witness


@dataclass(frozen=True, slots=True)
class PointedRelations:
    facts: tuple[Fact, ...]
    focus: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RelationalPattern:
    atoms: tuple[Atom, ...]
    outputs: tuple[Variable, ...]

    def match(self, example: PointedRelations, *, max_probes: int = 30_000) -> Witness | None:
        bound: dict[Variable, str] = {}
        for variable, value in zip(self.outputs, example.focus, strict=True):
            if bound.setdefault(variable, value) != value:
                return None
        witnesses = query(example.facts, self.atoms, self.outputs, fixed=bound, max_probes=max_probes)
        if not witnesses:
            return None
        witness, = witnesses
        if witness.values != example.focus or not verifies_witness(witness, example.facts, self.atoms, self.outputs):
            raise ValueError("The product correspondence did not replay.")
        return witness


@dataclass(frozen=True, slots=True)
class FittingQueries:
    judgment: Literal["supported", "excluded", "underdetermined", "inconsistent", "bounded"]
    basis: RelationalPattern | None = None
    with_target: RelationalPattern | None = None
    negative_index: int | None = None
    witness: Witness | None = None


def _relation_rows(example: PointedRelations) -> dict[tuple[str, int], set[tuple[str, ...]]]:
    groups = defaultdict(set)
    for fact in example.facts:
        groups[fact.predicate, len(fact.values)].add(fact.values)
    return groups


def _product_query(examples: tuple[PointedRelations, ...]) -> RelationalPattern | None:
    """Build the canonical query for the direct product of pointed examples.

    A query matches every given example exactly when it maps into the product.
    Projecting the product onto any coordinate recovers that example's match.
    """
    relations = [_relation_rows(example) for example in examples]
    common = set.intersection(*(set(group) for group in relations))
    if sum(prod(len(group[signature]) for group in relations) for signature in common) > 128:
        raise QueryLimit("The exact product exceeds the admitted relation size.")

    symbols: dict[tuple[str, ...], Variable] = {}
    atoms = []
    for name, arity in sorted(common):
        for rows in product(*(sorted(group[name, arity]) for group in relations)):
            terms = tuple(symbols.setdefault(values, Variable(f"v{len(symbols)}"))
                          for values in zip(*rows, strict=True))
            atoms.append(Atom(name, terms))
    marked = tuple(zip(*(example.focus for example in examples), strict=True))
    if any(values not in symbols for values in marked):
        # Safe queries require every projected variable to occur in an atom.
        return None
    return RelationalPattern(tuple(atoms), tuple(symbols[values] for values in marked))


def _negative_match(
    pattern: RelationalPattern, negatives: tuple[PointedRelations, ...],
) -> tuple[int, Witness] | None:
    for index, example in enumerate(negatives):
        if (witness := pattern.match(example)) is not None:
            return index, witness
    return None


def _covers_example(pattern: RelationalPattern, example: PointedRelations) -> bool:
    try:
        return pattern.match(example, max_probes=1500) is not None
    except QueryLimit:
        return False


def _compacted_product(
    examples: tuple[PointedRelations, ...], *,
    build: Callable[[tuple[PointedRelations, ...]], RelationalPattern | None] = _product_query,
) -> RelationalPattern | None:
    try:
        return build(examples)
    except QueryLimit:
        if len(examples) == 1:
            raise
    # If A maps into B, every query matching A also matches B.
    # Retaining A preserves the full conjunction of positive examples.
    kept: list[tuple[PointedRelations, RelationalPattern]] = []
    for example in sorted(examples, key=lambda item: len(item.facts)):
        pattern = build((example,))
        if pattern is None:
            return None
        if not any(_covers_example(existing, example) for _, existing in kept):
            kept = [(case, existing) for case, existing in kept if not _covers_example(pattern, case)]
            kept.append((example, pattern))
    return build(tuple(example for example, _ in kept))


def _shared_product(examples: tuple[PointedRelations, ...]) -> RelationalPattern | None:
    """Construct only the component reached from a distinguished product vertex.

    Here every coordinate refers to the same inventory. An unconnected
    conjunct that holds for one vertex holds for all, by keeping its witness
    unchanged. Thus dropping it preserves classifications within this world.
    Generate incident rows directly so that a large number of irrelevant
    entities cannot fill the product budget before the first useful join.
    """
    incident = defaultdict(lambda: defaultdict(set))
    for fact in examples[0].facts:
        for i, value in enumerate(fact.values):
            incident[value][fact.predicate, len(fact.values), i].add(fact.values)
    focus = tuple(case.focus[0] for case in examples)
    outputs = (Variable("v0"),)
    variables = {focus: outputs[0]}
    queue = deque([focus])
    atoms = {}
    while queue:
        rows = [incident[value] for value in queue.popleft()]
        for signature in sorted(set.intersection(*(set(row) for row in rows))):
            if prod(len(row[signature]) for row in rows) > 128:
                raise QueryLimit("The incident rows exceed the product bound.")
            for joined in product(*(sorted(row[signature]) for row in rows)):
                terms = []
                for point in zip(*joined, strict=True):
                    if point not in variables:
                        variables[point] = Variable(f"v{len(variables)}")
                        queue.append(point)
                    terms.append(variables[point])
                atoms[Atom(signature[0], tuple(terms))] = None
                if len(atoms) > 128:
                    raise QueryLimit("The reachable product exceeds the query bound.")
    return RelationalPattern(tuple(atoms), outputs) if atoms else None


def predict_shared_labels(
    facts: tuple[Fact, ...], positives: tuple[str, ...], negatives: tuple[str, ...], target: str,
) -> FittingQueries:
    """Infer a unary label from observations about one shared inventory."""
    if any(not 1 <= len(fact.values) <= 8 for fact in facts):
        raise ValueError("Unsupported relation arity.")

    def marked(value: str) -> PointedRelations:
        return PointedRelations(facts, (value,))

    def build(examples: tuple[PointedRelations, ...]) -> RelationalPattern | None:
        return _compacted_product(examples, build=_shared_product)

    return _classify(tuple(map(marked, positives)), tuple(map(marked, negatives)), marked(target), build)


def predict_fitting_queries(
    positives: tuple[PointedRelations, ...],
    negatives: tuple[PointedRelations, ...],
    target: PointedRelations,
) -> FittingQueries:
    """Check agreement over constant-free conjunctive queries on the stated inventories.

    The original product is the most specific fitting query. If it excludes
    the target, adding the target as a hypothetical positive distinguishes a
    forced exclusion from two concrete queries that disagree.
    """
    return _classify(positives, negatives, target, _compacted_product)


def _classify(
    positives: tuple[PointedRelations, ...], negatives: tuple[PointedRelations, ...], target: PointedRelations,
    build: Callable[[tuple[PointedRelations, ...]], RelationalPattern | None],
) -> FittingQueries:
    examples = (*positives, *negatives, target)
    if (not 1 <= len(positives) <= 8 or not 1 <= len(negatives) <= 8
            or not 1 <= len(target.focus) <= 8
            or any(len(example.focus) != len(target.focus) or len(example.facts) > 128 for example in examples)):
        raise ValueError("The examples must have the same supported output shape and bounded inventories.")
    try:
        basis = build(positives)
        if basis is None:
            return FittingQueries("inconsistent")
        if (conflict := _negative_match(basis, negatives)) is not None:
            return FittingQueries("inconsistent", basis, negative_index=conflict[0], witness=conflict[1])
        if (witness := basis.match(target)) is not None:
            return FittingQueries("supported", basis, witness=witness)
        with_target = build((*positives, target))
        if with_target is None:
            return FittingQueries("excluded", basis)
        if (conflict := _negative_match(with_target, negatives)) is not None:
            return FittingQueries("excluded", basis, with_target, negative_index=conflict[0], witness=conflict[1])
        return FittingQueries("underdetermined", basis, with_target)
    except QueryLimit:
        return FittingQueries("bounded")
