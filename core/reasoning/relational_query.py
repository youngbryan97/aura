"""Evaluate positive conjunctive queries over a finite, sourced relation."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Variable:
    name: str


@dataclass(frozen=True, slots=True)
class Fact:
    predicate: str
    values: tuple[str, ...]
    source: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Atom:
    predicate: str
    terms: tuple[str | Variable, ...]


@dataclass(frozen=True, slots=True)
class Witness:
    values: tuple[str, ...]
    facts: tuple[Fact, ...]


class QueryLimit(ValueError):
    """The finite query exceeded its input or search bound."""


def _extend(atom: Atom, fact: Fact, bindings: dict[Variable, str]) -> dict[Variable, str] | None:
    result = bindings.copy()
    for term, value in zip(atom.terms, fact.values, strict=True):
        if isinstance(term, Variable):
            if result.setdefault(term, value) != value:
                return None
        elif term != value:
            return None
    return result


def query(
    facts: Sequence[Fact], atoms: Sequence[Atom], outputs: tuple[Variable, ...], *,
    max_probes: int = 30_000, fixed: Mapping[Variable, str] | None = None,
) -> tuple[Witness, ...]:
    """Project all answers, keeping one supporting tuple of facts per answer.

    Shared variables are equality constraints across argument positions. The
    plan can change with the sizes of the relation buckets. Missing facts
    establish only absence from the supplied relation.
    """
    if not 1 <= len(atoms) <= 128 or len(facts) > 512 or not 1 <= len(outputs) <= 8 or max_probes < 1:
        raise QueryLimit("The relational question is outside the bounded query.")
    variables = {term for atom in atoms for term in atom.terms if isinstance(term, Variable)}
    bound = dict(fixed or {})
    if not set(outputs).union(bound) <= variables:
        raise ValueError("Every answer and pinned variable must occur in a relation.")
    indexed: dict[tuple[str, int], list[Fact]] = defaultdict(list)
    for fact in facts:
        indexed[(fact.predicate, len(fact.values))].append(fact)
    buckets = [indexed[(atom.predicate, len(atom.terms))] for atom in atoms]
    if bound:
        buckets = [[fact for fact in bucket if _extend(atom, fact, bound) is not None]
                   for atom, bucket in zip(atoms, buckets, strict=True)]
    order = sorted(range(len(atoms)), key=lambda index: len(buckets[index]))
    probes = 0
    found = {}
    chosen = {}
    fully_pinned = set(outputs) <= bound.keys()

    def search(depth: int, bindings: dict[Variable, str]) -> None:
        nonlocal probes
        if depth == len(order):
            values = tuple(bindings[output] for output in outputs)
            found.setdefault(values, Witness(values, tuple(chosen[index] for index in range(len(atoms)))))
            return
        index = order[depth]
        for fact in buckets[index]:
            probes += 1
            if probes > max_probes:
                raise QueryLimit("The relational query needs more search.")
            extended = _extend(atoms[index], fact, bindings)
            if extended is not None:
                chosen[index] = fact
                search(depth + 1, extended)
                if fully_pinned and found:
                    return

    search(0, bound)
    return tuple(found[values] for values in sorted(found))


def verifies_witness(witness: Witness, facts: Sequence[Fact], atoms: Sequence[Atom],
                     outputs: tuple[Variable, ...]) -> bool:
    """Check a positive derivation without executing the join."""
    if len(witness.facts) != len(atoms):
        return False
    inventory = set(facts)
    bindings: dict[Variable, str] = {}
    for atom, fact in zip(atoms, witness.facts, strict=True):
        if (fact not in inventory or fact.predicate != atom.predicate
                or len(fact.values) != len(atom.terms)):
            return False
        next_bindings = _extend(atom, fact, bindings)
        if next_bindings is None:
            return False
        bindings = next_bindings
    return all(output in bindings for output in outputs) and witness.values == tuple(bindings[v] for v in outputs)
