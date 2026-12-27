"""Expose the same relational inference to structured inputs and prose readers."""

from __future__ import annotations

from collections.abc import Mapping
from math import factorial, prod
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.reasoning.relational_query import Atom, Fact, QueryLimit, Variable, query, verifies_witness

Symbol = Annotated[str, Field(min_length=1, max_length=128)]


class _Form(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class RelationRow(_Form):
    relation: Symbol
    values: list[Symbol] = Field(min_length=1, max_length=8)


class QueryVariable(_Form):
    variable: Symbol


class RelationPattern(_Form):
    relation: Symbol
    terms: list[Symbol | QueryVariable] = Field(min_length=1, max_length=8)


class FiniteRelationalProblem(_Form):
    facts: list[RelationRow] = Field(min_length=1, max_length=512)
    constraints: list[RelationPattern] = Field(min_length=1, max_length=12)
    answers: list[Symbol] = Field(min_length=1, max_length=8)


class FiniteRelationalTransfer(_Form):
    source: FiniteRelationalProblem
    target_facts: list[RelationRow] = Field(min_length=1, max_length=128)


def _facts(rows: list[RelationRow]) -> list[Fact]:
    return [Fact(row.relation, tuple(row.values), (index, index + 1)) for index, row in enumerate(rows)]


def _query(problem: FiniteRelationalProblem) -> tuple[list[Atom], tuple[Variable, ...]]:
    atoms = [Atom(pattern.relation, tuple(Variable(term.variable) if isinstance(term, QueryVariable) else term
                                         for term in pattern.terms)) for pattern in problem.constraints]
    return atoms, tuple(Variable(name) for name in problem.answers)


def work_finite_relational_problem(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    problem = FiniteRelationalProblem.model_validate({k: value for k, value in given.items() if k != "within_s"})
    facts = _facts(problem.facts)
    atoms, answers = _query(problem)
    asked = ", ".join(problem.answers)
    try:
        witnesses = query(facts, atoms, answers)
    except QueryLimit:
        return asked, "The search stopped before it accounted for every possible binding.", (
            "The supplied relations remain available for a smaller query."
        ), {"status": "unresolved"}
    if any(not verifies_witness(witness, facts, atoms, answers) for witness in witnesses):
        raise ValueError("The relational derivation could not be reproduced.")
    rows = [{"values": list(witness.values), "rows": [fact.source[0] for fact in witness.facts]} for witness in witnesses]
    text = "; ".join(", ".join(witness.values) for witness in witnesses) or "No match in the supplied relations"
    return asked, text.rstrip(".") + ".", "The named variables satisfy all supplied constraints together.", {
        "status": "proved", "solutions": rows,
    }


def transfer_finite_relational_problem(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Carry a query across complete, exactly checked renamings of its relations."""
    from core.cognition.structure_mapping import Graph, Relation, map_structures_alternatives

    spec = FiniteRelationalTransfer.model_validate({k: value for k, value in given.items() if k != "within_s"})
    source, target = _facts(spec.source.facts), _facts(spec.target_facts)
    atoms, asked = _query(spec.source)
    label = ", ".join(spec.source.answers)

    def unresolved(reason: str, text: str) -> tuple[str, str, str, dict[str, Any]]:
        return label, text, "The supplied facts do not establish a transferable answer.", {
            "status": "unresolved", "reason": reason,
        }

    source_rows = {(fact.predicate, fact.values) for fact in source}
    target_rows = {(fact.predicate, fact.values) for fact in target}
    left = Graph("source", tuple(Relation(name, values) for name, values in sorted(source_rows)))
    right = Graph("target", tuple(Relation(name, values) for name, values in sorted(target_rows)))
    if len(left.objects) != len(right.objects) or len(source_rows) != len(target_rows):
        return unresolved("different_coverage", "The two relation inventories have different coverage.")
    target_arities = {(name, len(values)) for name, values in target_rows}
    source_arities = {(name, len(values)) for name, values in source_rows}
    candidate_count = prod(
        1 + sum(any((other, arity) in target_arities for relation, arity in source_arities if relation == name)
                for other in {relation for relation, _ in target_arities})
        for name in {relation for relation, _ in source_arities}
    )
    if len(left.objects) > 7 or factorial(len(left.objects)) * candidate_count > 100_000:
        return unresolved("search_bound", "The correspondence search needs a smaller relation inventory.")

    try:
        original = query(source, atoms, asked)
        alternatives = map_structures_alternatives(left, right, max_results=128)
    except QueryLimit:
        return unresolved("query_bound", "The source query reached its search limit.")
    except ValueError:
        return unresolved("correspondence_bound", "The available search could not establish a complete correspondence.")
    if alternatives.truncated:
        return unresolved("mapping_bound", "Too many correspondences remain to verify the transfer.")

    verified = []
    expected = None
    for alignment in alternatives.readings:
        objects, predicates = alignment.mapping, alignment.predicate_mapping
        if (set(objects) != set(left.objects) or set(objects.values()) != set(right.objects)
                or set(predicates) != {name for name, _ in source_rows}):
            continue
        mapped = {(predicates[name], tuple(objects[value] for value in values)) for name, values in source_rows}
        if mapped != target_rows:
            continue
        try:
            mapped_query = [Atom(predicates[atom.predicate], tuple(objects[value] if isinstance(value, str) else value
                                                                    for value in atom.terms)) for atom in atoms]
            checked = query(target, mapped_query, asked)
        except KeyError:
            return unresolved("unmapped_term", "A query term has no observed counterpart.")
        except QueryLimit:
            return unresolved("query_bound", "The target query reached its search limit.")
        predicted = {tuple(objects[value] for value in row.values) for row in original}
        if predicted != {row.values for row in checked} or not all(
            verifies_witness(row, target, mapped_query, asked) for row in checked
        ):
            raise ValueError("The transferred result did not match direct verification in the target.")
        if expected is not None and expected != predicted:
            return unresolved("ambiguous_mapping", "Valid correspondences give different target answers.")
        expected = predicted
        verified.append({"objects": dict(objects), "predicates": dict(predicates),
                         "count": len(checked), "rows": [list(row.values) for row in checked]})
    if expected is None:
        return unresolved("no_exact_mapping", "No exact correspondence preserved the supplied relations.")
    rows = [list(row) for row in sorted(expected)]
    answer = "; ".join(", ".join(row) for row in rows) or "No match in the target relations"
    return label, answer.rstrip(".") + ".", "Every exact correspondence produced the same directly checked target answer.", {
        "status": "proved", "solutions": rows, "verified_mappings": verified,
    }
