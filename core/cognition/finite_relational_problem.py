"""Expose the same relational inference to structured inputs and prose readers."""

from __future__ import annotations

from collections.abc import Mapping
from math import factorial, prod
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.reasoning.relational_induction import PointedRelations, RelationalPattern, predict_fitting_queries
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
    constraints: list[RelationPattern] = Field(min_length=1, max_length=128)
    answers: list[Symbol] = Field(min_length=1, max_length=8)


class FiniteRelationalTransfer(_Form):
    source: FiniteRelationalProblem
    target_facts: list[RelationRow] = Field(min_length=1, max_length=128)


class RelationalExample(_Form):
    facts: list[RelationRow] | None = Field(default=None, max_length=128, exclude_if=lambda value: value is None)
    passage: str | None = Field(default=None, min_length=1, max_length=4096, exclude_if=lambda value: value is None)
    focus: list[Symbol] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def one_inventory(self) -> RelationalExample:
        if (self.facts is None) == (self.passage is None):
            raise ValueError("An example needs either supplied facts or a complete passage.")
        return self

    def pointed_relations(self) -> PointedRelations:
        if self.passage is None:
            return PointedRelations(tuple(_facts(self.facts or [])), tuple(self.focus))
        from core.cognition.stated_references import read_stated_relation_inventory

        if (facts := read_stated_relation_inventory(self.passage)) is None:
            raise ValueError("The full example passage could not be bound to asserted relationships.")
        names = {value for row in facts for value in row.values}
        focused = []
        for term in self.focus:
            name = " ".join(term.casefold().split())
            if name not in names:
                name = name.removeprefix("the ")
            if name not in names:
                raise ValueError("Each focus in a passage must name an observed participant.")
            focused.append(name)
        return PointedRelations(facts, tuple(focused))


class FiniteRelationalInduction(_Form):
    positives: list[RelationalExample] = Field(min_length=1, max_length=8)
    negatives: list[RelationalExample] = Field(min_length=1, max_length=8)
    target: RelationalExample


def _facts(rows: list[RelationRow]) -> list[Fact]:
    return [Fact(row.relation, tuple(row.values), (index, index + 1)) for index, row in enumerate(rows)]


def _query(problem: FiniteRelationalProblem) -> tuple[list[Atom], tuple[Variable, ...]]:
    atoms = [Atom(pattern.relation, tuple(Variable(term.variable) if isinstance(term, QueryVariable) else term
                                         for term in pattern.terms)) for pattern in problem.constraints]
    return atoms, tuple(Variable(name) for name in problem.answers)


def _pattern_record(pattern: RelationalPattern) -> dict[str, Any]:
    return {
        "answers": [variable.name for variable in pattern.outputs],
        "constraints": [
            {"relation": atom.predicate, "terms": [{"variable": term.name} for term in atom.terms]}
            for atom in pattern.atoms
        ],
    }


def work_finite_relational_induction(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    spec = FiniteRelationalInduction.model_validate({k: value for k, value in given.items() if k != "within_s"})
    result = predict_fitting_queries(tuple(example.pointed_relations() for example in spec.positives),
                                   tuple(example.pointed_relations() for example in spec.negatives),
                                   spec.target.pointed_relations())
    evidence = {
        "status": "proved" if result.judgment in {"supported", "excluded"} else "unresolved",
        "scope": "constant-free conjunctive queries on the supplied finite relations",
        "judgment": result.judgment,
    }
    if result.basis is not None:
        evidence["positive_pattern"] = _pattern_record(result.basis)
    if result.with_target is not None:
        evidence["target_included_pattern"] = _pattern_record(result.with_target)
    if result.witness is not None:
        source = "target" if result.negative_index is None else f"negative:{result.negative_index}"
        example = spec.target if result.negative_index is None else spec.negatives[result.negative_index]
        support = ({"spans": [list(fact.source) for fact in result.witness.facts]} if example.passage is not None
                   else {"rows": [fact.source[0] for fact in result.witness.facts]})
        evidence["correspondence"] = {"source": source, **support}
    answer = {
        "supported": "Every conjunctive rule that fits the examples includes the target.",
        "excluded": "Every conjunctive rule that fits the examples excludes the target.",
        "underdetermined": "Two conjunctive rules fit the examples and disagree about the target.",
        "inconsistent": "No conjunctive rule of this form fits the examples.",
        "bounded": "The search ended before settling what the examples imply.",
    }[result.judgment]
    return ", ".join(spec.target.focus), answer, (
        "I checked the product of the positive examples, and when needed the product with the target included, "
        "against the supplied facts."
    ), evidence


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
