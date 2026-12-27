"""Expose the same relational inference to structured inputs and prose readers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.reasoning.relational_induction import PointedRelations, RelationalPattern, predict_fitting_queries
from core.reasoning.relational_query import Atom, DistinctGroup, Fact, QueryLimit, Variable, query, verifies_witness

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
    all_different: list[Annotated[list[Symbol | QueryVariable], Field(min_length=2, max_length=8)]] | None = Field(
        default=None, max_length=16, exclude_if=lambda value: value is None,
    )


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


def _terms(values: list[Symbol | QueryVariable]) -> tuple[str | Variable, ...]:
    return tuple(Variable(term.variable) if isinstance(term, QueryVariable) else term for term in values)


def _query(problem: FiniteRelationalProblem) -> tuple[list[Atom], tuple[Variable, ...], tuple[DistinctGroup, ...]]:
    atoms = [Atom(pattern.relation, _terms(pattern.terms)) for pattern in problem.constraints]
    return atoms, tuple(Variable(name) for name in problem.answers), tuple(_terms(row) for row in problem.all_different or ())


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
    atoms, answers, distinct = _query(problem)
    asked = ", ".join(problem.answers)
    try:
        witnesses = query(facts, atoms, answers, distinct=distinct)
    except QueryLimit:
        return asked, "The search stopped before it accounted for every possible binding.", (
            "The supplied relations remain available for a smaller query."
        ), {"status": "unresolved"}
    if any(not verifies_witness(witness, facts, atoms, answers, distinct=distinct) for witness in witnesses):
        raise ValueError("The relational derivation could not be reproduced.")
    rows = [{"values": list(witness.values), "rows": [fact.source[0] for fact in witness.facts]} for witness in witnesses]
    text = "; ".join(", ".join(witness.values) for witness in witnesses) or "No match in the supplied relations"
    return asked, text.rstrip(".") + ".", "The named variables satisfy all supplied constraints together.", {
        "status": "proved", "solutions": rows,
    }


def transfer_finite_relational_problem(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Carry a query across complete, exactly checked renamings of its relations."""
    from core.reasoning.relational_correspondence import exact_correspondences

    spec = FiniteRelationalTransfer.model_validate({k: value for k, value in given.items() if k != "within_s"})
    source, target = _facts(spec.source.facts), _facts(spec.target_facts)
    atoms, asked, distinct = _query(spec.source)
    label = ", ".join(spec.source.answers)

    def unresolved(reason: str, text: str) -> tuple[str, str, str, dict[str, Any]]:
        return label, text, "The supplied facts do not establish a transferable answer.", {
            "status": "unresolved", "reason": reason,
        }

    source_rows = {(fact.predicate, fact.values) for fact in source}
    target_rows = {(fact.predicate, fact.values) for fact in target}
    source_objects = {value for _, row in source_rows for value in row}
    target_objects = {value for _, row in target_rows for value in row}
    if len(source_objects) != len(target_objects) or len(source_rows) != len(target_rows):
        return unresolved("different_coverage", "The two relation inventories have different coverage.")

    try:
        original = query(source, atoms, asked, distinct=distinct)
    except QueryLimit:
        return unresolved("query_bound", "The source query reached its search limit.")
    alternatives = exact_correspondences(source_rows, target_rows)
    by_query = not alternatives.complete
    if by_query:
        terms = (*distinct, *(atom.terms for atom in atoms))
        query_symbols = ({term for row in terms for term in row if isinstance(term, str)},
                         {atom.predicate for atom in atoms})
        try:
            alternatives = exact_correspondences(source_rows, target_rows, query_symbols=query_symbols)
        except ValueError:
            return unresolved("unmapped_term", "A query term has no observed counterpart.")
    if alternatives.reason == "mapping_bound":
        return unresolved("mapping_bound", "Too many correspondences remain to verify the transfer.")
    if not alternatives.complete:
        return unresolved("search_bound", "The correspondence search stopped before checking every possibility.")

    verified = []
    expected = None
    # Preserve the original ordering of fully enumerated receipts for replay.
    ordered = sorted(alternatives.mappings, key=lambda match: (
        tuple(match.objects[key] for key in sorted(match.objects)),
        sum(key != value for key, value in match.predicates.items()),
        tuple(match.predicates[key] for key in sorted(match.predicates)),
    ))
    for alignment in ordered:
        objects, predicates = alignment.objects, alignment.predicates

        def translate(terms: DistinctGroup) -> DistinctGroup:
            return tuple(objects[term] if isinstance(term, str) else term for term in terms)

        try:
            mapped_query = [Atom(predicates[atom.predicate], translate(atom.terms)) for atom in atoms]
            mapped_distinct = tuple(translate(group) for group in distinct)
            checked = query(target, mapped_query, asked, distinct=mapped_distinct)
        except KeyError:
            return unresolved("unmapped_term", "A query term has no observed counterpart.")
        except QueryLimit:
            return unresolved("query_bound", "The target query reached its search limit.")
        predicted = {tuple(objects[value] for value in row.values) for row in original}
        if predicted != {row.values for row in checked} or not all(
            verifies_witness(row, target, mapped_query, asked, distinct=mapped_distinct) for row in checked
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
    evidence = {"status": "proved", "solutions": rows, "verified_mappings": verified}
    if by_query:
        evidence["mapping_scope"] = "one_exact_witness_per_query_binding"
        method = "Every distinct translation of the query produced the same directly checked target answer."
    else:
        method = "Every exact correspondence produced the same directly checked target answer."
    return label, answer.rstrip(".") + ".", method, evidence
