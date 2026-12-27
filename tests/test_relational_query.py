"""Check compositional joins independently of wording and vocabulary."""

from dataclasses import replace
from itertools import permutations, product
from random import Random

import pytest

from core.cognition.finite_relational_problem import transfer_finite_relational_problem
from core.reasoning.relational_correspondence import exact_correspondences
from core.reasoning.relational_query import Atom, Fact, QueryLimit, Variable, query, verifies_witness


def test_pinned_chain_uses_indexed_overlap_and_keeps_original_fact_order():
    a, b, c, d = map(Variable, "abcd")
    edges = [Fact("link", (str(i), str(i + 1)), (i, i + 1)) for i in range(90)]
    atoms = [Atom("link", args) for args in ((b, c), (c, d), (a, b))]
    answer, = query(edges, atoms, (a, d), fixed={a: "70"}, max_probes=3)
    assert answer.values == ("70", "73")
    assert [row.source[0] for row in answer.facts] == [71, 72, 70]
    assert verifies_witness(answer, edges, atoms, (a, d))
    assert not query(edges, atoms, (a, d), fixed={a: "70", d: "72"})


def test_join_is_invariant_under_relation_entity_and_variable_renaming():
    a, b, c = (Variable(name) for name in "abc")
    facts = (
        Fact("x", ("1", "2"), (0, 1)),
        Fact("y", ("2", "3"), (2, 3)),
        Fact("z", ("3", "1"), (4, 5)),
        Fact("z", ("3", "4"), (6, 7)),
    )
    atoms = (Atom("x", (a, b)), Atom("y", (b, c)), Atom("z", (c, a)))
    proof, = query(facts, atoms, (a, c))
    assert proof.values == ("1", "3") and verifies_witness(proof, facts, atoms, (a, c))
    assert not verifies_witness(replace(proof, facts=(*proof.facts[:-1], facts[-1])), facts, atoms, (a, c))

    relation_names = {"x": "archives", "y": "manufactures", "z": "dispatches"}
    entity_names = {"1": "office", "2": "site", "3": "product", "4": "decoy"}
    variables = {a: Variable("origin"), b: Variable("handoff"), c: Variable("target")}
    renamed = [Fact(relation_names[f.predicate], tuple(entity_names[v] for v in f.values), f.source) for f in facts]
    questions = [Atom(relation_names[atom.predicate], tuple(variables[v] for v in atom.terms)) for atom in atoms]
    transformed, = query(renamed[::-1], questions[::-1], (variables[a], variables[c]))
    assert transformed.values == tuple(entity_names[value] for value in proof.values)
    assert {fact.source for fact in transformed.facts} == {fact.source for fact in proof.facts}


def test_generated_joins_match_an_independent_assignment_oracle():
    rng = Random(2772)
    values = tuple("0123")
    a, b, c = (Variable(name) for name in "abc")
    for _ in range(100):
        facts = tuple(Fact(name, (first, second), (i, i + 1)) for i, (name, first, second) in
                      enumerate(product(("p", "q", "r"), values, values)) if rng.randrange(4) == 0)
        inventory = {(fact.predicate, fact.values) for fact in facts}
        atoms = tuple(Atom(name, tuple(rng.choices((a, b, c, "0"), k=2))) for name in ("p", "q", "r"))
        expected = set()
        for assignment in product(values, repeat=3):
            given = dict(zip((a, b, c), assignment, strict=True))
            if all((atom.predicate, tuple(given.get(term, term) for term in atom.terms)) in inventory for atom in atoms):
                expected.add(assignment[0])
        if not any(a in atom.terms for atom in atoms):
            continue
        witnesses = query(facts, atoms, (a,))
        assert {witness.values[0] for witness in witnesses} == expected
        assert all(verifies_witness(witness, facts, atoms, (a,)) for witness in witnesses)


def test_an_incomplete_search_does_not_return_an_empty_or_partial_answer():
    a = Variable("a")
    facts = tuple(Fact("p", (str(i),), (i, i + 1)) for i in range(10))
    with pytest.raises(QueryLimit):
        query(facts, (Atom("p", (a,)),), (a,), max_probes=3)


@pytest.mark.asyncio
async def test_registered_reasoning_replays_results_from_structured_non_language_facts():
    import json

    from core.cognition.native_problem import work_out_native_problem
    from core.cognition.worked_apart import passes_required_replay

    def variable(name):
        return {"variable": name}
    inputs = {
        "facts": [
            {"relation": "authorized", "values": ["visitor", "taking"]},
            {"relation": "uses", "values": ["taking", "trolley"]},
            {"relation": "capacity", "values": ["trolley", "roomy"]},
            {"relation": "capacity", "values": ["crate", "roomy"]},
        ],
        "constraints": [
            {"relation": "authorized", "terms": ["visitor", variable("activity")]},
            {"relation": "uses", "terms": [variable("activity"), variable("resource")]},
            {"relation": "capacity", "terms": [variable("resource"), "roomy"]},
        ],
        "answers": ["resource"],
    }
    backend = "finite relational question"
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs})
    result = await work_out_native_problem(request, within_s=10.0)
    assert result and result.complete
    receipt = result.receipt
    assert receipt["worker_evidence"]["solutions"] == [{"values": ["trolley"], "rows": [0, 1, 2]}]
    forged = {"status": "proved", "solutions": [{"values": ["crate"], "rows": [0, 1, 3]}]}
    assert not passes_required_replay(backend, inputs, (receipt["asked"], receipt["answer"], receipt["method"], forged))


def _transfer(source, target, constraints, *, all_different=None):
    def rows(graph):
        return [{"relation": name, "values": list(values)} for name, *values in graph]

    return transfer_finite_relational_problem({
        "source": {"facts": rows(source), "constraints": [
            {"relation": name, "terms": [{"variable": "answer"} if item is None else item for item in values]}
            for name, *values in constraints],
                   "answers": ["answer"], "all_different": all_different},
        "target_facts": rows(target),
    })[-1]


def test_the_query_transports_to_a_disjoint_vocabulary_and_rechecks_the_target():
    source = [("stored", "shed", "battery"), ("stored", "shed", "gate"),
              ("supports", "battery", "pump"), ("supports", "gate", "battery")]
    target = [("authors", "chapter", "volume"), ("authors", "index", "chapter"),
              ("includes", "collection", "index"), ("includes", "collection", "chapter")]
    checked = _transfer(source, target, [("stored", "shed", None), ("supports", None, "pump")])
    assert checked["status"] == "proved" and checked["solutions"] == [["chapter"]]
    mapping, = checked["verified_mappings"]
    assert mapping["predicates"] == {"stored": "includes", "supports": "authors"}
    broken = [*target[:-1], ("includes", "archive", "chapter")]
    assert _transfer(source, broken, [("stored", "shed", None)])["status"] == "unresolved"


def test_symmetry_can_preserve_an_answer_set_or_leave_a_particular_binding_unresolved():
    source = [("in", "box", "green"), ("in", "box", "amber"), ("reflects", "green", "amber"),
              ("reflects", "amber", "green")]
    target = [("assigned", "team", "ash"), ("assigned", "team", "birch"), ("pairs", "ash", "birch"),
              ("pairs", "birch", "ash")]
    consensus = _transfer(source, target, [("in", "box", None)])
    assert consensus["solutions"] == [["ash"], ["birch"]]
    assert len(consensus["verified_mappings"]) == 2
    disagree = _transfer(source, target, [("reflects", "green", None)])
    assert disagree["reason"] == "ambiguous_mapping" and "solutions" not in disagree


def test_partition_refinement_transports_a_query_across_forty_renamed_objects():
    count = 40
    source = [("followed_by", f"station {i}", f"station {i + 1}") for i in range(count - 1)]
    target = [("passes_to", f"stage {count - i}", f"stage {count - i - 1}") for i in range(count - 1)]
    result = _transfer(source, target[::-1], [("followed_by", "station 17", None)])
    assert result["status"] == "proved" and result["solutions"] == [["stage 22"]]

    # Change the direction of one middle incidence without removing any object.
    changed = [*target[:14], ("passes_to", "stage 25", "stage 26"), *target[15:]]
    rejected = _transfer(source, changed, [("followed_by", "station 17", None)])
    assert rejected["reason"] == "no_exact_mapping"


def test_refinement_and_branching_match_independent_small_bijection_search():
    universe = [(predicate, (a, b)) for predicate in ("contains", "touches") for a, b in product("abc", repeat=2)]
    universe += [("contains", (a,)) for a in "abc"]
    rng = Random(712)

    def fingerprint(objects, predicates):
        return tuple(sorted(objects.items())), tuple(sorted(predicates.items()))

    def brute(left, right):
        objects = sorted({value for _, row in left for value in row})
        target_objects = {value for _, row in right for value in row}
        predicates = sorted({name for name, _ in left})
        target_predicates = {name for name, _ in right}
        if (len(objects), len(predicates)) != (len(target_objects), len(target_predicates)):
            return set()
        found = set()
        for image, names in product(permutations(target_objects), permutations(target_predicates)):
            values = dict(zip(objects, image, strict=True))
            labels = dict(zip(predicates, names, strict=True))
            if {(labels[name], tuple(values[value] for value in row)) for name, row in left} == right:
                found.add(fingerprint(values, labels))
        return found

    objects = dict(zip("abc", "zyx", strict=True))
    predicates = {"contains": "feeds", "touches": "blocks"}
    for count in range(1, len(universe)):
        source = set(rng.sample(universe, count))
        target = {(predicates[name], tuple(objects[value] for value in row)) for name, row in source}
        unrelated = set(rng.sample(universe, count))
        for trial in (target, unrelated):
            result = exact_correspondences(source, trial)
            assert result.complete
            assert {fingerprint(item.objects, item.predicates) for item in result.mappings} == brute(source, trial)


def test_ambiguous_or_budgeted_correspondences_remain_explicit():
    source = {("has", (name,)) for name in "abc"}
    target = {("holds", (name,)) for name in "xyz"}
    assert len(exact_correspondences(source, target).mappings) == 6
    cut = exact_correspondences(source, target, max_mappings=1)
    assert not cut.complete and cut.reason == "mapping_bound" and len(cut.mappings) == 1
    bounded = exact_correspondences(source, target, work_limit=1)
    assert not bounded.complete and bounded.reason == "search_bound" and not bounded.mappings


def test_interchangeable_entities_count_once_per_distinct_translation_of_the_query():
    # The other objects can be permuted in over a trillion ways without
    # changing how the predicate in this query is translated.
    source = [("holds", f"component {i}") for i in range(20)]
    target = [("includes", f"part {i}") for i in range(20)]
    consensus = _transfer(source, target, [("holds", None)])
    assert consensus["status"] == "proved" and consensus["mapping_scope"] == "one_exact_witness_per_query_binding"
    assert len(consensus["verified_mappings"]) == 1
    assert set(map(tuple, consensus["solutions"])) == {(f"part {i}",) for i in range(20)}

    source = [("holds", f"component {i}") for i in range(10)] + [("other holds", f"piece {i}") for i in range(10)]
    target = [("includes", f"part {i}") for i in range(10)] + [("fits", f"material {i}") for i in range(10)]
    different = _transfer(source, target, [("holds", None)])
    assert different["reason"] == "ambiguous_mapping"


def test_distinct_assignments_use_the_same_constraints_during_search_and_witness_replay():
    first, second = Variable("first"), Variable("second")
    facts = (Fact("offers", ("station", "east"), (0, 1)), Fact("offers", ("station", "west"), (1, 2)),
             Fact("offers", ("station", "north"), (2, 3)))
    atoms = (Atom("offers", ("station", first)), Atom("offers", ("station", second)))
    distinct = ((first, second, "north"),)
    legal = query(facts, atoms, (first, second), distinct=distinct)
    assert [row.values for row in legal] == [("east", "west"), ("west", "east")]
    assert all(verifies_witness(row, facts, atoms, (first, second), distinct=distinct) for row in legal)

    forged, = query(facts, atoms, (first, second), fixed={first: "east", second: "east"})
    assert not verifies_witness(forged, facts, atoms, (first, second), distinct=distinct)
    assert not query(facts, atoms, (first,), distinct=((first, first),))
    assert not query(facts, atoms, (first,), fixed={first: "north"}, distinct=distinct)
    with pytest.raises(ValueError, match="distinctness constraint"):
        query(facts, atoms, (first,), distinct=((first, Variable("unbound")),))


def test_relational_transfer_maps_excluded_constants_and_leaves_symmetric_exclusions_open():
    source = [("holds", "station", "blue"), ("holds", "station", "green"), ("marked", "blue")]
    target = [("includes", "depot", "second"), ("includes", "depot", "third"), ("printed", "second")]
    excluded = [[{"variable": "answer"}, "blue"]]
    result = _transfer(source, target, [("holds", "station", None)], all_different=excluded)
    assert result["solutions"] == [["third"]]

    source = [("holds", f"component {i}") for i in range(16)]
    target = [("includes", f"part {i}") for i in range(16)]
    different = _transfer(source, target, [("holds", None)], all_different=[[{"variable": "answer"}, "component 0"]])
    assert different["reason"] == "ambiguous_mapping"
