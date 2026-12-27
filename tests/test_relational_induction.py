"""Check learning from example structure, including rules that disagree."""

from itertools import product
from random import Random

import pytest

from core.reasoning.relational_induction import PointedRelations, predict_fitting_queries, predict_shared_labels
from core.reasoning.relational_query import Fact


def _example(focus, *rows):
    return PointedRelations(tuple(Fact(name, tuple(values), (index, index + 1))
                                 for index, (name, *values) in enumerate(rows)), tuple(focus))


@pytest.mark.parametrize("predicates", [
    ("assembled", "includes", "painted"),
    ("calls", "writes_to", "versioned"),
    ("follows", "traverses", "surveyed"),
])
def test_novel_fact_names_and_entities_preserve_learning_from_contrast(predicates):
    first, second, cue = predicates
    a = _example(("a",), (first, "a", "b"), (second, "b", "c"), (cue, "a"))
    b = _example(("d",), (second, "e", "f"), (first, "d", "e"), (cue, "d"))
    negative = _example(("g",), (first, "g", "h"), (second, "i", "j"), (cue, "g"))
    target = _example(("k",), (first, "k", "l"), (second, "l", "m"))
    ambiguous = predict_fitting_queries((a, b), (negative,), target)
    assert ambiguous.judgment == "underdetermined"
    accepts, rejects = ambiguous.with_target, ambiguous.basis
    assert all(rule.match(a) and rule.match(b) and not rule.match(negative) for rule in (accepts, rejects))
    assert accepts.match(target) and not rejects.match(target)

    decue = _example(("u",), (first, "u", "v"), (second, "v", "w"))
    settled = predict_fitting_queries((a, b, decue), (negative,), target)
    assert settled.judgment == "supported" and settled.witness.values == target.focus
    assert {row.predicate for row in settled.witness.facts} == {first, second}

    broken = _example(("k",), (first, "k", "l"), (second, "m", "l"), (cue, "k"))
    comparison = _example(("p",), (first, "p", "q"), (second, "r", "q"), (cue, "p"))
    excluded = predict_fitting_queries((a, b), (comparison,), broken)
    assert excluded.judgment == "excluded" and excluded.negative_index == 0
    assert excluded.witness.values == comparison.focus


def test_a_distinguished_position_is_part_of_the_induced_relation():
    yes = _example(("a", "a"), ("p", "a", "a"))
    paired = _example(("b", "c"), ("p", "b", "c"))
    no = _example(("c", "b"), ("p", "b", "c"))
    assert predict_fitting_queries((yes, paired), (no,), paired).judgment == "supported"
    assert predict_fitting_queries((yes, paired), (no,), no).judgment == "excluded"
    assert predict_fitting_queries((yes,), (yes,), paired).judgment == "inconsistent"


def test_size_bound_never_turns_an_unexamined_product_into_exclusion():
    rows = tuple(("p", str(index)) for index in range(12))
    first = _example(("0",), *rows, ("r", "0"))
    second = _example(("0",), *rows, ("q", "0"))
    absent = _example(("below",), ("q", "below"))
    assert predict_fitting_queries((first, second), (absent,), absent).judgment == "bounded"


def test_verified_correspondence_can_remove_redundant_positive_inventories():
    compact = _example(("a",), ("p", "a", "b"), *(("p", str(i), "b") for i in range(11)))
    expanded = _example(("u",), ("p", "u", "v"), ("site", "z"), *(("p", str(i), "v") for i in range(11)))
    negative = _example(("no",), ("p", "out", "no"))
    target = _example(("t",), ("p", "t", "s"))
    result = predict_fitting_queries((expanded, compact), (negative,), target)
    assert result.judgment == "supported" and result.basis.match(compact) and result.basis.match(expanded)
    assert len(result.basis.atoms) == len(compact.facts)


def test_the_learned_pattern_reuses_the_existing_query_contract_on_fresh_entities():
    from core.cognition.finite_relational_problem import work_finite_relational_induction, work_finite_relational_problem

    facts = [
        {"relation": "adjoins", "values": ["mesa", "path"]},
        {"relation": "serves", "values": ["path", "camp"]},
        {"relation": "adjoins", "values": ["pond", "bank"]},
        {"relation": "serves", "values": ["water", "camp"]},
    ]
    inputs = {
        "positives": [{"facts": facts[:2], "focus": ["mesa"]}],
        "negatives": [{"facts": facts, "focus": ["pond"]}],
        "target": {"facts": facts, "focus": ["mesa"]},
    }
    learned = work_finite_relational_induction(inputs)[-1]
    renamed = [{"relation": row["relation"], "values": [f"new {value}" for value in row["values"]]} for row in facts]
    replay = work_finite_relational_problem({"facts": renamed, **learned["positive_pattern"]})[-1]
    assert replay["solutions"] == [{"values": ["new mesa"], "rows": [0, 1]}]


def test_reachable_product_preserves_full_predictions_in_shared_worlds():
    rng = Random(4018)
    possible = [("p", x) for x in "abcd"] + [("q", *pair) for pair in product("abcd", repeat=2)]
    checked = 0
    for _ in range(220):
        facts = _example(("a",), *rng.sample(possible, rng.randint(2, 9))).facts
        a, b, c, d = (PointedRelations(facts, (x,)) for x in "abcd")
        full = predict_fitting_queries((a, b), (c,), d)
        rooted = predict_shared_labels(facts, ("a", "b"), ("c",), "d")
        if full.judgment != "bounded":
            assert rooted.judgment == full.judgment
            checked += 1
    assert checked > 135


def test_unrelated_facts_do_not_fill_the_search_budget_or_enter_the_pattern():
    actors = ("a", "b", "c", "d", "target")
    rows = [("visit", x, x + "-1") for x in (*actors, "other")]
    rows += [("return", x + "-1", x) for x in actors]
    rows += [("visit", f"else{i}", f"another{i}") for i in range(110)]
    decision = predict_shared_labels(_example((), *rows).facts, actors[:-1], ("other",), actors[-1])
    assert decision.judgment == "supported"
    assert len(decision.basis.atoms) == 2
    dense = _example((), *(("visit", x, str(i)) for x in actors for i in range(6)),
                     *((f"private-{x}", x) for x in actors))
    assert predict_shared_labels(dense.facts, actors[:-1], ("other",), actors[-1]).judgment == "bounded"


def _oracle_product(examples):
    universes = [sorted({value for fact in example.facts for value in fact.values}) for example in examples]
    vectors = tuple(product(*universes))
    relations = [{(fact.predicate, fact.values) for fact in example.facts} for example in examples]
    rows = [(name, terms) for name, arity in (("p", 1), ("q", 2)) for terms in product(vectors, repeat=arity)
            if all((name, column) in relation for column, relation in zip(zip(*terms), relations, strict=True))]
    subjects = {value for _, terms in rows for value in terms}
    focus = tuple(example.focus[0] for example in examples)
    return (rows, sorted(subjects), focus) if focus in subjects else None


def _oracle_maps(pattern, model):
    rows, names, focus = pattern
    facts = {(fact.predicate, fact.values) for fact in model.facts}
    values = sorted({value for _, term in facts for value in term})
    for interpretation in product(values, repeat=len(names)):
        assign = dict(zip(names, interpretation, strict=True))
        if assign[focus] == model.focus[0] and all(
            (name, tuple(assign[value] for value in args)) in facts for name, args in rows
        ):
            return True
    return False


def test_predictions_match_exhaustive_maps_for_small_generated_inventories():
    rng = Random(9585)
    possible = [("p", "0"), ("p", "1"), *(("q", *column) for column in product("01", repeat=2))]
    for _ in range(85):
        positives, negative, target = tuple(
            _example((rng.choice("01"),), *(row for row in possible if rng.randrange(2))) for _ in range(3)
        )
        original = _oracle_product((positives,))
        augmented = _oracle_product((positives, target))
        if original is None or _oracle_maps(original, negative):
            expected = "inconsistent"
        elif _oracle_maps(original, target):
            expected = "supported"
        elif augmented is None or _oracle_maps(augmented, negative):
            expected = "excluded"
        else:
            expected = "underdetermined"
        assert predict_fitting_queries((positives,), (negative,), target).judgment == expected


@pytest.mark.usefixtures("grammars_loaded")
def test_rule_induction_from_passages_reuses_the_same_checks_and_retains_spans():
    from core.cognition.finite_relational_problem import work_finite_relational_induction

    scenes = {
        "positives": [
            {"passage": '“Disk A” was catalogued by Mila. Mila filed “Ledger A”.', "focus": ["Disk A"]},
            {"facts": [{"relation": "catalogue", "values": ["me", "record"]},
                       {"relation": "file", "values": ["me", "log"]}], "focus": ["record"]},
        ],
        "negatives": [
            {"passage": 'Ira catalogued “Disk C”. “Ledger B” was filed by Ben.', "focus": ["Disk C"]},
        ],
        "target": {"passage": 'Hana catalogued “The Disk”. “Tape D” was filed by Hana.', "focus": ["The Disk"]},
    }
    _, _, _, evidence = work_finite_relational_induction(scenes)
    assert evidence["judgment"] == "supported"
    spans = evidence["correspondence"]["spans"]
    target = scenes["target"]["passage"]
    assert {target[a:b].strip() for a, b in spans} == {
        'Hana catalogued “The Disk”.', '“Tape D” was filed by Hana.',
    }
    scenes["target"]["passage"] = target.replace("was filed", "might have been filed")
    with pytest.raises(ValueError, match="full example passage"):
        work_finite_relational_induction(scenes)


@pytest.mark.asyncio
async def test_registered_induction_checks_the_worker_receipt_against_the_examples():
    import json

    from core.cognition.native_problem import work_out_native_problem
    from core.cognition.worked_apart import passes_required_replay

    def scene(first, second):
        return {"facts": [{"relation": "links", "values": [first, second]}], "focus": [first]}

    engine = "finite relational induction"
    inputs = {
        "positives": [scene("s", "t")],
        "negatives": [{"facts": scene("v", "w")["facts"], "focus": ["w"]}],
        "target": scene("r", "q"),
    }
    text = json.dumps({"schema": "aura.native_problem.v1", "backend": engine, "inputs": inputs})
    response = await work_out_native_problem(text, within_s=12.0)
    assert response is not None and response.complete
    receipt = response.receipt
    evidence = receipt["worker_evidence"]
    assert evidence["judgment"] == "supported"
    forged = {**evidence, "judgment": "excluded"}
    assert not passes_required_replay(engine, inputs, (receipt["asked"], receipt["answer"], receipt["method"], forged))
