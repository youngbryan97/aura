"""F23, point 23: a word problem's order is read in any degree and its opposite, by two parses that must agree, and what
the reader writes down is measured apart from the answer proved from it."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.cognition.strict_comparisons import (
    StrictComparisonProblem,
    prove_comparison_order,
    read_strict_comparisons,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def wordnet():
    from core.language.what_a_word_names import opposites

    if opposites("old") is None:
        pytest.skip("WordNet's adjectives are not here")


def _answer(text: str) -> str | None:
    bound = read_strict_comparisons(text)
    return prove_comparison_order(StrictComparisonProblem.model_validate(bound)).get("answer") if bound else None


def test_wordnet_gives_opposites_and_the_word_a_degree_is_of(wordnet):
    from core.language.what_a_word_names import degree_of, opposites

    assert "young" in opposites("old") and "slow" in opposites("fast") and "old" in opposites("young")
    assert opposites("purple") == frozenset()
    assert degree_of("highest") == {"high"} and degree_of("bigger") == {"big"} and degree_of("better") == {"good", "well"}
    assert "deep" in degree_of("deeper") and degree_of("blorker") == frozenset()


@pytest.mark.parametrize(("question", "answer"), [
    ("Fen is older than Dita, and Dita is younger than Gia. Who is the youngest of the three?", "Dita"),
    ("Mara runs faster than Juno. Juno runs faster than Ivo. Who runs slowest?", "Ivo"),
    ("The box is heavier than the crate. The crate is heavier than the bag. Which is the lightest?", "the bag"),
    ("Mount Ash is higher than Mount Birch. Mount Birch is higher than Mount Cedar. Which is the lowest?", "Mount Cedar"),
    ("Iris is younger than Jon. Kim is younger than Iris. Who is the oldest?", "Jon"),
])
def test_an_order_said_in_a_degree_and_its_opposite_is_read(wordnet, question, answer):
    assert _answer(question) == answer


@pytest.mark.parametrize("question", [
    "Fen is not older than Dita. Who is oldest?",
    "Fen is taller than Dita. Dita is older than Gia. Who is tallest?",
    "Fen is older than Dita. Dita is older than Gia. Is Fen the oldest?",
    "Fen is older than Dita. Dita is older than Gia. Who is the second oldest?",
    "Fen is as old as Dita. Dita is older than Gia. Who is youngest?",
    "Fen is more patient than Dita. Who is the most patient?",
])
def test_what_states_no_one_strict_order_is_not_read(wordnet, question):
    assert read_strict_comparisons(question) is None


def test_a_name_capitalised_at_a_sentences_start_is_the_thing_named_elsewhere(wordnet):
    bound = read_strict_comparisons("Gold is denser than iron. Iron is denser than water. What is densest?")
    assert bound is not None
    assert [(c["greater"], c["lesser"]) for c in bound["comparisons"]] == [("Gold", "iron"), ("iron", "water")]
    assert _answer("Gold is denser than iron. Iron is denser than water. What is densest?") == "Gold"


def test_two_parses_that_read_an_order_differently_admit_nothing(monkeypatch):
    from core.cognition import strict_comparisons
    from core.language import english_grammar

    first = {"dimension": "good", "comparisons": [{"greater": "A", "lesser": "B"}], "find": "maximum"}
    second = {**first, "dimension": "well"}
    docs = {None: "first", english_grammar.UNIVERSAL: "second"}
    monkeypatch.setattr(english_grammar, "parse", lambda text, name=None: docs[name])
    monkeypatch.setattr(strict_comparisons, "_read", lambda doc: {"first": first, "second": second}[doc])
    assert read_strict_comparisons("A is better than B. Who is best?") is None
    monkeypatch.setattr(strict_comparisons, "_read", lambda doc: first)
    assert read_strict_comparisons("A is better than B. Who is best?") == first
    docs[english_grammar.UNIVERSAL] = None
    monkeypatch.setattr(strict_comparisons, "_read", lambda doc: first if doc == "first" else pytest.fail("read"))
    assert read_strict_comparisons("A is better than B. Who is best?") == first


@pytest.mark.parametrize("name", ["comparison_word_problems_20261218.json",
                                  "comparison_word_problems_20261218_second.json"])
def test_each_written_formalization_proves_the_answer_written_beside_it(name):
    cases = json.loads((FIXTURES / name).read_text("utf-8"))["cases"]
    for case in cases:
        if case["reading"] is None:
            assert case["answer"] is None
            continue
        proof = prove_comparison_order(StrictComparisonProblem.model_validate(case["reading"]))
        assert proof.get("answer") == case["answer"], case["text"]


def test_a_proved_order_carries_the_fewest_premises_that_prove_it():
    problem = StrictComparisonProblem.model_validate({"dimension": "old", "find": "maximum", "comparisons": [
        {"greater": "A", "lesser": "B"}, {"greater": "B", "lesser": "C"},
        {"greater": "A", "lesser": "C"}, {"greater": "C", "lesser": "D"}]})
    proof = prove_comparison_order(problem)
    assert proof["answer"] == "A"
    assert proof["premises"] == [{"greater": "A", "lesser": "B"}, {"greater": "A", "lesser": "C"},
                                 {"greater": "C", "lesser": "D"}]


@pytest.mark.parametrize("name", ["comparison_word_problems_20261218.json",
                                  "comparison_word_problems_20261218_second.json"])
def test_the_premises_alone_prove_the_same_answer(name):
    for case in json.loads((FIXTURES / name).read_text("utf-8"))["cases"]:
        if case["answer"] is None:
            continue
        problem = StrictComparisonProblem.model_validate(case["reading"])
        proof = prove_comparison_order(problem)
        alone = prove_comparison_order(problem.model_copy(update={"comparisons": [
            c for c in problem.comparisons if {"greater": c.greater, "lesser": c.lesser} in proof["premises"]]}))
        assert alone["answer"] == proof["answer"] and alone["items"] == proof["items"], case["text"]
        assert len(proof["premises"]) == proof["items"] - 1
