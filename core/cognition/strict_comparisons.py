"""Bind strict comparisons and prove a unique extreme in the resulting order."""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    greater: str = Field(min_length=1, max_length=128)
    lesser: str = Field(min_length=1, max_length=128)


class StrictComparisonProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    dimension: str = Field(min_length=1, max_length=128)
    comparisons: list[StrictComparison] = Field(min_length=1, max_length=128)
    find: Literal["maximum", "minimum"] = "maximum"


def prove_comparison_order(problem: StrictComparisonProblem) -> dict[str, Any]:
    """A unique source in a finite acyclic strict order reaches every other item."""
    graph: dict[str, set[str]] = {}
    for comparison in problem.comparisons:
        above, below = comparison.greater, comparison.lesser
        first, second = (above, below) if problem.find == "maximum" else (below, above)
        graph.setdefault(first, set())
        graph.setdefault(second, set()).add(first)
    ordered = TopologicalSorter(graph)
    try:
        ordered.prepare()
    except CycleError as exc:
        return {"status": "unresolved", "cycle": list(exc.args[1])}
    choices = sorted(ordered.get_ready())
    if len(choices) != 1:
        return {"status": "unresolved", "possible": choices}
    return {"status": "proved", "answer": choices[0], "items": len(graph), "direction": problem.find}


def read_strict_comparisons(text: str) -> dict[str, Any] | None:
    """Admit a whole question whose premises all express the same strict order."""
    from core.language.english_grammar import parse

    if len(text) > 4096 or "?" not in text:
        return None
    doc = parse(text)
    if doc is None:
        return None
    comparisons: list[dict[str, str]] = []
    dimension = ""
    question = ""
    for sentence in doc.sents:
        root = sentence.root
        significant = {token.i for token in sentence if not (token.is_space or token.is_punct)}
        if root.lemma_ == "answer" and question:
            # A literal name-only response instruction can accompany the
            # order question. It contributes no premise or new objective.
            if [token.lemma_.lower() for token in sentence if token.i in significant] not in (
                ["answer", "with", "just", "the", "name"], ["answer", "with", "only", "the", "name"],
            ):
                return None
            continue
        if root.lemma_ != "be":
            return None
        subjects = [token for token in root.children if token.dep_ == "nsubj"]
        adjectives = [token for token in root.children if token.dep_ == "acomp" and token.tag_ in {"JJR", "JJS"}]
        if len(subjects) != 1 or len(adjectives) != 1:
            return None
        subject, = subjects
        adjective, = adjectives
        key = adjective.lemma_.lower()
        if dimension and key != dimension:
            return None
        dimension = key
        if sentence.text.rstrip().endswith("?"):
            if (question or adjective.tag_ != "JJS" or subject.lemma_.lower() not in {"who", "what", "which"}
                    or significant != {root.i, subject.i, adjective.i}):
                return None
            question = key
            continue
        relations = [token for token in adjective.children if token.lemma_ == "than" and token.dep_ == "prep"]
        if adjective.tag_ != "JJR" or len(relations) != 1:
            return None
        relation, = relations
        objects = [token for token in relation.children if token.dep_ == "pobj"]
        if len(objects) != 1:
            return None
        target, = objects
        phrases = []
        covered = {root.i, adjective.i, relation.i}
        for head in (subject, target):
            if head.pos_ not in {"NOUN", "PROPN"} or any(
                token != head and token.dep_ not in {"det", "compound", "amod"} for token in head.subtree
            ):
                return None
            span = doc[head.left_edge.i:head.right_edge.i + 1]
            phrases.append(span.text)
            covered.update(token.i for token in span)
        if significant != covered:
            return None
        comparisons.append(dict(zip(("greater", "lesser"), phrases, strict=True)))
    if not question or not comparisons:
        return None
    return {"dimension": dimension, "comparisons": comparisons, "find": "maximum"}
