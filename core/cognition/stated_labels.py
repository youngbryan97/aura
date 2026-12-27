"""Infer the meaning of a repeated unary predicate from examples in one passage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.cognition.finite_relational_problem import pattern_record
from core.cognition.stated_references import (
    Entity,
    _entity,
    _marked_names,
    read_stated_relation_inventory,
    statement_spans,
)
from core.language.action_authority import action_source
from core.language.english_grammar import parse
from core.reasoning.relational_induction import FittingQueries, predict_shared_labels
from core.reasoning.relational_query import Fact

Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class LabelReading:
    answers: tuple[tuple[Span, str], ...]
    how: str
    certificate: dict[str, Any]
    resolved: bool


@dataclass(frozen=True, slots=True)
class _Label:
    subject: Entity
    predicate: tuple[str, str]
    positive: bool


def _label(clause: str, *, question: bool) -> _Label | None:
    """Account for subject, polarity, auxiliary and a verb or copular complement."""
    if not clause.endswith("?" if question else "."):
        return None
    names = _marked_names(clause)
    if names is None:
        return None
    marked, quoted = names
    if any(mark in marked for mark in ('"', "“", "”")):
        return None
    doc = parse(marked)
    if doc is None or len(sentences := tuple(doc.sents)) != 1:
        return None
    root = sentences[0].root
    subjects = [child for child in root.children if child.dep_ == "nsubj"]
    if not subjects and question and root.i == 0 and root.lemma_ == "be" and not quoted:
        # Inversion can leave the subject tagged as a nominal modifier.
        # Recover the unswapped reading only for a fully accounted clause.
        if len(doc) == 4 and doc[1].pos_ == "PROPN" and doc[2].dep_ == "acomp":
            read = _label(f"{doc[1].text} {root.lower_} {doc[2].text}.", question=False)
            if read and read.subject.key == doc[1].text.casefold() and read.predicate == ("ADJ", doc[2].lower_):
                return read
    if len(subjects) != 1:
        return None
    subject, = subjects
    words = doc[subject.left_edge.i:subject.right_edge.i + 1]
    name = _entity(words, quoted)
    if not name or not name.key or any(t.dep_ not in {"nsubj", "det", "amod", "compound", "nummod"} for t in words):
        return None
    consumed = {root.i, *(t.i for t in words)}
    negations = [t for t in root.children if t.dep_ == "neg" and t.lemma_ == "not"]
    if len(negations) > int(not question):
        return None
    consumed.update(t.i for t in negations)
    aux = [t for t in root.children if t.dep_ == "aux"]
    if len(aux) > 1:
        return None
    if aux:
        if aux[0].lemma_ not in ({"do", "would"} if question else {"do"}):
            return None
        consumed.add(aux[0].i)
    if question != ((aux[0] if aux else root).i < subject.i):
        return None
    if root.lemma_ == "be" and root.tag_ in {"VB", "VBP", "VBZ"}:
        complements = [t for t in root.children if t.dep_ in {"attr", "acomp"}]
        if len(complements) != 1:
            return None
        complement, = complements
        if complement.pos_ not in {"NOUN", "ADJ"}:
            return None
        consumed.add(complement.i)
        consumed.update(t.i for t in complement.children if t.dep_ == "det" and t.lower_ in {"a", "an"})
        predicate = complement.pos_, complement.lower_
    elif root.pos_ == "VERB" and root.tag_ in {"VBP", "VBZ", "VB"}:
        predicate = "VERB", root.lemma_.casefold()
    else:
        return None
    if any(t.i not in consumed and not t.is_space for t in doc[:-1]):
        return None
    return _Label(name, predicate, not negations)


def _explain(result: FittingQueries, target: str, negatives: tuple[str, ...]) -> tuple[str, str]:
    scope = "This assumes a rule made of relationships that all have to hold, using only the stated facts."
    if result.judgment == "supported":
        answer = f"Every conjunction of stated relationships that fits the examples includes {target}."
    elif result.judgment == "excluded":
        answer = f"Every conjunction of stated relationships that fits the examples excludes {target}."
    elif result.judgment == "underdetermined":
        answer = f"Two rules fit the examples and disagree about {target}."
    elif result.judgment == "inconsistent":
        answer = "No rule of this form fits the examples."
    else:
        return "The search reached its limit before settling the question.", scope
    if result.negative_index is not None:
        other = negatives[result.negative_index]
        condition = f"Including {target} would also include" if result.judgment == "excluded" else "The positive examples force in"
        scope += f" {condition} {other}, a negative example."
    elif result.witness:
        steps = dict.fromkeys(f"{fact.predicate}({', '.join(fact.values)})" for fact in result.witness.facts)
        support = " ∧ ".join(steps)
        if len(support) <= 360 and "`" not in support and "\n" not in support:
            scope += f" The shared pattern matches through `{support}`."
    return answer, scope


def asked_about_labels(text: str) -> LabelReading | None:
    """Separate a requested predicate's training labels from the relationships.

    Every sentence must have exactly one role. The target and all labelled
    subjects must be observed in the graph. Silence is never a negative label.
    """
    if "?" not in text or text.count(".") < 3:
        return None
    spans = statement_spans(text)
    if not spans:
        return None
    questions = [(a, b) for a, b in spans if text[b - 1] == "?"]
    if len(questions) != 1:
        return None
    a, b = question = questions[0]
    target = _label(text[a:b].strip(), question=True)
    if target is None or not action_source(text).allows(a, b):
        return None
    labels: dict[str, bool] = {}
    sources = []
    facts = []
    for start, end in spans:
        if (start, end) == question:
            continue
        clause = text[start:end].strip()
        if not clause.endswith("."):
            return None
        label = _label(clause, question=False)
        if label:
            subject = label.subject.key
            if (label.predicate != target.predicate or subject == target.subject.key
                    or labels.setdefault(subject, label.positive) != label.positive):
                return None
            sources.append({"subject": subject, "positive": label.positive, "span": [start, end]})
        else:
            rows = read_stated_relation_inventory(clause)
            if not rows:
                return None
            facts.extend(Fact(row.predicate, row.values, (start, end)) for row in rows)
    positive = tuple(name for name in labels if labels[name])
    negative = tuple(name for name in labels if not labels[name])
    seen = {value for fact in facts for value in fact.values}
    if (not 1 <= len(positive) <= 8 or not 1 <= len(negative) <= 8 or len(facts) > 128
            or not set(labels).union({target.subject.key}) <= seen
            or any(not 1 <= len(value) <= 128 for value in seen)):
        return None
    result = predict_shared_labels(tuple(facts), positive, negative, target.subject.key)
    evidence = {
        "scope": "unary constant-free conjunctive queries on the stated inventory",
        "predicate": list(target.predicate), "target": target.subject.key, "labels": sources,
        "judgment": result.judgment,
        "relationships": [{"relation": f.predicate, "values": list(f.values), "span": list(f.source)} for f in facts],
    }
    if result.basis:
        evidence["positive_pattern"] = pattern_record(result.basis)
    if result.with_target:
        evidence["target_included_pattern"] = pattern_record(result.with_target)
    if result.witness:
        evidence["correspondence"] = {"subject": result.witness.values[0],
                                      "spans": [list(row.source) for row in result.witness.facts]}
    answer, how = _explain(result, target.subject.shown, negative)
    return LabelReading(((question, answer),), how, evidence, result.judgment in {"supported", "excluded"})
