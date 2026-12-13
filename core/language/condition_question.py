"""Read requests to compare a present felt condition with its usual baseline."""

from __future__ import annotations

from typing import Any

from core.language.asking_clauses import asking_clauses
from core.language.english_grammar import LARGE, parse
from core.language.what_she_is_asked_to_do import (
    the_acts_asked_of_her,
    the_questions_put_to_her,
)


def _manner_gap(document: Any, predicate: Any) -> Any | None:
    gaps = [word for word in document if word.tag_ in {"WRB", "WP", "WP$", "WDT"}]
    if len(gaps) == 1:
        gap, = gaps
        if gap.lemma_ == "how" and gap.head == predicate and not any(gap.children):
            return gap
    return None


def _condition_clause(message: str, *, recover: bool = False) -> tuple[Any, Any] | None:
    questions = the_questions_put_to_her(message)
    if questions is None or len(questions) != 1 or the_acts_asked_of_her(message) != []:
        return None
    if recover:
        text = message.strip()
        prefix = text.removesuffix(questions[0])
        if prefix == text:
            return None
        if prefix.strip():
            lead = parse(prefix)
            if lead is None or any(
                word.pos_ not in {"ADV", "INTJ", "PART"} and not word.is_punct and not word.is_space for word in lead
            ):
                return None
    clauses = asking_clauses(questions[0])
    if len(clauses) != 1:
        return None
    doc = parse(clauses[0])
    if doc is None:
        return None
    sentences = tuple(doc.sents)
    if len(sentences) != 1:
        return None
    predicate = sentences[0].root
    subjects = [child for child in predicate.children if child.dep_ == "nsubj"]
    if len(subjects) != 1 or subjects[0].morph.get("Person") != ["2"]:
        return None
    auxiliaries = (child for child in predicate.children if child.dep_ == "aux")
    if any(child.tag_ == "MD" or child.morph.get("Tense") == ["Past"] for child in auxiliaries):
        return None
    if predicate.morph.get("Tense") == ["Past"]:
        return None
    if predicate.lemma_ != "feel":
        if not recover or _manner_gap(doc, predicate) is None:
            return None
        alternative = parse(clauses[0], LARGE)
        if alternative is None:
            return None
        alternatives = tuple(alternative.sents)
        if len(alternatives) != 1 or alternatives[0].root.lemma_ != "feel":
            return None
        alternate = alternatives[0].root
        # Preserve the already established subject and other predicate
        # arguments. Here the second grammar supplies the lemma of the same verb.
        if alternate.idx != predicate.idx or alternate.text != predicate.text:
            return None
    return doc, predicate


def asks_for_present_condition(message: str) -> bool:
    """Bind an open question about current condition without a named concern."""
    reading = _condition_clause(message, recover=True)
    if reading is None:
        return False
    doc, predicate = reading
    question = _manner_gap(doc, predicate)
    if question is None:
        return False
    extra = [
        word for word in doc
        if word != question and word != predicate and not word.is_punct and not word.is_space
        and (word.head != predicate or word.dep_ not in {"nsubj", "aux"})
    ]
    if not extra:
        return True

    # The English adapter merges several distinct nominal relations. Only a
    # raw vocative observation allows the extra span to be left out of the ask.
    from core.language import universal_dependencies
    from core.language.what_a_word_names import noun_senses_of_kind

    for word in extra:
        # A parser may attach a named emotion as an address. Require its
        # lexical senses to license a person before discarding it.
        senses = noun_senses_of_kind(word.lemma_, "person")
        if senses is None or senses[0] != senses[1]:
            return False
    address = {(word.start_char, word.end_char) for sentence in universal_dependencies.parse(doc.text)
               for word in sentence.words if word.deprel == "vocative"}
    return all((word.idx, word.idx + len(word)) in address for word in extra)


def asks_for_usual_condition(message: str) -> bool:
    """Bind the two operands of a whole question about usual condition."""
    reading = _condition_clause(message)
    if reading is None:
        return False
    doc, predicate = reading

    for anchor in doc:
        if anchor.lemma_ != "usual" or any(not child.is_punct for child in anchor.children):
            continue
        relation = anchor.head
        operator = relation.head
        if relation.dep_ != "prep" or anchor.dep_ not in {"amod", "pobj"} or operator.head != predicate:
            continue
        match (operator.lemma_, relation.lemma_):
            case ("different", "from" | "than") | ("same", "as"):
                bound_operator = operator.dep_ in {"acomp", "attr"}
            case ("compare", "to" | "with"):
                bound_operator = operator.dep_ == "prep"
            case _:
                bound_operator = False
        if bound_operator and not any(
            token.i not in {operator.i, relation.i} and token.dep_ in {
                "acomp", "attr", "prep", "advcl", "ccomp", "xcomp", "dobj", "obj", "conj", "parataxis",
            }
            for token in doc
        ):
            # A plain "how" asks about condition. "How often" and "when"
            # ask for a frequency or timestamp outside this comparison.
            return all(
                token.lemma_ == "how" and token.head == predicate and not list(token.children)
                for token in doc if token.tag_ in {"WRB", "WP", "WP$", "WDT"}
            )
    return False
