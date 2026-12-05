"""Read requests to compare a present felt condition with its usual baseline."""

from core.language.asking_clauses import asking_clauses
from core.language.english_grammar import parse
from core.language.what_she_is_asked_to_do import (
    the_acts_asked_of_her,
    the_questions_put_to_her,
)


def asks_for_usual_condition(message: str) -> bool:
    """Accept a whole question whose comparison is over condition in general.

    These are grammar relations, including the operands of the comparison.
    A named quality, another person, an external object, or a condition such
    as a restart would require a different evidence scope.
    """
    questions = the_questions_put_to_her(message)
    if questions is None or len(questions) != 1 or the_acts_asked_of_her(message) != []:
        return False
    clauses = asking_clauses(questions[0])
    if len(clauses) != 1:
        return False
    doc = parse(clauses[0])
    if doc is None:
        return False
    sentences = tuple(doc.sents)
    if len(sentences) != 1:
        return False
    predicate = sentences[0].root
    if predicate.lemma_ != "feel":
        return False
    subjects = [child for child in predicate.children if child.dep_ == "nsubj"]
    if len(subjects) != 1 or subjects[0].morph.get("Person") != ["2"]:
        return False
    auxiliaries = (child for child in predicate.children if child.dep_ == "aux")
    if any(child.tag_ == "MD" or child.morph.get("Tense") == ["Past"] for child in auxiliaries):
        return False
    if predicate.morph.get("Tense") == ["Past"]:
        return False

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
