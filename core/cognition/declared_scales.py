"""Match the roles of a change of scale to a read-only form by unification."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache

from core.cognition.quantities_by_scale import projection
from core.cognition.reading_a_request import Part, Read, _ways, scale_fields
from core.engineering.units import QuantityInput
from core.language.english_grammar import parse
from core.runtime.what_is_wanted import one_of_few


@lru_cache(maxsize=256)
def _predicate(goal: str, numeric: str, existing: str, requested: str) -> str:
    """Bind the patient of the goal to the magnitude question and both unit roles.

    The schema declares one operation on a single quantity. A coincidentally
    shared verb on another patient, condition or additional effect is insufficient.
    """
    docs = [parse(sentence) for sentence in (goal, numeric, existing, requested)]
    if any(not doc or len(tuple(doc.sents)) != 1 for doc in docs):
        return ""
    want, amount, source, target = docs
    root = next(want.sents).root
    acts = [t for t in root.children if t.dep_ in ("xcomp", "ccomp") and t.pos_ == "VERB"]
    if len(acts) != 1 or root.i != 1 or len(source) < 2 or len(target) < 2:
        return ""
    act, = acts
    patients = [t for t in act.children if t.dep_ in ("nsubj", "nsubjpass", "dobj")]
    links = [t for t in act.children if t.dep_ == "prep"]
    if len(patients) != 1 or not links or len(links) > 2:
        return ""
    patient, = patients
    if patient.pos_ != "NOUN" or any(t.dep_ != "det" for t in patient.children):
        return ""
    covered = {0, root.i, act.i, len(want)-1, *(t.i for t in patient.subtree)}
    covered.update(t.i for t in act.children if t.tag_ == "TO" and t.dep_ == "aux")
    for link in links:
        nouns = [t for t in link.children if t.dep_ == "pobj"]
        if (len(nouns) != 1 or nouns[0].lemma_ != source[1].lemma_ or nouns[0].lemma_ != target[1].lemma_
                or any(t.dep_ not in ("det", "nummod", "amod") for t in nouns[0].children)):
            return ""
        covered.update((link.i, nouns[0].i, *(t.i for t in nouns[0].children)))
    if len(covered) != len(want):
        return ""
    for doc in (source, target, amount):
        if doc[-1].text != "?" or doc[0].tag_ not in ("WDT", "WP"):
            return ""
        if any(t.dep_ in ("neg", "mark", "conj", "relcl", "advcl", "ccomp", "xcomp") for t in doc):
            return ""
        if any(t.pos_ == "VERB" and t.lemma_ not in (root.lemma_, act.lemma_) for t in doc):
            return ""
        if not any(t.lemma_ == patient.lemma_ and t.dep_ in ("nsubj", "nsubjpass", "dobj", "attr") for t in doc):
            return ""
    question = next(amount.sents).root
    if question.lemma_ != act.lemma_ or amount[0].head.lemma_ != patient.lemma_:
        return ""
    return act.lemma_


def declared_scales(text: str, forms: Mapping[str, type], eligible: Callable[[str], bool]) -> tuple[Part, ...] | None:
    """A contested projection is never passed on for a second choice by score."""
    document = parse(text)
    if not document:
        return None
    act = list(document.sents)[-1].root
    if act.pos_ != "VERB":
        return None
    matches = []
    for way in _ways(forms):
        if way.selector or len(way.wanted.needs) != 3 or one_of_few(way.form):
            continue
        fields = scale_fields(way)
        if fields and _predicate(way.wanted.sentence, *(way.asked_for[k] for k in fields)) == act.lemma_:
            matches.append((way, fields))
    if not any(eligible(way.tool) for way, _ in matches):
        return None
    span = (0, len(text))
    if len(matches) != 1 or not (relation := projection(text, predicate=act.lemma_)):
        return (Part(span, None),)
    (way, (amount, existing, requested)), = matches
    given = {
        amount: way.as_the_input(amount, relation.source, separate_unit=QuantityInput(relation.source.measure.unit)),
        existing: way.as_the_input(existing, relation.existing),
        requested: way.as_the_input(requested, relation.requested),
    }
    if None in given.values():
        return (Part(span, None),)
    return (Part(span, Read(way.tool, way.selector, way.action, given, (), 0.0)),)
