"""A quantity, its source scale and a requested scale in the same proof.

Definite descriptions can name the quantity across clauses. Each premise
is a typed equality. All must belong to the component of the question,
and every content token must be accounted for. Only the original span
reader supplies magnitudes or unit names.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.cognition.explicit_role_addresses import directed_document
from core.cognition.formal_quantities import QuantityProjection, in_numeric_prose
from core.cognition.units_asked_about import _counts
from core.cognition.values_in_words import _in_its_unit, exact_in
from core.cognition.what_each_input_is import Held, _measure_in_unit, held_in
from core.engineering.units import DimensionError, rational_unit_scale
from core.language.action_authority import action_source
from core.language.direct_address import direct_modal_shells
from core.language.english_grammar import held as grammar_ready
from core.language.english_grammar import parse


@dataclass(frozen=True)
class Projection:
    source: Held
    existing: Held
    requested: Held
    unit: str
    value: Fraction


def _literal(word: Any, prose: QuantityProjection, text: str) -> Held | None:
    span = prose.source_span(word.idx, word.idx + len(word))
    if span is None or text[slice(*span)] != word.text:
        return None
    return Held(word.text, "words", "words", "what was said", span)


def _name(head: Any, used: set[int]) -> tuple[str, ...] | None:
    """Definite nominals retain all modifiers, including their order."""
    if head.pos_ != "NOUN" or head.tag_ != "NN":
        return None
    phrase = list(head.subtree)
    if (len(phrase) < 2 or phrase[-1] != head or phrase[0].dep_ != "det"
            or "Def" not in phrase[0].morph.get("Definite")
            or any(t.dep_ not in ("amod", "compound") for t in phrase[1:-1])):
        return None
    used.update(t.i for t in phrase)
    return tuple(t.text for t in phrase[1:])


def _present(verb: Any) -> bool:
    return verb.lemma_ == "be" and "Pres" in verb.morph.get("Tense")


def _input(head: Any, source: Any, used: set[int]) -> tuple[str, ...] | None:
    if head == source:
        return ()
    return _name(head, used)


def _ground(sentences: list[Any], source: Any, used: set[int]) -> set[tuple[str, ...]] | None:
    """Take symmetric, transitive closure from the unique measured leaf."""
    edges = []
    for sentence in sentences:
        root = sentence.root
        terms = [t for t in root.children if t.dep_ in ("nsubj", "attr")]
        if not _present(root) or len(terms) != 2 or sentence[-1].text != ".":
            return None
        left, right = (_input(t, source, used) for t in terms)
        if left is None or right is None or left == right:
            return None
        used.update((root.i, sentence[-1].i))
        edges.append({left, right})
    known: set[tuple[str, ...]] = {()}
    while edges:
        reachable = [edge for edge in edges if known.intersection(edge)]
        if not reachable:
            return None
        known.update(*reachable)
        edges = [edge for edge in edges if edge not in reachable]
    return known


def _question(sentence: Any, used: set[int]) -> tuple[Any, Any] | None:
    root = sentence.root
    if sentence[0].tag_ == "WP" and sentence[0].head == root and _present(root):
        subjects = [t for t in root.children if t.dep_ in ("nsubj", "attr") and t != sentence[0]]
        links = [t for t in sentence if t.dep_ == "prep" and t.head in [root, *subjects] and t.lemma_ == "in"]
        if len(subjects) != 1 or len(links) != 1 or sentence[0].lemma_ != "what":
            return None
        goals = [t for t in links[0].children if t.dep_ == "pobj"]
        used.update((sentence.start, root.i, links[0].i))
        return (subjects[0], goals[0]) if len(goals) == 1 else None
    counts = _counts(sentence)
    if len(counts) != 1:
        return None
    many, = counts
    target = many.head
    if many.dep_ != "amod" or many.i != sentence.start+1 or sentence[0].head != many:
        return None
    used.update((sentence.start, many.i))
    if target != root:
        if not _present(root) or target.head != root or target.dep_ not in ("nsubj", "attr"):
            return None
        used.add(root.i)
    terms = []
    for child in root.children:
        if child == target:
            continue
        if child.dep_ == "prep" and child.lemma_ == "in":
            terms.extend(t for t in child.children if t.dep_ == "pobj")
            used.add(child.i)
        elif child.dep_ in ("nsubj", "attr"):
            terms.append(child)
    return (terms[0], target) if len(terms) == 1 else None


def _directive(sentence: Any, used: set[int], predicate: str) -> tuple[Any, Any] | None:
    root = sentence.root
    if root.lemma_ != predicate or directed_document(sentence.text) is None:
        return None
    used.add(root.i)
    used.update(direct_modal_shells(sentence.doc))
    objects = [t for t in root.children if t.dep_ in ("dobj", "npadvmod")]
    links = [t for t in sentence if t.dep_ == "prep" and t.head in [root, *objects]]
    if len(objects) != 1 or len(links) != 1 or links[0].lemma_ not in ("to", "into", "in"):
        return None
    link, = links
    goals = [t for t in link.children if t.dep_ == "pobj"]
    used.add(link.i)
    return (objects[0], goals[0]) if len(goals) == 1 else None


def projection(text: str, *, predicate: str = "") -> Projection | None:
    """Read an interrogative or a directive for a separately licensed predicate."""
    if (len(text) > 1200 or not grammar_ready() or not any(c.isdigit() for c in text)
            or not action_source(text).allows(0, len(text))):
        return None
    values = exact_in(text, held_in(text))
    if len(values) != 1:
        return None
    value, = values
    if not value.measure or value.outside or value.reference or value.at is None:
        return None
    prose = in_numeric_prose(text)
    if not prose or prose.expressions or prose.relations:
        return None
    doc = parse(prose.text)
    if not doc or not 1 <= len(sentences := list(doc.sents)) <= 8:
        return None
    matches = [(t, t.head) for t in doc if t.dep_ == "nummod"
               and prose.source_span(t.idx, t.head.idx+len(t.head)) == value.at
               and not doc.text[t.idx+len(t):t.head.idx].strip()
               and _measure_in_unit(value.measure.value, t.head) == value.measure]
    if len(matches) != 1:
        return None
    (numeral, source), = matches
    used = {source.i, numeral.i}
    known = _ground(sentences[:-1], source, used)
    last = sentences[-1]
    pair = _directive(last, used, predicate) if predicate else _question(last, used)
    if not known or not pair:
        return None
    operand, target = pair
    if (not predicate and len(known) > 1 and operand.pos_ == "PRON"
            and "Dem" in operand.morph.get("PronType") and "Sing" in operand.morph.get("Number")):
        # All declarations have one and the same referent. Only a question
        # can point back this way, never a parameter of a directive.
        used.add(operand.i)
    elif _input(operand, source, used) not in known:
        return None
    used.add(target.i)
    if last[-1].text in (".", "?", "!"):
        used.add(last[-1].i)
    if used != set(range(len(doc))):
        return None
    existing, requested = (_literal(word, prose, text) for word in (source, target))
    dest = _in_its_unit("1", target.text) or _measure_in_unit(Fraction(1), target)
    if not existing or not requested or not dest:
        return None
    try:
        origin, source_dim = rational_unit_scale(value.measure.unit)
        goal, goal_dim = rational_unit_scale(dest.unit)
    except DimensionError:
        return None
    if source_dim != goal_dim or not goal:
        return None
    result = value.measure.value * origin / goal
    if result * goal != value.measure.value * origin:
        return None
    return Projection(value, existing, requested, dest.unit, result)
