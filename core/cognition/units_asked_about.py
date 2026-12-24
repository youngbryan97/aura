"""Which unit a tool's own question asks for, and which of two units is the one already there.

A tool says which question each of its inputs answers: "How far, in metres?", "What unit is it in now?". Her reader of requests
(reading_a_request.py) needs to know from that question alone what unit a number is wanted in, what is being counted or numbered, and whether
a unit is the one something has or the one it is wanted in. Her grammar reads it. No request is looked at here.
"""
from __future__ import annotations

from typing import Any

from core.cognition.what_each_input_is import _role_label, _role_words
from core.engineering.units import QuantityInput
from core.language.english_grammar import parse

__all__ = ["nominal_role", "number_role", "unit_asked_in", "unit_role"]


def _counts(document: Any) -> list[Any]:
    return [word for word in document if word.lemma_ == "many" and word.head.pos_ == "NOUN"
            and any(child.lemma_ == "how" and child.dep_ == "advmod" for child in word.children)]


def nominal_role(question: str) -> str:
    """Use the whole nominal in a field question. Never drop a qualifying clause."""
    if not question.casefold().startswith(("which ", "what ")) or not question.endswith("?"):
        return ""
    doc = parse(question)
    if (not doc or len(doc) < 3 or doc[-1].text != "?" or doc[0].lower_ not in {"which", "what"}
            or doc[0].tag_ not in {"WDT", "WP"}):
        return ""
    head = doc[-2]
    if head.pos_ != "NOUN":
        return ""
    words = _role_words(head)
    start = words[0].i
    if [word.i for word in words] != list(range(start, head.i + 1)):
        return ""
    if any(word.dep_ not in {"amod", "compound"} for word in words[:-1]):
        return ""
    if start == 1 and doc[0].head == head:
        return _role_label(head)
    if (start == 3 and doc[1].lemma_ == "be" and doc[1].tag_ in {"VBP", "VBZ"}
            and doc[2].dep_ == "det" and doc[2].head == head and "Art" in doc[2].morph.get("PronType")):
        return _role_label(head)
    return ""


def number_role(question: str) -> str:
    """Read the noun phrase counted or numbered by a declared input question."""
    document = parse(question)
    if not document:
        return ""
    counted = _counts(document)
    if len(counted) == 1:
        return _role_label(counted[0].head, unit_at=counted[0].i)
    interrogative = document[0]
    number = interrogative.head
    if interrogative.tag_ not in {"WDT", "WP"} or number.lemma_ != "number" or number.pos_ != "NOUN":
        return ""
    nouns = [one for one in number.lefts if one.dep_ in {"compound", "amod"} and one.pos_ == "NOUN"]
    return _role_label(nouns[0]) if len(nouns) == 1 else ""


def unit_asked_in(question: str) -> QuantityInput | None:
    """Resolve a single unmodified unit in the input question, including a direct count of that unit."""
    document = parse(question) if question else None
    if document is None:
        return None
    units = [word for word in document if word.dep_ == "pobj" and word.head.lemma_ == "in" and not tuple(word.children)
             and word.head.i + 1 == word.i and all(tail.is_punct for tail in document[word.i + 1:])]
    counted = _counts(document)
    if len(counted) == 1 and counted[0].i == 1:
        many = counted[0]
        noun = many.head
        # A modifier can change the dimension (square metres, metres per
        # second) or name things instead of a length (parking meters).
        if (noun.i == 2 and many.dep_ == "amod" and document[0].head == many
                and all(child == many or child.is_punct for child in noun.children)):
            units.append(noun)
    found = []
    for word in units:
        for unit in dict.fromkeys((word.text, word.lemma_)):
            try:
                found.append(QuantityInput(unit))
                break
            except (KeyError, ValueError):
                continue
    return found[0] if len(found) == 1 else None


def unit_role(question: str) -> str:
    """Distinguish an existing unit from a requested one by the question's predicate."""
    doc = parse(question)
    if not doc or len(doc) < 3 or doc[1].lemma_ != "unit" or doc[0].tag_ not in {"WDT", "WP"}:
        return ""
    roots = [word for word in doc if word.dep_ == "ROOT"]
    if len(roots) != 1 or any(word.dep_ in {"neg", "conj"} for word in doc):
        return ""
    root = roots[0]
    relations = [word.lemma_ for word in root.children if word.dep_ == "prep"]
    if len(relations) != 1 or relations[0] not in {"in", "into", "to"}:
        return ""
    if root.lemma_ == "want" or any(child.tag_ == "MD" and child.lemma_ == "should" for child in root.children):
        return "requested"
    if root.lemma_ == "be" and root.tag_ in {"VBP", "VBZ"} and relations == ["in"]:
        return "existing"
    return ""
