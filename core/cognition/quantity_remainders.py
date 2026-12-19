"""Read inventory conservation from a counted group and a per-item measure."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any


@dataclass(frozen=True, slots=True)
class InventoryHandoff:
    question: str
    operation: str
    items: str
    count: int


@dataclass(frozen=True, slots=True)
class InventoryRemainder:
    total: int
    removed: int
    lower: Fraction
    upper: Fraction
    unit: str
    unit_words: str
    relation: str
    threshold: Fraction
    threshold_unit: str
    threshold_unit_words: str
    question: str
    hypothetical: bool = False
    premises: tuple[str, ...] = ()
    asks_possibility: bool = False
    handoff: InventoryHandoff | None = None

    def inputs(self) -> dict[str, Any]:
        # An attainable satisfying value refutes the universal complement.
        relation = {">=": "<", "<=": ">"}[self.relation] if self.asks_possibility else self.relation
        return {
            "expression": f"({self.total} - {self.removed}) * amount",
            "inputs": {"amount": {"lower": str(self.lower), "upper": str(self.upper), "unit": self.unit}},
            "to": self.unit,
            "guarantee": {"relation": relation, "value": str(self.threshold), "unit": self.threshold_unit},
        }


def _number(token: Any) -> Fraction | None:
    from core.reasoning.mechanisms import evaluate_numeric_term
    from core.voice.duplex.spoken_form import two_digit_cardinal

    if token.pos_ != "NUM" or len(token.text) > 20:
        return None
    try:
        value = evaluate_numeric_term(token.text)
        return value if max(value.numerator.bit_length(), value.denominator.bit_length()) <= 256 else None
    except (ArithmeticError, SyntaxError, ValueError):
        words = two_digit_cardinal(token.text)
        return Fraction(words) if words is not None else None


def _unit(token: Any) -> tuple[str, Any] | None:
    from core.engineering.units import DimensionError, rational_unit_scale

    for name in dict.fromkeys((token.text, token.lemma_)):
        try:
            _, dimension = rational_unit_scale(name)
        except (DimensionError, KeyError):
            continue
        return name, dimension
    return None


def _count(noun: Any) -> int | None:
    numerals = tuple(child for child in noun.children if child.dep_ == "nummod")
    if len(numerals) != 1 or any(not child.is_punct for child in numerals[0].children):
        return None
    if (value := _number(numerals[0])) is not None and value.denominator == 1:
        return int(value) if value >= 0 else None
    return None


def _range(sentence: Any) -> tuple[Fraction, Fraction, Any, str, Any, str] | None:
    """Bind the two numbers and the single unit in a complete interval expression."""
    tokens = tuple(sentence)
    bounds = []
    for opening, first, conjunction, last, measure in zip(
        tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:], strict=False,
    ):
        left, join = opening.lemma_, conjunction.lemma_
        if (left, join) not in {("between", "and"), ("from", "to")} and join not in {"to", "-", "–", "—"}:
            continue
        if (lower := _number(first)) is None or (upper := _number(last)) is None or not 0 <= lower <= upper:
            continue
        if (unit := _unit(measure)) is not None:
            bounds.append((lower, upper, opening if left in {"between", "from"} else first, *unit, measure.text))
    return bounds[0] if len(bounds) == 1 else None


def _unqualified_distribution(sentence: Any, quantifier: Any, start: Any, dimension: Any) -> bool:
    """Require the distributive clause to account for its complete source."""
    from core.engineering.units import LENGTH

    if any(not (word.is_punct or word.is_space) for word in sentence.doc[quantifier.i + 1:start.i]):
        return False
    unit_index = start.i + (4 if start.lemma_ in {"between", "from"} else 3)
    tail = tuple(word for word in sentence.doc[unit_index + 1:sentence.end] if not (word.is_punct or word.is_space))
    return not tail or (
        dimension == LENGTH and len(tail) == 1 and tail[0].pos_ == "ADJ"
        and tail[0].lemma_ in {"long", "wide", "tall", "deep", "high", "thick"}
    )


def _is_negated(token: Any) -> bool:
    return any(child.dep_ == "neg" for child in token.children)


def _remainder_question_mode(sentence: Any, measure: Any, outcome: Any, removal: Any) -> bool | None:
    """Read the quantifier only when the calculation accounts for the whole comparison."""
    root = sentence.root
    understood = {root, outcome, *measure.ancestors}
    if any(
        word.dep_ == "neg"
        or (word.dep_ == "acomp" and word.head in understood and word.lemma_ not in {"possible", "sure", "certain"})
        or (word.pos_ == "VERB" and word not in understood and word != removal)
        or (word.dep_ == "prep" and word.head in {measure, outcome} and removal not in word.subtree)
        for word in sentence
    ):
        return None
    if root.lemma_ not in {"be", "have", "remain", "leave", "guarantee"}:
        return None
    if root.lemma_ == "guarantee" or any(
        word.lemma_ in {"sure", "certain", "always"} and word.head in understood for word in sentence
    ):
        return False
    return any(
        word.lemma_ in {"possible", "can", "could", "may", "might"} and word.head in understood
        for word in sentence
    )


def _removed_count(action: Any, noun: Any) -> int | None:
    targets = tuple(child for child in action.children if child.dep_ == "dobj")
    if len(targets) != 1:
        return None
    (target,) = targets
    if target.lemma_ == noun.lemma_:
        modifiers = {child.lemma_ for child in target.children if child.dep_ == "compound"}
        if modifiers <= {child.lemma_ for child in noun.children if child.dep_ == "compound"}:
            return _count(target)
    if target.pos_ == "NUM" and len(terms := tuple(target.children)) == 1:
        (partitive,) = terms
        if partitive.lemma_ == "of" and len(referred := tuple(partitive.children)) == 1:
            (referent,) = referred
            if referent.dep_ == "pobj" and referent.text.casefold() == "them":
                value = _number(target)
                if value is not None and value.denominator == 1 and value >= 0:
                    return int(value)
    return None


def _range_in_next_sentence(sentence: Any) -> tuple[Fraction, Fraction, Any, str, Any, str] | None:
    """A standalone distributive subject takes the preceding counted group."""
    root = sentence.root
    if (root.lemma_ != "be" or _is_negated(root)
            or any(child.dep_ in {"conj", "advcl", "parataxis"} or child.tag_ == "MD" for child in root.children)):
        return None
    subjects = tuple(child for child in root.children if child.dep_ == "nsubj")
    if len(subjects) != 1 or subjects[0].lemma_ != "each" or subjects[0].pos_ != "PRON":
        return None
    reading = _range(sentence)
    if reading is None or root not in tuple(reading[2].ancestors):
        return None
    # The range and copula must account for the whole assertion. A modal or
    # qualifier such as "usually" cannot supply an unconditional interval.
    start = reading[2]
    body = tuple(word for word in sentence if not word.is_punct and not word.is_space)
    if body[:2] != (subjects[0], root) or len(body) < 3 or body[2] != start:
        return None
    expected = 5 if start.lemma_ in {"between", "from"} else 4
    if sentence.end - start.i - int(sentence[-1].is_punct) != expected:
        return None
    return reading


def _read_handoff(sentence: Any, noun: Any, remaining: int) -> InventoryHandoff | None:
    """Bind a packaging question to the group left by the immediately preceding calculation."""
    root = sentence.root
    words = tuple(word for word in sentence if not (word.is_punct or word.is_space))
    if (not sentence.text.rstrip().endswith("?") or root.lemma_ not in {"pack", "package", "store"}
            or len(words) < 7 or words[0].lemma_ != "how" or words[0].head != root
            or words[1].lemma_ not in {"can", "should"} or words[1].head != root
            or words[2].lower_ not in {"i", "we"} or words[2].dep_ != "nsubj"
            or words[2].head != root or words[3] != root):
        return None
    article, marker, group = words[4:7]
    if (group.lemma_ != noun.lemma_ or group.head != root or group.dep_ not in {"dobj", "obj"}
            or article.lower_ != "the" or article.head != group
            or marker.lemma_ not in {"remain", "leftover"} or marker.head != group):
        return None
    tail = tuple(word.lower_ for word in words[7:])
    if tail not in {(), ("for", "handoff"), ("for", "the", "next", "shift")}:
        return None
    operation = "Store" if root.lemma_ == "store" else "Pack"
    return InventoryHandoff(sentence.text, operation, group.lemma_ if remaining == 1 else group.text, remaining)


def read_inventory_remainder(text: str) -> InventoryRemainder | None:
    """Require a unique per-item range, removal, and compatible remainder question."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import directed_predicates

    if len(text) > 4096 or not (document := parse(text)):
        return None
    sentences = tuple(document.sents)
    found = []
    for index, sentence in enumerate(sentences):
        root = sentence.root
        hypothetical = False
        if root.lemma_ in {"assume", "imagine", "posit", "suppose"} and not _is_negated(root):
            propositions = tuple(child for child in root.children if child.dep_ == "ccomp")
            if len(propositions) != 1 or root.i not in directed_predicates(document):
                continue
            root, = propositions
            hypothetical = True
        if (root.lemma_ not in {"be", "have", "get"} or _is_negated(root)
                or any(child.dep_ in {"conj", "advcl", "parataxis"} and child.pos_ == "VERB" for child in root.children)):
            continue
        if any((child.dep_ in {"aux", "auxpass"} and child.tag_ == "MD")
               or (child.dep_ == "advmod" and child.pos_ == "ADV" and child.lemma_ not in {"each", "all"}) for child in root.children):
            continue
        for noun in root.children:
            if noun.dep_ not in {"nsubj", "dobj", "attr"} or noun.pos_ != "NOUN":
                continue
            total = _count(noun)
            measured = _range(sentence)
            if not total:
                continue
            if measured is None:
                counted = tuple(token for token in sentence if token.pos_ == "NOUN" and _count(token) is not None)
                if (counted == (noun,) and index + 1 < len(sentences)
                        and (following := _range_in_next_sentence(sentences[index + 1])) is not None):
                    lower, upper, _start, unit, dimension, unit_words = following
                    found.append((index, index + 1, noun, total, lower, upper, unit, dimension, unit_words, hypothetical))
                continue
            lower, upper, start, unit, dimension, unit_words = measured
            distributives = tuple(token for token in sentence if noun.i < token.i < start.i and token.lemma_ in {"each", "all"})
            if len(distributives) != 1:
                continue
            each, = distributives
            if not _unqualified_distribution(sentence, each, start, dimension):
                continue
            if each.head.pos_ == "NOUN" and each.head.i < each.i and each.head != noun:
                continue
            if any(token.pos_ == "NOUN" and _count(token) is not None
                   for token in sentence if noun.i < token.i < each.i):
                continue
            ancestors = tuple(start.ancestors)
            # A postposed descriptive clause can belong to the speech
            # frame in the dependency parse. Its distributive subject still
            # attaches the measurement to the counted group it follows.
            predicate = each.head
            attached_to_inventory = any(parent in (noun, root) for parent in ancestors)
            descriptive = (hypothetical and each.dep_ == "nsubj" and predicate in ancestors
                           and predicate.dep_ == "advcl" and predicate.head == sentence.root
                           and predicate.pos_ == "ADJ")
            if not (attached_to_inventory or descriptive):
                continue
            found.append((index, index, noun, total, lower, upper, unit, dimension, unit_words, hypothetical))
    if len(found) != 1:
        return None
    first, index, noun, total, lower, upper, unit, dimension, unit_words, hypothetical = found[0]
    premises = [part.text for part in sentences[first:index + 1]]
    differences = []
    for sentence in sentences[index + 1:index + 3]:
        if _is_negated(sentence.root):
            return None
        for action in sentence:
            if action.lemma_ not in {"remove", "use", "consume", "spend", "take"} or action.pos_ != "VERB":
                if any(child.lemma_ == noun.lemma_ and child.dep_ == "dobj" and _count(child) is not None
                       for child in action.children):
                    return None
                continue
            if _is_negated(action) or action.dep_ not in {"ROOT", "advcl", "pcomp"}:
                return None
            removed = _removed_count(action, noun)
            if removed is None:
                return None
            if any(child.dep_ in {"conj", "advcl", "parataxis"} and child.pos_ == "VERB" for child in action.children):
                return None
            differences.append((removed, action))
            if action == sentence.root and not sentence.text.rstrip().endswith("?"):
                premises.append(sentence.text)
        if not sentence.text.rstrip().endswith("?"):
            continue
        if any(token.pos_ in {"VERB", "AUX"} and token.dep_ in {"conj", "parataxis"} for token in sentence):
            continue
        limits = []
        words = tuple(sentence)
        for at, extreme, numeral, measure in zip(words, words[1:], words[2:], words[3:], strict=False):
            if at.lemma_ != "at" or extreme.lower_ not in {"least", "most"} or numeral.head != measure:
                continue
            outcomes = tuple(
                word for word in (measure.head, *measure.children) if word.lemma_ in {"leave", "remain"}
            )
            if len(outcomes) != 1:
                continue
            threshold, target_unit = _number(numeral), _unit(measure)
            if threshold is not None and target_unit is not None and target_unit[1] == dimension:
                limits.append((">=" if extreme.lower_ == "least" else "<=", threshold, target_unit[0], measure, outcomes[0]))
        if len(limits) != 1 or len(differences) != 1 or differences[0][0] > total:
            continue
        relation, threshold, target_unit, measure, outcome = limits[0]
        removed, removal = differences[0]
        asks_possibility = _remainder_question_mode(sentence, measure, outcome, removal)
        if asks_possibility is None:
            continue
        subsequent = next((part for part in sentences if part.start == sentence.end), None)
        handoff = _read_handoff(subsequent, noun, total - removed) if subsequent is not None else None
        return InventoryRemainder(
            total, removed, lower, upper, unit, unit_words, relation, threshold, target_unit, measure.text,
            sentence.text, hypothetical, tuple(premises), asks_possibility, handoff,
        )
    return None
