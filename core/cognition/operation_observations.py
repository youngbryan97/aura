"""Bind a question about an observable property to its declared read effect."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence

from core.cognition.what_each_input_is import (
    Held,
    Inputs,
    _ITSELF,
    _argument_metadata,
    _back,
    _could_be,
    _in_plain_words,
    _read_as_asked,
    _role_words,
    _semantic_type,
    _written_in,
    requested_predicates,
)
from core.runtime.argument_types import OperationObservation, operation_argument_contracts
from core.runtime.pending_arguments import PendingArguments


def declared_operation_observations(
    form: type, selector: str, eligible: Collection[str],
) -> tuple[tuple[str, OperationObservation], ...]:
    """Project the property questions supported by this read contract."""
    declarations = tuple(
        (name, rule) for name, info in form.model_fields.items() for rule in _argument_metadata(info)
        if isinstance(rule, OperationObservation) and rule.operation.casefold() in eligible
    )
    if not declarations:
        return ()
    contracts = operation_argument_contracts(form, selector)
    return tuple(
        (field, rule) for field, rule in declarations
        if (contract := contracts.get(rule.operation)) is not None
        and field != selector and field not in contract.inactive
    )


def read_operation_observation(
    form: type, said: str, *, selector: str, eligible: Collection[str],
) -> tuple[tuple[OperationObservation, ...], Inputs | PendingArguments | None] | None:
    """Recognize a requested property, then establish whether its read may run.

    A property and its operand can be identified before the request proves an
    invocation. Keep that scope so a supporting read cannot switch operations.
    """
    declarations = declared_operation_observations(form, selector, eligible)
    if not declarations:
        return None
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    primary = _read_property_request(form, said, declarations, selector, written, plain, positions)
    if primary is None or primary[1] is not None or len(written) != 1 or written[0][0] == "number":
        return primary
    # Use a second projection of the same opaque operand. A personal
    # pronoun cannot turn the following verb into a compound noun.
    position, = positions
    start = written[0][2]
    stop = position + len(_ITSELF)
    alternative = plain[:start] + " " * (position - start) + "it".ljust(len(_ITSELF)) + plain[stop:]
    restored = _read_property_request(form, said, declarations, selector, written, alternative, positions)
    if restored is not None and restored[1] is not None and set(restored[0]) <= set(primary[0]):
        return restored
    return primary


def _read_property_request(
    form: type, said: str, declarations: Sequence[tuple[str, OperationObservation]], selector: str,
    written: Sequence[tuple[str, str, int, int]], plain: str, positions: Mapping[int, int],
) -> tuple[tuple[OperationObservation, ...], Inputs | PendingArguments | None] | None:
    document, ahead = _read_as_asked(plain)
    if document is None:
        return None
    sentences = tuple(document.sents)
    if not sentences:
        return None
    root = sentences[0].root
    imperative = any(rule.request_predicate == root.lemma_ for _, rule in declarations)
    if root.lemma_ == "be":
        questions = [word for word in root.children if word.tag_ == "WP" and word.lemma_ == "what" and word.dep_ == "attr"]
        properties = [word for word in root.children if word.dep_ == "nsubj" and word.pos_ == "NOUN"]
        if len(questions) != 1 or len(properties) != 1:
            return None
        property_head, = properties
        property_words = _role_words(property_head)
        predicate_matches = "Pres" in root.morph.get("Tense")
        label = " ".join(word.lemma_.casefold() for word in property_words)
        candidates = [
            (field, rule, operand, {questions[0].i, edge.i})
            for field, rule in declarations if rule.label == label
            for edge in property_head.children if edge.dep_ == "prep" and edge.lemma_ == rule.relation
            for operand in edge.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
        ]
    elif imperative:
        properties = [word for word in root.children if word.dep_ in {"obj", "dobj"} and word.pos_ == "NOUN"]
        if len(properties) != 1:
            return None
        property_head, = properties
        property_words = _role_words(property_head)
        label = " ".join(word.lemma_.casefold() for word in property_words)
        courtesy = {word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"}}
        candidates = [
            (field, rule, operand, {edge.i, *courtesy})
            for field, rule in declarations if rule.label == label and rule.request_predicate == root.lemma_
            for edge in property_head.children if edge.dep_ == "prep" and edge.lemma_ == rule.relation
            for operand in edge.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
        ]
        predicate_matches = True
    else:
        auxiliaries = [word for word in root.children if word.dep_ == "aux"]
        subjects = [word for word in root.children if word.dep_ == "nsubj" and word.idx - ahead in positions]
        properties = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ == "NOUN"]
        if len(auxiliaries) != 1 or len(properties) != 1:
            return None
        auxiliary, = auxiliaries
        subject_proved = len(subjects) == 1
        if not subjects and all(word.dep_ != "nsubj" for word in root.children):
            # The neutral literal placeholder can attach as a compound of
            # the predicate. The question still names the property and its
            # operand, but the attachment cannot authorize an operation.
            subjects = [word for word in root.children if word.dep_ == "compound"
                        and word.idx - ahead in positions and auxiliary.i < word.i == root.i - 1]
        if len(subjects) != 1:
            return None
        operand, = subjects
        property_head, = properties
        questions = [word for word in property_head.children if word.dep_ == "det" and word.tag_ in {"WDT", "WP"}]
        if len(questions) != 1 or not questions[0].i < property_head.i < auxiliary.i < operand.i < root.i:
            return None
        property_words = _role_words(property_head)
        label = " ".join(word.lemma_.casefold() for word in property_words)
        candidates = [
            (field, rule, operand, {questions[0].i, auxiliary.i})
            for field, rule in declarations if rule.label == label
        ]
        predicate_matches = subject_proved and "Pres" in auxiliary.morph.get("Tense")
    admitted = []
    digest = hashlib.sha256(said.encode()).hexdigest()
    for field, rule, operand, grammar in candidates:
        sort, literal, begin, end = written[positions[operand.idx - ahead]]
        observed = Held(literal, sort, "operand of an observed property", "what was said", (begin, end),
                        utterance_digest=digest)
        info = form.model_fields[field]
        valid, value = _could_be(observed, info, _semantic_type(info))
        if valid:
            admitted.append((field, rule, operand, grammar, observed, value))
    if not admitted:
        return None
    owned_rules = tuple(dict.fromkeys(candidate[1] for candidate in admitted))
    compatible = [candidate for candidate in admitted
                  if root.lemma_ in {"be", candidate[1].source_predicate, candidate[1].request_predicate}]
    if root.lemma_ == "be":
        # Distinct lexical descriptions of the same read operation say
        # the same thing when the question uses a copula.
        by_effect = {}
        for candidate in compatible:
            field, rule, operand, *_ = candidate
            by_effect[(field, rule.operation, rule.result_field, operand.i)] = candidate
        compatible = list(by_effect.values())
    if not predicate_matches or len(compatible) != 1:
        return owned_rules, None
    (field, rule, operand, grammar, observed, value), = compatible
    covered = {root.i, operand.i, *grammar, *(word.i for word in property_words)}
    covered.update(
        word.i for noun in (property_head, operand) for word in noun.children
        if word.dep_ == "det" and "Art" in word.morph.get("PronType")
    )
    if (len(sentences) != 1 or not (imperative or said.rstrip().endswith("?"))
            or requested_predicates(document) != {root.i}
            or any(word.i not in covered and not (word.is_punct or word.is_space)
                   for word in document if word.idx >= ahead)):
        return owned_rules, None
    given = {selector: rule.operation, field: value}
    missing = operation_argument_contracts(form, selector)[rule.operation].required - given.keys()
    if missing:
        names = ", ".join(name.replace("_", " ") for name in sorted(missing))
        return (rule,), PendingArguments(
            rule.operation.casefold(), given, frozenset(missing), f"What should Aura use for {names}?",
        )
    property_span = (
        _back(written, property_words[0].idx - ahead),
        _back(written, property_head.idx + len(property_head.text) - ahead),
    )
    return (rule,), Inputs(
        given=given,
        came_from={
            selector: Held(rule.operation, "operation", "observed property", observed.source, property_span,
                           utterance_digest=digest),
            field: observed,
        },
    )
