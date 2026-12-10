"""Bind a question about an observable property to its declared read effect."""

from __future__ import annotations

import hashlib
from collections.abc import Collection

from core.cognition.what_each_input_is import (
    Held,
    Inputs,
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


def bind_operation_observation(
    form: type, said: str, *, selector: str, eligible: Collection[str],
) -> tuple[OperationObservation, Inputs | PendingArguments] | None:
    """Read the present property of one literally named operand."""
    declarations = declared_operation_observations(form, selector, eligible)
    if not declarations:
        return None
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if root.lemma_ != "be" or "Pres" not in root.morph.get("Tense") or requested_predicates(document) != {root.i}:
        return None
    questions = [word for word in root.children if word.tag_ == "WP" and word.lemma_ == "what" and word.dep_ == "attr"]
    subjects = [word for word in root.children if word.dep_ == "nsubj" and word.pos_ == "NOUN"]
    if len(questions) != 1 or len(subjects) != 1:
        return None
    question, = questions
    subject, = subjects
    property_words = _role_words(subject)
    label = " ".join(word.lemma_.casefold() for word in property_words)
    candidates = [
        (field, rule, edge, operand, positions[operand.idx - ahead])
        for field, rule in declarations if rule.label == label
        for edge in subject.children if edge.dep_ == "prep" and edge.lemma_ == rule.relation
        for operand in edge.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
    ]
    if len(candidates) != 1:
        return None
    (field, rule, edge, operand, position), = candidates
    covered = {root.i, question.i, edge.i, operand.i, *(word.i for word in property_words)}
    covered.update(
        word.i for noun in (subject, operand) for word in noun.children
        if word.dep_ == "det" and "Art" in word.morph.get("PronType")
    )
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document if word.idx >= ahead):
        return None
    sort, literal, begin, end = written[position]
    digest = hashlib.sha256(said.encode()).hexdigest()
    observed = Held(literal, sort, "operand of an observed property", "what was said", (begin, end), utterance_digest=digest)
    info = form.model_fields[field]
    valid, value = _could_be(observed, info, _semantic_type(info))
    if not valid:
        return None
    given = {selector: rule.operation, field: value}
    missing = operation_argument_contracts(form, selector)[rule.operation].required - given.keys()
    if missing:
        names = ", ".join(name.replace("_", " ") for name in sorted(missing))
        return rule, PendingArguments(
            rule.operation.casefold(), given, frozenset(missing), f"What should Aura use for {names}?",
        )
    property_span = (_back(written, property_words[0].idx - ahead), _back(written, subject.idx + len(subject.text) - ahead))
    return rule, Inputs(
        given=given,
        came_from={
            selector: Held(rule.operation, "operation", "observed property", observed.source, property_span,
                           utterance_digest=digest),
            field: observed,
        },
    )
