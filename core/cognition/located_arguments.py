"""Prove which typed operand a declared action refers to and where it applies."""
from __future__ import annotations

from typing import Any

from core.cognition.what_each_input_is import (
    _argument_metadata,
    _could_be,
    _in_plain_words,
    _read_as_asked,
    _written_in,
    held_in,
    requested_predicates,
)
from core.runtime.argument_types import DeliveryAudience, LocatedAction
from core.runtime.pending_arguments import PendingArguments


def read_located_action(
    form: Any, said: str,
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """Keep the literal value and its locator on the same affirmative act."""
    declarations = [
        (name, info, rule) for name, info in form.model_fields.items()
        for rule in _argument_metadata(info) if isinstance(rule, LocatedAction)
    ]
    if not declarations:
        return None, "", None
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None, "", None
    root = next(document.sents).root
    if requested_predicates(document) != {root.i} or any(word.dep_ == "neg" for word in root.children):
        return None, "", None
    observed = held_in(said)
    readings = []
    for field, info, contract in declarations:
        if contract.predicate != root.lemma_:
            continue
        objects = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
        if len(objects) != 1:
            continue
        object_, = objects
        locators = [
            (prep, noun)
            for prep in (*root.children, *object_.children)
            if prep.dep_ == "prep" and prep.lemma_ == contract.preposition
            for noun in prep.children if noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"}
        ]
        if len(locators) != 1:
            continue
        (prep, noun), = locators
        value, descriptor = (noun, object_) if contract.locator_is_value else (object_, noun)
        if descriptor.lemma_ != contract.nominal:
            continue
        index = begins.get(value.idx - ahead)
        if contract.caller:
            if (written or value.pos_ != "PRON" or "1" not in value.morph.get("Person")
                    or "Sing" not in value.morph.get("Number")):
                continue
        elif index is None or len(written) != 1:
            continue
        covered = {root.i, object_.i, prep.i, noun.i}
        covered.update(child.i for word in (object_, noun) for child in word.children
                       if child.dep_ == "det" and "Art" in child.morph.get("PronType"))
        covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
        if any(word.i not in covered and not (word.is_space or word.is_punct) for word in document if word.idx >= ahead):
            continue
        args = {}
        if not contract.caller:
            assert index is not None
            literal = written[index]
            candidates = [item for item in observed if item.at == literal[2:] and item.value == literal[1]]
            values = [_could_be(item, info, contract.operand_type) for item in candidates]
            admitted = [item for fits, item in values if fits]
            if not admitted or any(value != admitted[0] for value in admitted[1:]):
                continue
            args[field] = admitted[0]
        if contract.missing:
            pending = PendingArguments(contract.operation, args, frozenset(contract.missing), contract.question)
            readings.append((None, contract.operation, pending))
        else:
            readings.append((args, contract.operation, None))
    return readings[0] if len(readings) == 1 else (None, "", None)

def read_audience_gap(form: Any, said: str) -> PendingArguments | None:
    """Detect a coordinated speech act when its audience has no scoped recipient."""
    contracts = [rule for info in form.model_fields.values() for rule in _argument_metadata(info)
                 if isinstance(rule, DeliveryAudience)]
    written = _written_in(said)
    if not contracts or written:
        return None
    doc, _ = _read_as_asked(said)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    requested = requested_predicates(doc)
    addresses = [
        (contract, word) for contract in contracts if root.lemma_ == contract.delivery
        for word in root.children if word.dep_ == "conj" and word.lemma_ == contract.address
        and requested == {root.i, word.i}
    ]
    if len(addresses) != 1:
        return None
    contract, address = addresses[0]
    recipients = [word for word in address.children if word.dep_ in {"obj", "dobj", "iobj", "dative"}
                  and word.pos_ == "PRON" and "Ind" in word.morph.get("PronType")]
    if len(recipients) != 1:
        return None
    return PendingArguments(contract.delivery, {}, frozenset({"audience"}),
                            "Who should hear it? Aura can speak here if that’s what you mean.")
