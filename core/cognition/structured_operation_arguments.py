"""Bind a structured payload whose request names its notation and destination."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from typing import Any

from pydantic import TypeAdapter, ValidationError

from core.cognition.what_each_input_is import (
    Held, Inputs, _argument_metadata, _back, _could_be, _in_plain_words, _operation_carrier, _operation_grammar,
    _read_as_asked, _semantic_type, _written_in, requested_predicates, the_verbs_asked_of_her,
)
from core.runtime.argument_types import ClauseContent, OperationPayload, PrepositionalOperand


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_nonfinite(_text: str) -> None:
    raise ValueError("nonfinite JSON quantity")


def _finite_decimal(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        _reject_nonfinite(text)
    return value


_JSON = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_nonfinite, parse_float=_finite_decimal)


def read_json_literal(text: str) -> Any:
    """Read one JSON value with unique keys and finite numeric literals."""
    return _JSON.decode(text)


def _matches_payload_type(info: Any, body: Any) -> bool:
    if not isinstance(body, (dict, list)):
        return False
    try:
        TypeAdapter(info.rebuild_annotation()).validate_python(body, strict=True, extra="forbid")
    except (ValidationError, ValueError, RecursionError):
        return False
    return True


def read_payload_reply(form: type, said: str, *, missing: frozenset[str]) -> dict[str, Any]:
    """Supply one complete structured literal to a pending payload field."""
    literal = said.strip()
    if not literal.startswith(("{", "[")):
        return {}
    fields = [
        name for name in missing
        if any(isinstance(rule, OperationPayload) for rule in _argument_metadata(form.model_fields[name]))
    ]
    if len(fields) != 1:
        return {}
    name, = fields
    try:
        document = read_json_literal(literal)
    except (ValueError, RecursionError):
        return {}
    if not _matches_payload_type(form.model_fields[name], document):
        return {}
    # Keep the JSON wire shape so partial replies can survive the durable
    # journal and the completed operation can validate the entire input.
    return {name: document}


def bind_written_payload(
    form: Any, said: str, *, selector: str, operations: Mapping[str, Any], eligible: Collection[str],
) -> tuple[Inputs | None, str] | None:
    """Bind one JSON value attached to an explicitly named operation."""
    fields = form.model_fields
    payloads = [(name, rule) for name, info in fields.items() for rule in _argument_metadata(info)
                if isinstance(rule, OperationPayload)]
    if not payloads:
        return None
    openings = tuple(re.finditer(r"(?P<separator>:\s*|\s+)(?P<payload>[{\[])", said))
    if not openings:
        return None
    opening = openings[0]
    first = opening.start("payload")
    try:
        body, last = _JSON.raw_decode(said, first)
    except (ValueError, RecursionError):
        body, last = None, len(said)
    following_destination = body is not None and bool(said[last:].strip(" .!?\t\r\n"))
    prefix = said[:opening.start()]
    if following_destination:
        if last >= len(said) or not said[last].isspace():
            return None, "The payload needs one object or array with a clear boundary."
        prefix += " " * (last - len(prefix)) + said[last:]
    written = _written_in(prefix)
    plain, positions = _in_plain_words(prefix, written)
    document, ahead = _read_as_asked(_operation_grammar(plain, operations))
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if (requested_predicates(document) != {root.i}
            or the_verbs_asked_of_her(document.text) != [root.lemma_]):
        return None
    selected = next((name for name in operations if name.casefold() == root.lemma_.casefold()), None)
    operator = root
    owners = (root,)
    covered = {root.i}
    if selected is None and any(rule.envelope for _, rule in payloads):
        modifiers = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.text in operations]
        nominal_at = modifiers[0].idx if len(modifiers) == 1 else None
        carrier = _operation_carrier(
            form, selector, operations, document, prefix, protocol_operator_offset=nominal_at,
        )
        if carrier is None:
            return None
        _, noun, operator, selected = carrier
        owners = (root, noun)
        covered.update((noun.i, operator.i))
        covered.update(word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if selected is None or selected.casefold() not in eligible:
        return None
    fields_active = operations[selected]
    active_payloads = [(name, rule) for name, rule in payloads if name in fields_active.required | fields_active.optional]
    if not active_payloads:
        return None, "This operation does not accept a structured payload."
    if len(active_payloads) != 1:
        return None, "The structured operand has more than one possible argument role."
    (field, rule), = active_payloads
    if operator is not root and not rule.envelope:
        return None

    markers = [({word.i}, True) for word in root.children if word.dep_ in {"dobj", "obj"}
               and word.text.upper() == rule.notation]
    literal_endpoints = tuple(
        operand for governing in owners for prep in governing.children if prep.dep_ == "prep"
        for operand in prep.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
    ) + tuple(
        word for governing in owners for word in governing.children
        if word.dep_ in {"dobj", "obj"} and word.idx - ahead in positions
    )
    for owner in (*owners, *literal_endpoints):
        for relation in owner.children:
            if relation.dep_ != "prep" or relation.lemma_ != "with":
                continue
            for noun in relation.children:
                if noun.dep_ != "pobj" or noun.lemma_ != rule.envelope:
                    continue
                notation = [word for word in noun.children if word.dep_ in {"compound", "amod"}
                            and word.text.upper() == rule.notation]
                if len(notation) == 1:
                    markers.append(({noun.i, relation.i, notation[0].i, *(word.i for word in noun.children
                                                                     if word.dep_ == "det")}, False))
    if len(markers) != 1:
        return None
    marker, colon_required = markers[0]
    if colon_required:
        if following_destination:
            # The notation noun directly governs the enclosed value.
            notation, = marker
            end = _back(written, document[notation].idx + len(document[notation].text) - ahead)
            if end != opening.start():
                return None
        elif not opening.group("separator").startswith(":"):
            return None
    elif following_destination:
        return None
    marker_nouns = tuple(document[i] for i in marker if document[i].pos_ in {"NOUN", "PROPN"})
    destinations = [
        (preposition, operand) for owner in (*owners, *marker_nouns) for preposition in owner.children
        if preposition.dep_ == "prep" and preposition.i not in marker
        and (owner in owners or preposition.lemma_ == rule.destination_relation)
        for operand in preposition.children if operand.dep_ == "pobj" and operand.idx - ahead in positions
    ]
    if not colon_required:
        destinations.extend((None, operand) for operand in literal_endpoints if operand.dep_ in {"dobj", "obj"})
    digest = hashlib.sha256(said.encode()).hexdigest()
    arguments = {selector: selected, field: body}
    operator_span = (_back(written, operator.idx - ahead),
                     _back(written, operator.idx + len(operator.text) - ahead))
    sources = {
        selector: Held(selected, "operation", "requested operation", "what was said", operator_span, utterance_digest=digest),
        field: Held(body, "json", "exact structured payload", "what was said", (first, last), utterance_digest=digest),
    }
    if rule.destination_relation is not None:
        if len(destinations) != 1:
            return None
        (preposition, operand), = destinations
        if following_destination and (preposition is None or _back(written, preposition.idx - ahead) <= last):
            return None
        sort, literal, start, end = written[positions[operand.idx - ahead]]
        datum = Held(literal, sort, "structured operation destination", "what was said", (start, end), utterance_digest=digest)
        matching = []
        for name in fields_active.required | fields_active.optional:
            info = fields[name]
            kind = _semantic_type(info)
            metadata = _argument_metadata(info)
            if kind is None or ClauseContent.DIRECT_OPERAND not in metadata:
                continue
            if preposition is not None and preposition.lemma_ != rule.destination_relation and (colon_required or not any(
                isinstance(option, PrepositionalOperand) and option.anchor is None
                and option.preposition == preposition.lemma_ for option in metadata
            )):
                continue
            valid, value = _could_be(datum, info, kind)
            if valid:
                matching.append((name, value))
        if len(matching) != 1:
            return None
        (destination, address), = matching
        arguments[destination] = address
        sources[destination] = Held(address, sort, datum.part, datum.source, datum.at, utterance_digest=digest)
        covered.add(operand.i)
        if preposition is not None:
            covered.add(preposition.i)
    elif destinations:
        return None
    covered.update(marker)
    covered.update(word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"})
    covered.update(word.i for word in document if word.head.i in covered
                   and word.dep_ == "det" and {"Art", "Dem"}.intersection(word.morph.get("PronType")))
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None, "The structured request still has an unresolved qualifier."
    if not isinstance(body, (dict, list)):
        return None, "The payload needs one complete JSON value with distinct keys."
    if not _matches_payload_type(fields[field], body):
        return None, "The JSON payload does not match the operation's input contract."
    if fields_active.required - arguments.keys():
        return None, "The structured operation needs more required inputs."
    return Inputs(arguments, sources), ""
